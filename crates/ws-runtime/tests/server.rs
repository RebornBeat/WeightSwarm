//! The HTTP server, driven by a raw TCP client so the wire format is what is tested.

use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use ws_runtime::loader::Scheme;
use ws_runtime::server::{Server, ServerConfig, serve};
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, Engine, GenParams, KvFormat, Sampler, SamplerConfig, Tokenizer};

struct Resp {
    status: u16,
    headers: String,
    body: String,
}

async fn request(addr: std::net::SocketAddr, raw: &str) -> Resp {
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(raw.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    tokio::time::timeout(Duration::from_secs(30), s.read_to_end(&mut buf))
        .await
        .expect("server answered")
        .unwrap();
    let text = String::from_utf8_lossy(&buf).to_string();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    let body = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        dechunk(body)
    } else {
        body.to_string()
    };
    Resp {
        status,
        headers: head.to_string(),
        body,
    }
}

fn dechunk(mut b: &str) -> String {
    // strict, as real clients are: every size must be exact and the last chunk must be the empty one
    let mut out = String::new();
    loop {
        let (len, rest) = b.split_once("\r\n").expect("a chunk size line");
        let n = usize::from_str_radix(len.trim(), 16).expect("a hexadecimal chunk size");
        out.push_str(&rest[..n]);
        assert_eq!(
            &rest[n..n + 2],
            "\r\n",
            "a chunk's size does not match its data"
        );
        b = &rest[n + 2..];
        if n == 0 {
            assert!(b.is_empty(), "data after the last chunk");
            return out;
        }
    }
}

fn post(path: &str, body: &str, extra: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\n{extra}content-length: {}\r\n\r\n{body}",
        body.len()
    )
}

fn get(path: &str) -> String {
    format!("GET {path} HTTP/1.1\r\nhost: x\r\n\r\n")
}

struct Fixture {
    addr: std::net::SocketAddr,
    server: Arc<Server>,
    engine_model: Arc<ws_runtime::Model>,
    tok: Arc<Tokenizer>,
    _stop: tokio::sync::oneshot::Sender<()>,
}

async fn start(cfg: ServerConfig) -> Fixture {
    start_with(move |_| cfg).await
}

/// Like `start`, but the server configuration may depend on the model's configuration (draft heads must match it).
async fn start_with(make: impl FnOnce(&Config) -> ServerConfig) -> Fixture {
    start_long(tiny_config().max_seq, make).await
}

async fn start_long(max_seq: usize, make: impl FnOnce(&Config) -> ServerConfig) -> Fixture {
    let corpus = "the quick brown fox jumps over the lazy dog. the dog barks; the fox runs away. "
        .repeat(12);
    let tok = Arc::new(Tokenizer::train(&corpus, 200, &["<|endoftext|>"]).unwrap());
    let mc = Config {
        vocab: tok.vocab_size(),
        max_seq,
        ..tiny_config()
    };
    let model = Arc::new(random_tensors(&mc, 9, Scheme::Hf).model(None, 1));
    let server = Server::new(model.clone(), tok.clone(), make(&mc));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(serve(listener, server.clone(), async move {
        let _ = rx.await;
    }));
    Fixture {
        addr,
        server,
        engine_model: model,
        tok,
        _stop: tx,
    }
}

fn expected_text(f: &Fixture, prompt: &str, max_new: usize) -> String {
    let mut e = Engine::new(f.engine_model.clone(), KvFormat::F32);
    let stop: Vec<u32> = f.tok.token_id("<|endoftext|>").into_iter().collect();
    let out = e
        .generate(
            &f.tok.encode(prompt),
            &GenParams {
                max_new,
                stop: stop.clone(),
            },
            &mut Sampler::new(SamplerConfig::greedy()),
        )
        .unwrap();
    let out: Vec<u32> = out.into_iter().take_while(|t| !stop.contains(t)).collect();
    f.tok.decode(&out)
}

fn json(r: &Resp) -> serde_json::Value {
    serde_json::from_str(&r.body).unwrap_or_else(|e| panic!("not json ({e}): {}", r.body))
}

#[tokio::test]
async fn completions_match_the_engine_exactly() {
    let f = start(ServerConfig::default()).await;
    let r = request(
        f.addr,
        &post(
            "/v1/completions",
            r#"{"prompt":"the quick brown","max_tokens":14,"temperature":0}"#,
            "",
        ),
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let v = json(&r);
    assert_eq!(v["object"], "text_completion");
    assert_eq!(
        v["choices"][0]["text"].as_str().unwrap(),
        expected_text(&f, "the quick brown", 14)
    );
    let u = &v["usage"];
    assert_eq!(
        u["total_tokens"].as_u64().unwrap(),
        u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap()
    );
    assert!(["length", "stop"].contains(&v["choices"][0]["finish_reason"].as_str().unwrap()));
}

#[tokio::test]
async fn streaming_delivers_the_same_text_as_a_plain_response() {
    let f = start(ServerConfig::default()).await;
    let body = r#"{"prompt":"the lazy dog","max_tokens":16,"temperature":0,"stream":true}"#;
    let r = request(f.addr, &post("/v1/completions", body, "")).await;
    assert_eq!(r.status, 200);
    assert!(r.headers.to_ascii_lowercase().contains("text/event-stream"));
    let mut text = String::new();
    let mut finish = None;
    let mut done = false;
    for line in r.body.lines().filter(|l| l.starts_with("data: ")) {
        let d = &line[6..];
        if d == "[DONE]" {
            done = true;
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(d).unwrap();
        text.push_str(v["choices"][0]["text"].as_str().unwrap_or(""));
        if let Some(f) = v["choices"][0]["finish_reason"].as_str() {
            finish = Some(f.to_string());
        }
    }
    assert!(done, "the stream must end with [DONE]");
    assert!(finish.is_some());
    assert_eq!(text, expected_text(&f, "the lazy dog", 16));
}

#[tokio::test]
async fn streaming_usage_chunk_appears_only_when_asked_and_matches_the_plain_counts() {
    let f = start(ServerConfig::default()).await;
    let plain_body = r#"{"prompt":"the lazy dog","max_tokens":9,"temperature":0}"#;
    let plain = json(&request(f.addr, &post("/v1/completions", plain_body, "")).await);
    let usage_of = |body: &str| -> Option<serde_json::Value> {
        body.lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
            .find(|v| v.get("usage").is_some())
            .map(|v| v["usage"].clone())
    };
    let without = r#"{"prompt":"the lazy dog","max_tokens":9,"temperature":0,"stream":true}"#;
    assert!(
        usage_of(
            &request(f.addr, &post("/v1/completions", without, ""))
                .await
                .body
        )
        .is_none()
    );
    let with = r#"{"prompt":"the lazy dog","max_tokens":9,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}"#;
    let r = request(f.addr, &post("/v1/completions", with, "")).await;
    let u = usage_of(&r.body).expect("usage chunk");
    assert_eq!(u["prompt_tokens"], plain["usage"]["prompt_tokens"]);
    assert_eq!(u["completion_tokens"], plain["usage"]["completion_tokens"]);
    assert!(r.body.contains("data: [DONE]"));
}

#[tokio::test]
async fn chat_completions_stream_a_role_then_content() {
    let f = start(ServerConfig::default()).await;
    let msgs = r#"{"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"the fox"}],"max_tokens":10,"temperature":0}"#;
    let plain = json(&request(f.addr, &post("/v1/chat/completions", msgs, "")).await);
    assert_eq!(plain["object"], "chat.completion");
    assert_eq!(plain["choices"][0]["message"]["role"], "assistant");
    // the same text as a list of parts
    let parts = msgs.replace(
        r#""content":"the fox""#,
        r#""content":[{"type":"text","text":"the "},{"type":"text","text":"fox"}]"#,
    );
    let listed = json(&request(f.addr, &post("/v1/chat/completions", &parts, "")).await);
    assert_eq!(
        listed["choices"][0]["message"],
        plain["choices"][0]["message"]
    );
    // a picture for a model that has no eyes
    let picture = msgs.replace(
        r#""content":"the fox""#,
        r#""content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]"#,
    );
    let r = request(f.addr, &post("/v1/chat/completions", &picture, "")).await;
    assert!(
        r.status == 400 && r.body.contains("does not take pictures"),
        "{}",
        r.body
    );
    let streamed = request(
        f.addr,
        &post(
            "/v1/chat/completions",
            &msgs.replace("\"max_tokens\"", "\"stream\":true,\"max_tokens\""),
            "",
        ),
    )
    .await;
    let chunks: Vec<serde_json::Value> = streamed
        .body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    assert_eq!(
        chunks[0]["choices"][0]["delta"]["role"], "assistant",
        "the first chunk announces the role"
    );
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        text,
        plain["choices"][0]["message"]["content"].as_str().unwrap()
    );
}

#[tokio::test]
async fn stop_strings_end_generation_before_the_match() {
    let f = start(ServerConfig::default()).await;
    let full = json(
        &request(
            f.addr,
            &post(
                "/v1/completions",
                r#"{"prompt":"the quick","max_tokens":30,"temperature":0}"#,
                "",
            ),
        )
        .await,
    )["choices"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(full.chars().count() > 8, "{full:?}");
    let chars: Vec<char> = full.chars().collect();
    let needle: String = chars[4..6].iter().collect();
    let body = serde_json::json!({"prompt": "the quick", "max_tokens": 30, "temperature": 0, "stop": [needle]}).to_string();
    let v = json(&request(f.addr, &post("/v1/completions", &body, "")).await);
    let cut = full.find(&needle).unwrap();
    assert_eq!(v["choices"][0]["text"].as_str().unwrap(), &full[..cut]);
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn bad_requests_get_precise_errors() {
    let f = start(ServerConfig {
        max_body_bytes: 2048,
        ..Default::default()
    })
    .await;
    let a = f.addr;
    let err = |r: &Resp| {
        json(r)["error"]["message"]
            .as_str()
            .unwrap_or("")
            .to_string()
    };
    let r = request(a, &post("/v1/completions", "{not json", "")).await;
    assert_eq!(r.status, 400);
    assert!(err(&r).contains("invalid JSON"));
    assert_eq!(
        request(a, &post("/v1/completions", r#"{"max_tokens":3}"#, ""))
            .await
            .status,
        400
    );
    for bad in [
        r#"{"prompt":"x","temperature":9}"#,
        r#"{"prompt":"x","max_tokens":0}"#,
        r#"{"prompt":"x","top_p":0}"#,
        r#"{"prompt":"x","stop":5}"#,
        r#"{"prompt":"x","stream":"yes"}"#,
        r#"{"prompt":""}"#,
    ] {
        assert_eq!(
            request(a, &post("/v1/completions", bad, "")).await.status,
            400,
            "{bad}"
        );
    }
    assert_eq!(
        request(a, &post("/v1/chat/completions", r#"{"messages":[]}"#, ""))
            .await
            .status,
        400
    );
    assert_eq!(
        request(
            a,
            &post(
                "/v1/chat/completions",
                r#"{"messages":[{"role":"robot","content":"x"}]}"#,
                ""
            )
        )
        .await
        .status,
        400
    );
    assert_eq!(request(a, &get("/nope")).await.status, 404);
    assert_eq!(request(a, &get("/v1/completions")).await.status, 405);
    let big = format!(r#"{{"prompt":"{}"}}"#, "x".repeat(5000));
    assert_eq!(
        request(a, &post("/v1/completions", &big, "")).await.status,
        413
    );
    assert_eq!(request(a, "garbage\r\n\r\n").await.status, 400);
    let chunked = "POST /v1/completions HTTP/1.1\r\ntransfer-encoding: chunked\r\n\r\n0\r\n\r\n";
    assert_eq!(request(a, chunked).await.status, 411);
    // a prompt that cannot fit the context window
    let long = format!(r#"{{"prompt":"{}"}}"#, "the ".repeat(400));
    let cfg_big = ServerConfig {
        max_body_bytes: 1 << 20,
        ..Default::default()
    };
    let f2 = start(cfg_big).await;
    let r = request(f2.addr, &post("/v1/completions", &long, "")).await;
    assert_eq!(r.status, 400);
    assert!(err(&r).contains("context window"));
    assert_eq!(
        request(a, &get("/health")).await.status,
        200,
        "the server survives all of the above"
    );
}

#[tokio::test]
async fn api_keys_are_enforced_except_for_health() {
    let f = start(ServerConfig {
        api_key: Some("s3cret".into()),
        ..Default::default()
    })
    .await;
    let body = r#"{"prompt":"the fox","max_tokens":2,"temperature":0}"#;
    assert_eq!(
        request(f.addr, &post("/v1/completions", body, ""))
            .await
            .status,
        401
    );
    assert_eq!(
        request(
            f.addr,
            &post("/v1/completions", body, "authorization: Bearer wrong\r\n")
        )
        .await
        .status,
        401
    );
    assert_eq!(
        request(
            f.addr,
            &post("/v1/completions", body, "authorization: Bearer s3cret\r\n")
        )
        .await
        .status,
        200
    );
    assert_eq!(request(f.addr, &get("/v1/models")).await.status, 401);
    assert_eq!(request(f.addr, &get("/health")).await.status, 200);
}

#[tokio::test]
async fn overload_is_refused_cleanly_not_queued() {
    let f = start(ServerConfig {
        max_concurrent: 2,
        ..Default::default()
    })
    .await;
    let _held = f.server.slots.clone().acquire_many_owned(2).await.unwrap(); // every slot busy
    let r = request(
        f.addr,
        &post(
            "/v1/completions",
            r#"{"prompt":"the fox","max_tokens":2}"#,
            "",
        ),
    )
    .await;
    assert_eq!(r.status, 503);
    assert!(r.headers.to_ascii_lowercase().contains("retry-after"));
    assert_eq!(f.server.metrics().rejected_busy, 1);
    drop(_held);
    assert_eq!(
        request(
            f.addr,
            &post(
                "/v1/completions",
                r#"{"prompt":"the fox","max_tokens":2,"temperature":0}"#,
                ""
            )
        )
        .await
        .status,
        200,
        "capacity returns once the slots free up"
    );
}

#[tokio::test]
async fn a_conversation_that_extends_an_earlier_one_reuses_its_cache() {
    let f = start(ServerConfig {
        max_concurrent: 1,
        ..Default::default()
    })
    .await;
    let first = r#"{"prompt":"the quick brown fox jumps over the lazy dog","max_tokens":4,"temperature":0}"#;
    assert_eq!(
        request(f.addr, &post("/v1/completions", first, ""))
            .await
            .status,
        200
    );
    assert_eq!(f.server.metrics().reused_prefix_tokens, 0);
    let second = r#"{"prompt":"the quick brown fox jumps over the lazy dog. the dog barks","max_tokens":4,"temperature":0}"#;
    assert_eq!(
        request(f.addr, &post("/v1/completions", second, ""))
            .await
            .status,
        200
    );
    let m = f.server.metrics();
    assert!(m.reused_prefix_tokens >= 5, "{m:?}");
    // and the reuse does not change what the model says
    let fresh = start(ServerConfig::default()).await;
    let a = json(&request(f.addr, &post("/v1/completions", second, "")).await);
    let b = json(&request(fresh.addr, &post("/v1/completions", second, "")).await);
    assert_eq!(a["choices"][0]["text"], b["choices"][0]["text"]);
    let metrics = json(&request(f.addr, &get("/metrics")).await);
    assert!(
        metrics["requests"].as_u64().unwrap() >= 3
            && metrics["generated_tokens"].as_u64().unwrap() > 0
    );
    // the same counters in Prometheus text form
    let prom = request(f.addr, &get("/metrics/prometheus")).await;
    assert!(prom.headers.contains("text/plain"), "{}", prom.headers);
    assert!(
        prom.body
            .contains("# TYPE weightswarm_generated_tokens_total counter")
    );
    let line = prom
        .body
        .lines()
        .find(|l| l.starts_with("weightswarm_generated_tokens_total "))
        .unwrap();
    assert_eq!(
        line.split(' ').nth(1).unwrap().parse::<u64>().unwrap(),
        metrics["generated_tokens"].as_u64().unwrap()
    );
}

#[tokio::test]
async fn speculative_serving_matches_plain_serving() {
    let plain = start(ServerConfig::default()).await;
    let spec = start(ServerConfig {
        speculative: Some(4),
        ..Default::default()
    })
    .await;
    let body = r#"{"prompt":"the fox the fox the fox the fox","max_tokens":24,"temperature":0}"#;
    let (a, b) = (
        json(&request(plain.addr, &post("/v1/completions", body, "")).await),
        json(&request(spec.addr, &post("/v1/completions", body, "")).await),
    );
    assert_eq!(a["choices"][0]["text"], b["choices"][0]["text"]);
}

#[tokio::test]
async fn lookahead_serving_matches_plain_serving_greedy_and_sampled() {
    let plain = start(ServerConfig::default()).await;
    let la = start(ServerConfig {
        lookahead: Some(Default::default()),
        ..Default::default()
    })
    .await;
    for body in [
        r#"{"prompt":"the fox the fox the fox the fox","max_tokens":24,"temperature":0}"#,
        r#"{"prompt":"the quick brown","max_tokens":20,"temperature":0.8,"top_k":30,"seed":7}"#,
    ] {
        let (a, b) = (
            json(&request(plain.addr, &post("/v1/completions", body, "")).await),
            json(&request(la.addr, &post("/v1/completions", body, "")).await),
        );
        assert_eq!(a["choices"][0]["text"], b["choices"][0]["text"], "{body}");
    }
    // JSON mode needs the batched engine
    let r = request(la.addr, &post("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#, "")).await;
    assert_eq!(r.status, 400, "{}", r.body);
}

#[tokio::test]
async fn concurrent_requests_all_complete_correctly() {
    let f = start(ServerConfig {
        max_concurrent: 4,
        ..Default::default()
    })
    .await;
    let want = expected_text(&f, "the quick brown", 10);
    let mut handles = Vec::new();
    for _ in 0..8 {
        let addr = f.addr;
        handles.push(tokio::spawn(async move {
            request(
                addr,
                &post(
                    "/v1/completions",
                    r#"{"prompt":"the quick brown","max_tokens":10,"temperature":0}"#,
                    "",
                ),
            )
            .await
        }));
    }
    let (mut ok, mut busy) = (0, 0);
    for h in handles {
        let r = h.await.unwrap();
        match r.status {
            200 => {
                assert_eq!(json(&r)["choices"][0]["text"].as_str().unwrap(), want);
                ok += 1;
            }
            503 => busy += 1,
            s => panic!("unexpected status {s}: {}", r.body),
        }
    }
    assert!(ok >= 4 && ok + busy == 8, "ok {ok}, busy {busy}");
}

#[tokio::test]
async fn json_mode_returns_only_valid_json_and_bad_formats_are_refused() {
    let f = start(ServerConfig::default()).await;
    let mut finished = 0;
    for seed in 0..10 {
        let body = serde_json::json!({"messages": [{"role": "user", "content": "give me json"}], "max_tokens": 200, "temperature": 1.0, "seed": seed, "response_format": {"type": "json_object"}}).to_string();
        let r = request(f.addr, &post("/v1/chat/completions", &body, "")).await;
        assert_eq!(r.status, 200, "{}", r.body);
        let v = json(&r);
        let text = v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            ws_runtime::json::JsonState::object_or_array().accepts(&text),
            "seed {seed}: {text:?}"
        );
        if v["choices"][0]["finish_reason"] == "stop" {
            let mut st = ws_runtime::json::JsonState::object_or_array();
            assert!(st.advance(&text) && st.is_complete(), "{text:?}");
            finished += 1;
        }
    }
    assert!(finished >= 1, "no JSON document was ever completed");
    // streaming works with the constraint too
    let body = r#"{"prompt":"x","max_tokens":60,"temperature":1.0,"seed":3,"stream":true,"response_format":{"type":"json_object"}}"#;
    let r = request(f.addr, &post("/v1/completions", body, "")).await;
    let text: String = r
        .body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
        .filter_map(|v| v["choices"][0]["text"].as_str().map(String::from))
        .collect();
    assert!(
        ws_runtime::json::JsonState::object_or_array().accepts(&text),
        "{text:?}"
    );
    // "text" is the default behaviour; anything else is an error
    assert_eq!(
        request(
            f.addr,
            &post(
                "/v1/completions",
                r#"{"prompt":"x","max_tokens":2,"response_format":{"type":"text"}}"#,
                ""
            )
        )
        .await
        .status,
        200
    );
    assert_eq!(
        request(
            f.addr,
            &post(
                "/v1/completions",
                r#"{"prompt":"x","response_format":{"type":"xml"}}"#,
                ""
            )
        )
        .await
        .status,
        400
    );
    // n-gram speculation runs in the batching engine, which can; look-ahead decoding cannot, and says so
    let spec = start(ServerConfig {
        speculative: Some(3),
        ..Default::default()
    })
    .await;
    let body = r#"{"prompt":"x","max_tokens":60,"response_format":{"type":"json_object"}}"#;
    let r = request(spec.addr, &post("/v1/completions", body, "")).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let spec = start(ServerConfig {
        lookahead: Some(Default::default()),
        ..Default::default()
    })
    .await;
    let r = request(
        spec.addr,
        &post(
            "/v1/completions",
            r#"{"prompt":"x","response_format":{"type":"json_object"}}"#,
            "",
        ),
    )
    .await;
    assert_eq!(r.status, 400);
    assert!(
        json(&r)["error"]["message"]
            .as_str()
            .unwrap()
            .contains("speculative")
    );
}

#[tokio::test]
async fn connections_beyond_the_cap_are_shed_and_capacity_returns_when_they_close() {
    let f = start(ServerConfig {
        max_connections: 2,
        read_timeout: Duration::from_secs(30),
        ..ServerConfig::default()
    })
    .await;
    // two clients that connect and say nothing hold the two slots
    let (a, b) = (
        TcpStream::connect(f.addr).await.unwrap(),
        TcpStream::connect(f.addr).await.unwrap(),
    );
    tokio::time::sleep(Duration::from_millis(200)).await;
    let shed = request(f.addr, &get("/health")).await;
    assert_eq!(
        shed.status, 503,
        "a third connection is refused immediately"
    );
    drop((a, b));
    // once they hang up, service resumes
    let mut ok = false;
    for _ in 0..50 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if request(f.addr, &get("/health")).await.status == 200 {
            ok = true;
            break;
        }
    }
    assert!(ok, "capacity comes back after clients leave");
}

#[tokio::test]
async fn latency_queue_and_process_metrics_are_recorded_for_plain_and_streamed_requests() {
    let f = start(ServerConfig {
        max_concurrent: 2,
        ..Default::default()
    })
    .await;
    let body = r#"{"prompt":"the quick brown fox","max_tokens":12,"temperature":0}"#;
    for _ in 0..3 {
        assert_eq!(
            request(f.addr, &post("/v1/completions", body, ""))
                .await
                .status,
            200
        );
    }
    let streamed =
        r#"{"prompt":"the quick brown fox","max_tokens":12,"temperature":0,"stream":true}"#;
    assert_eq!(
        request(f.addr, &post("/v1/completions", streamed, ""))
            .await
            .status,
        200
    );
    let m = json(&request(f.addr, &get("/metrics")).await);
    let l = &m["latency"];
    assert_eq!(l["request"]["count"], 4, "{l}");
    assert_eq!(
        l["queue"]["count"], 4,
        "every request passed through the batch queue: {l}"
    );
    assert_eq!(l["ttft"]["count"], 4, "{l}");
    assert!(l["tpot"]["count"].as_u64().unwrap() >= 1, "{l}");
    let (p50, p99, e2e) = (
        l["ttft"]["p50_ms"].as_f64().unwrap(),
        l["ttft"]["p99_ms"].as_f64().unwrap(),
        l["request"]["mean_ms"].as_f64().unwrap(),
    );
    assert!(p50 > 0.0 && p50 <= p99, "{l}");
    assert!(
        l["ttft"]["mean_ms"].as_f64().unwrap() <= e2e + 1e-6,
        "the first token cannot arrive after the last: {l}"
    );
    assert_eq!(
        m["in_flight"], 0,
        "nothing runs once the requests have finished"
    );
    if cfg!(target_os = "linux") {
        assert!(
            m["process"]["resident_bytes"].as_u64().unwrap() > 0
                && m["process"]["minor_page_faults"].as_u64().unwrap() > 0,
            "{m}"
        );
    }
    let prom = request(f.addr, &get("/metrics/prometheus")).await.body;
    for name in [
        "weightswarm_queue_seconds",
        "weightswarm_time_to_first_token_seconds",
        "weightswarm_time_per_output_token_seconds",
        "weightswarm_request_seconds",
    ] {
        assert!(
            prom.contains(&format!("# TYPE {name} histogram"))
                && prom.contains(&format!("{name}_count ")),
            "{name} missing"
        );
    }
    assert!(
        prom.contains("weightswarm_request_seconds_count 4\n")
            && prom.contains("weightswarm_requests_in_flight 0\n"),
        "{prom}"
    );
    if cfg!(target_os = "linux") {
        assert!(prom.contains("weightswarm_process_major_page_faults_total "));
    }
}

fn lcg(seed: u64) -> impl FnMut() -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn mtp_head(cfg: &Config) -> ws_runtime::mtp::MtpHead {
    use ws_runtime::Matrix;
    let mut one = cfg.clone();
    one.layers = 1;
    let donor = random_tensors(&one, 5, Scheme::Hf).model(None, 1);
    let layer = donor.source.get(0).unwrap();
    let mut r = lcg(5);
    let mut norm = || (0..cfg.dim).map(|_| 1.0 + 0.1 * r()).collect::<Vec<f32>>();
    let (tn, hn, fnorm) = (norm(), norm(), norm());
    let mut r = lcg(6);
    let proj = Matrix::from_f32(
        cfg.dim,
        2 * cfg.dim,
        (0..cfg.dim * 2 * cfg.dim).map(|_| r() * 0.2).collect(),
    );
    ws_runtime::mtp::MtpHead::new(cfg, tn, hn, proj, layer, fnorm, 1).unwrap()
}

fn dflash_draft(main: &Config) -> ws_runtime::dflash::DFlashDraft {
    use ws_runtime::Matrix;
    use ws_runtime::dflash::{DFlashConfig, DFlashDraft};
    let mut dcfg = main.clone();
    dcfg.layers = 2;
    dcfg.arch.qk_norm = true;
    let donor = random_tensors(&dcfg, 8, Scheme::Hf).model(None, 1);
    let layers = (0..2).map(|i| donor.source.get(i).unwrap()).collect();
    let ids = vec![0usize, 1];
    let mut r = lcg(8);
    let fc = Matrix::from_f32(
        main.dim,
        ids.len() * main.dim,
        (0..main.dim * ids.len() * main.dim)
            .map(|_| r() * 0.15)
            .collect(),
    );
    let mut norm = || (0..main.dim).map(|_| 1.0 + 0.1 * r()).collect::<Vec<f32>>();
    let (hn, n) = (norm(), norm());
    let d = DFlashConfig {
        block_size: 4,
        mask_token: (main.vocab - 1) as u32,
        target_layer_ids: ids,
    };
    DFlashDraft::new(main, dcfg, layers, fc, hn, n, &d, 1).unwrap()
}

#[tokio::test]
async fn draft_head_serving_matches_plain_serving() {
    use ws_runtime::server::DraftHead;
    let plain = start(ServerConfig::default()).await;
    let medusa = start_with(|mc| {
        let mut h = ws_runtime::medusa::MedusaHeads::zeros(mc.dim, 3);
        let mut r = lcg(2);
        for head in h.heads.iter_mut() {
            for w in head.w.iter_mut() {
                *w = r() * 0.1;
            }
        }
        ServerConfig {
            draft: Some(DraftHead::Medusa {
                heads: Arc::new(h),
                gamma: 3,
            }),
            ..Default::default()
        }
    })
    .await;
    let ngram = start(ServerConfig {
        speculative: Some(4),
        ..Default::default()
    })
    .await;
    let mtp = start_with(|mc| ServerConfig {
        draft: Some(DraftHead::Mtp {
            head: Arc::new(mtp_head(mc)),
            gamma: 3,
        }),
        ..Default::default()
    })
    .await;
    let dflash = start_with(|mc| ServerConfig {
        draft: Some(DraftHead::DFlash(Arc::new(dflash_draft(mc)))),
        ..Default::default()
    })
    .await;
    // a separate small model, and the served model's own first layer
    let by_model = |seed: Option<u64>| {
        start_with(move |mc| {
            let small = Config {
                layers: 1,
                ..mc.clone()
            };
            let (model, depth) = match seed {
                Some(s) => (random_tensors(&small, s, Scheme::Hf).model(None, 1), None),
                None => (random_tensors(mc, 9, Scheme::Hf).model(None, 1), Some(1)),
            };
            let d = ws_runtime::engine::DraftModel {
                model: Arc::new(model),
                depth,
                gamma: 3,
            };
            ServerConfig {
                draft: Some(DraftHead::Model(d)),
                ..Default::default()
            }
        })
    };
    let small = by_model(Some(77)).await;
    let early = by_model(None).await;
    for body in [
        r#"{"prompt":"the fox the fox the fox the fox","max_tokens":24,"temperature":0}"#,
        r#"{"prompt":"the quick brown","max_tokens":20,"temperature":0}"#,
    ] {
        let want = json(&request(plain.addr, &post("/v1/completions", body, "")).await);
        for (name, f) in [
            ("ngram", &ngram),
            ("medusa", &medusa),
            ("mtp", &mtp),
            ("dflash", &dflash),
            ("draft model", &small),
            ("early exit", &early),
        ] {
            let got = json(&request(f.addr, &post("/v1/completions", body, "")).await);
            assert_eq!(
                want["choices"][0]["text"], got["choices"][0]["text"],
                "{name}: {body}"
            );
            assert_eq!(
                want["usage"]["completion_tokens"], got["usage"]["completion_tokens"],
                "{name} {want} {got}"
            );
        }
    }
    // JSON mode needs the batched engine, like with the other speculative modes
    let r = request(mtp.addr, &post("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#, "")).await;
    assert_eq!(r.status, 400, "{}", r.body);
}

async fn listen(server: Arc<Server>) -> (std::net::SocketAddr, tokio::sync::oneshot::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(serve(listener, server, async move {
        let _ = rx.await;
    }));
    (addr, tx)
}

#[tokio::test]
async fn embeddings_are_the_pooled_hidden_states_in_every_input_form() {
    let f = start(ServerConfig::default()).await;
    let ask = |body: serde_json::Value| {
        let raw = post("/v1/embeddings", &body.to_string(), "");
        async move { request(f.addr, &raw).await }
    };
    let vec_of = |v: &serde_json::Value| -> Vec<f32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    };
    let toks = f.tok.encode_prompt("the quick fox");
    let rows = f
        .engine_model
        .forward_hidden(
            &toks,
            &mut ws_runtime::KvCache::new(&f.engine_model.cfg, KvFormat::F32),
        )
        .unwrap();
    let want =
        |p: ws_runtime::encoder::Pooling| ws_runtime::encoder::finish(p.apply(&rows), None, true);
    use ws_runtime::encoder::Pooling;
    let r = json(&ask(serde_json::json!({"input": ["the quick fox", "the dog"]})).await);
    assert_eq!(r["data"].as_array().unwrap().len(), 2);
    assert_eq!(vec_of(&r["data"][0]["embedding"]), want(Pooling::Mean));
    assert!(r["usage"]["prompt_tokens"].as_u64().unwrap() > toks.len() as u64);
    // one text, its token ids, and a list of token lists are the same thing
    for input in [
        serde_json::json!("the quick fox"),
        serde_json::json!(toks),
        serde_json::json!([toks]),
    ] {
        let r = json(&ask(serde_json::json!({"input": input, "pooling": "last"})).await);
        assert_eq!(vec_of(&r["data"][0]["embedding"]), want(Pooling::Last));
    }
    let r = json(
        &ask(serde_json::json!({"input": "the quick fox", "dimensions": 4, "encoding_format": "base64"})).await,
    );
    let b64 = r["data"][0]["embedding"].as_str().unwrap();
    assert_eq!(b64.len(), 4 * 16usize.div_ceil(3), "four floats");
    for bad in [
        serde_json::json!({}),
        serde_json::json!({"input": []}),
        serde_json::json!({"input": [[]]}),
        serde_json::json!({"input": [1, "a"]}),
        serde_json::json!({"input": "x", "dimensions": 0}),
        serde_json::json!({"input": "x", "dimensions": 1_000_000}),
        serde_json::json!({"input": "x", "encoding_format": "xml"}),
        serde_json::json!({"input": "x", "pooling": "max"}),
        serde_json::json!({"input": [4_000_000_000u32]}),
    ] {
        assert_eq!(ask(bad.clone()).await.status, 400, "{bad}");
    }
}

#[tokio::test]
async fn a_recurrent_model_answers_the_same_endpoints_and_resumes_conversations() {
    let corpus = "the quick brown fox jumps over the lazy dog. ".repeat(12);
    let tok = Arc::new(Tokenizer::train(&corpus, 200, &["<|endoftext|>"]).unwrap());
    let model = Arc::new(ws_runtime::mamba::testing::tiny(tok.vocab_size()));
    let server = Server::recurrent(model.clone(), tok.clone(), ServerConfig::default());
    let (addr, _stop) = listen(server.clone()).await;
    let complete = |prompt: String, stream: bool| {
        let body = serde_json::json!({"prompt": prompt, "max_tokens": 12, "temperature": 0, "stream": stream});
        let raw = post("/v1/completions", &body.to_string(), "");
        async move { request(addr, &raw).await }
    };
    let stop: Vec<u32> = tok.token_id("<|endoftext|>").into_iter().collect();
    let expect = |prompt: &str| {
        let (out, _) = ws_runtime::mamba::generate(
            &model,
            &tok.encode_prompt(prompt),
            12,
            &stop,
            &mut Sampler::new(SamplerConfig::greedy()),
            &mut |_| true,
        )
        .unwrap();
        tok.decode(
            &out.into_iter()
                .filter(|t| !stop.contains(t))
                .collect::<Vec<_>>(),
        )
    };
    let r = json(&complete("the quick".into(), false).await);
    let first = r["choices"][0]["text"].as_str().unwrap().to_string();
    assert_eq!(first, expect("the quick"));
    let streamed: String = complete("the quick".into(), true)
        .await
        .body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|v| v["choices"][0]["text"].as_str().map(str::to_string))
        .collect();
    assert_eq!(streamed, first);
    let r = json(&complete("the quick brown fox".into(), false).await);
    assert_eq!(r["choices"][0]["text"], expect("the quick brown fox"));
    // the same words again, continued: only the new part is read
    let again = format!("the quick brown fox{}", expect("the quick brown fox"));
    if tok
        .encode_prompt(&again)
        .starts_with(&tok.encode_prompt("the quick brown fox"))
    {
        let r = json(&complete(format!("{again} dog"), false).await);
        assert_eq!(r["choices"][0]["text"], expect(&format!("{again} dog")));
    }
    let raw = post("/v1/embeddings", r#"{"input":"x"}"#, "");
    assert_eq!(request(addr, &raw).await.status, 400);
}

#[tokio::test]
async fn a_chat_that_no_longer_fits_is_summarised_once_and_goes_on() {
    let f = start_long(1024, |_| ServerConfig {
        compact: true,
        ..Default::default()
    })
    .await;
    let limit = f.engine_model.cfg.max_seq;
    let mut chat = vec![serde_json::json!({"role": "system", "content": "the dog"})];
    for i in 0..44 {
        let role = if i % 2 == 0 { "user" } else { "assistant" };
        chat.push(serde_json::json!({"role": role, "content": format!("the quick brown fox {i} jumps over the lazy dog and runs away")}));
    }
    let ask = |chat: &[serde_json::Value], stream: bool| {
        serde_json::json!({"messages": chat, "max_tokens": 8, "temperature": 0, "stream": stream})
            .to_string()
    };
    let send = async |body: String| request(f.addr, &post("/v1/chat/completions", &body, "")).await;
    // short chats are left alone
    let r = send(ask(&chat[..3], false)).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(json(&r).get("compacted").is_none());
    chat.push(serde_json::json!({"role": "user", "content": "the fox"}));
    let whole = chat
        .iter()
        .map(|m| f.tok.encode(m["content"].as_str().unwrap()).len())
        .sum::<usize>();
    assert!(whole > limit, "{whole} tokens for a window of {limit}");
    let r = send(ask(&chat, false)).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let v = json(&r);
    assert!(v["compacted"]["messages"].as_u64().unwrap() >= 2, "{v}");
    assert!(v["compacted"]["prompt_tokens_before"].as_u64().unwrap() as usize > limit);
    assert!((v["usage"]["prompt_tokens"].as_u64().unwrap() as usize) < limit);
    // asked again, the notes are remembered: only the answer itself is generated
    let before = f.server.metrics();
    let r = send(ask(&chat, true)).await;
    assert!(r.body.contains("\"compacted\"") && r.body.contains("[DONE]"));
    let after = f.server.metrics();
    assert_eq!(after.compacted, before.compacted + 1);
    assert!(after.generated_tokens - before.generated_tokens <= 8);
    // a single message that is too long is still refused
    let long = vec![serde_json::json!({"role": "user", "content": "the lazy dog ".repeat(limit)})];
    assert_eq!(send(ask(&long, false)).await.status, 400);
    // and without the option nothing is summarised
    let f = start_long(1024, |_| ServerConfig::default()).await;
    let r = request(
        f.addr,
        &post("/v1/chat/completions", &ask(&chat, false), ""),
    )
    .await;
    assert_eq!(r.status, 400);
}

#[tokio::test]
async fn programs_that_speak_ollama_get_the_same_answers() {
    let f = start(ServerConfig::default()).await;
    let msgs = r#""messages":[{"role":"system","content":"be brief"},{"role":"user","content":"the fox"}]"#;
    let ours = format!(r#"{{{msgs},"max_tokens":10,"temperature":0}}"#);
    let ours = json(&request(f.addr, &post("/v1/chat/completions", &ours, "")).await);
    let want = ours["choices"][0]["message"]["content"].as_str().unwrap();
    let options = r#""options":{"num_predict":10,"temperature":0}"#;
    let ask = |rest: &str| format!(r#"{{"model":"m:latest",{options},{rest}}}"#);

    let plain = json(
        &request(
            f.addr,
            &post("/api/chat", &ask(&format!(r#"{msgs},"stream":false"#)), ""),
        )
        .await,
    );
    assert_eq!(plain["message"]["content"], want);
    assert_eq!(
        (&plain["done"], &plain["message"]["role"]),
        (&true.into(), &"assistant".into())
    );
    assert_eq!(plain["eval_count"], ours["usage"]["completion_tokens"]);
    assert_eq!(plain["prompt_eval_count"], ours["usage"]["prompt_tokens"]);

    // a stream unless told otherwise: one JSON object a line, the last one with the counts
    let r = request(f.addr, &post("/api/chat", &ask(msgs), "")).await;
    assert!(r.headers.contains("application/x-ndjson"), "{}", r.headers);
    let lines: Vec<serde_json::Value> = r
        .body
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let text: String = lines
        .iter()
        .filter_map(|l| l["message"]["content"].as_str())
        .collect();
    assert_eq!(text, want);
    assert_eq!(lines.iter().filter(|l| l["done"] == true).count(), 1);
    assert_eq!(lines.last().unwrap()["eval_count"], plain["eval_count"]);

    let g = ask(r#""system":"be brief","prompt":"the fox","stream":false"#);
    assert_eq!(
        json(&request(f.addr, &post("/api/generate", &g, "")).await)["response"],
        want
    );
    let raw = ask(r#""raw":true,"prompt":"the fox","stream":false"#);
    assert_eq!(
        json(&request(f.addr, &post("/api/generate", &raw, "")).await)["response"],
        expected_text(&f, "the fox", 10).as_str()
    );
    // a wish to load the model, with nothing to say
    let load = json(&request(f.addr, &post("/api/generate", r#"{"model":"m"}"#, "")).await);
    assert_eq!(
        (&load["done"], &load["done_reason"]),
        (&true.into(), &"load".into())
    );

    assert_eq!(request(f.addr, &get("/")).await.body, "Ollama is running");
    assert!(json(&request(f.addr, &get("/api/version")).await)["version"].is_string());
    let tags = json(&request(f.addr, &get("/api/tags")).await);
    assert!(
        tags["models"][0]["name"]
            .as_str()
            .unwrap()
            .ends_with(":latest")
    );
    let show = json(&request(f.addr, &post("/api/show", r#"{"model":"m"}"#, "")).await);
    assert_eq!(show["capabilities"][0], "completion");
    // what cannot be done is said, not left out
    for path in ["/api/chat", "/v1/chat/completions"] {
        let body = format!(r#"{{{msgs},"tools":[{{"type":"function"}}]}}"#);
        let r = request(f.addr, &post(path, &body, "")).await;
        assert!(
            r.status == 400 && r.body.contains("does not support tools"),
            "{}",
            r.body
        );
    }
    let newer = format!(r#"{{{msgs},"max_completion_tokens":10,"temperature":0,"tools":[]}}"#);
    let newer = json(&request(f.addr, &post("/v1/chat/completions", &newer, "")).await);
    assert_eq!(newer["choices"][0]["message"]["content"], want);
    // errors are a text, as its clients expect
    for (path, body, status) in [
        ("/api/chat", "{}", 400),
        ("/api/chat", "{", 400),
        ("/api/pull", "{}", 404),
    ] {
        let r = request(f.addr, &post(path, body, "")).await;
        assert_eq!(r.status, status, "{}", r.body);
        assert!(json(&r)["error"].is_string(), "{}", r.body);
    }
}

#[tokio::test]
async fn a_web_page_cannot_use_a_keyless_server_under_its_own_name() {
    let f = start(ServerConfig::default()).await;
    for (host, status) in [
        ("evil.example.com", 403),
        ("evil.example.com:80", 403),
        ("127.0.0.1:8000", 200),
        ("localhost", 200),
        ("[::1]:8000", 200),
        ("host.docker.internal:8000", 200),
    ] {
        let raw = format!("GET /v1/models HTTP/1.1\r\nhost: {host}\r\n\r\n");
        assert_eq!(request(f.addr, &raw).await.status, status, "{host}");
    }
    for (origin, status) in [
        ("https://evil.example.com", 403),
        ("null", 403),
        ("http://localhost:3000", 200),
        ("chrome-extension://abcdef", 200),
    ] {
        let raw = format!("GET /v1/models HTTP/1.1\r\nhost: localhost\r\norigin: {origin}\r\n\r\n");
        assert_eq!(request(f.addr, &raw).await.status, status, "{origin}");
    }
    let f = start(ServerConfig {
        api_key: Some("k".into()),
        ..Default::default()
    })
    .await;
    let raw = "GET /v1/models HTTP/1.1\r\nhost: ai.example.com\r\nauthorization: Bearer k\r\n\r\n";
    assert_eq!(
        request(f.addr, raw).await.status,
        200,
        "behind a key any name will do"
    );
}
