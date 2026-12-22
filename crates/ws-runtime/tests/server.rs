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
    let mut out = String::new();
    while let Some((len, rest)) = b.split_once("\r\n") {
        let n = usize::from_str_radix(len.trim(), 16).unwrap_or(0);
        if n == 0 {
            break;
        }
        out.push_str(&rest[..n]);
        b = &rest[n + 2..];
    }
    out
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
    let corpus = "the quick brown fox jumps over the lazy dog. the dog barks; the fox runs away. "
        .repeat(12);
    let tok = Arc::new(Tokenizer::train(&corpus, 200, &["<|endoftext|>"]).unwrap());
    let mc = Config {
        vocab: tok.vocab_size(),
        ..tiny_config()
    };
    let model = Arc::new(random_tensors(&mc, 9, Scheme::Hf).model(None, 1));
    let server = Server::new(model.clone(), tok.clone(), cfg);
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
async fn chat_completions_stream_a_role_then_content() {
    let f = start(ServerConfig::default()).await;
    let msgs = r#"{"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"the fox"}],"max_tokens":10,"temperature":0}"#;
    let plain = json(&request(f.addr, &post("/v1/chat/completions", msgs, "")).await);
    assert_eq!(plain["object"], "chat.completion");
    assert_eq!(plain["choices"][0]["message"]["role"], "assistant");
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
    // speculative serving cannot honour it, and says so rather than ignoring it
    let spec = start(ServerConfig {
        speculative: Some(3),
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
