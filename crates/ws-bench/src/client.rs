//! A streaming OpenAI-compatible client that measures what the benchmark standard (Review §58.5) asks for
//! at the client, so every engine is measured at the same point with the same formulas:
//!
//! * **TTFT**: request sent -> first non-empty text event.
//! * **prefill tokens/s**: `prompt_tokens / TTFT` (only meaningful for long prompts with `max_tokens` small).
//! * **decode tokens/s**: `(completion_tokens - 1) / (last text event - first text event)`.
//! * **ITL**: gaps between consecutive text events.
//!
//! Engines that merge several tokens into one event make ITL coarser, never decode tokens/s, because the
//! token count comes from the engine's `usage` when it reports one.

use std::io::{BufRead, BufReader};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Api {
    Completions,
    Chat,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub base_url: String,
    pub api: Api,
    pub model: String,
    pub prompt: String,
    pub max_tokens: u32,
    pub seed: u64,
    pub api_key: Option<String>,
    /// Engine-specific body fields merged into the request (e.g. `cache_prompt: false`).
    pub extra: serde_json::Map<String, Value>,
    pub timeout: Duration,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Response {
    pub text: String,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: u64,
    pub ttft_s: f64,
    pub total_s: f64,
    pub itl_s: Vec<f64>,
    pub finish: String,
    /// True when the token count is an event count because the engine sent no `usage`.
    pub tokens_estimated: bool,
}

impl Response {
    /// Decode throughput over the generation after the first token.
    pub fn decode_tps(&self) -> Option<f64> {
        let n = self.completion_tokens;
        if n < 2 || self.total_s <= self.ttft_s {
            return None;
        }
        Some((n - 1) as f64 / (self.total_s - self.ttft_s))
    }
    pub fn prefill_tps(&self) -> Option<f64> {
        let p = self.prompt_tokens? as f64;
        (self.ttft_s > 0.0 && p > 0.0).then(|| p / self.ttft_s)
    }
}

fn body(r: &Request) -> Value {
    let mut b = json!({
        "model": r.model,
        "max_tokens": r.max_tokens,
        "temperature": 0,
        "top_k": 1,
        "seed": r.seed,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    match r.api {
        Api::Completions => b["prompt"] = json!(r.prompt),
        Api::Chat => b["messages"] = json!([{"role": "user", "content": r.prompt}]),
    }
    for (k, v) in &r.extra {
        b[k] = v.clone();
    }
    b
}

/// Pulls the generated text out of one parsed SSE event of either API.
fn event_text(v: &Value) -> &str {
    let c = &v["choices"][0];
    c["text"]
        .as_str()
        .or_else(|| c["delta"]["content"].as_str())
        .unwrap_or("")
}

pub fn run(r: &Request) -> Result<Response, String> {
    let path = match r.api {
        Api::Completions => "/v1/completions",
        Api::Chat => "/v1/chat/completions",
    };
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout(r.timeout)
        .build();
    let mut req = agent
        .post(&format!("{}{}", r.base_url.trim_end_matches('/'), path))
        .set("content-type", "application/json");
    if let Some(k) = &r.api_key {
        req = req.set("authorization", &format!("Bearer {k}"));
    }
    let t0 = Instant::now();
    let resp = req.send_string(&body(r).to_string()).map_err(|e| match e {
        ureq::Error::Status(c, resp) => format!(
            "HTTP {c}: {}",
            resp.into_string()
                .unwrap_or_default()
                .chars()
                .take(300)
                .collect::<String>()
        ),
        e => e.to_string(),
    })?;
    let mut out = Response::default();
    let (mut first, mut last) = (None::<Instant>, None::<Instant>);
    let mut events = 0u64;
    let mut usage_seen = false;
    for line in BufReader::new(resp.into_reader()).lines() {
        let line = line.map_err(|e| format!("stream read failed: {e}"))?;
        let Some(d) = line.strip_prefix("data:") else {
            continue;
        };
        let d = d.trim();
        if d == "[DONE]" {
            break;
        }
        let v: Value = serde_json::from_str(d).map_err(|e| format!("bad event: {e}: {d}"))?;
        if let Some(err) = v.get("error") {
            return Err(format!("engine error: {err}"));
        }
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            out.prompt_tokens = u["prompt_tokens"].as_u64().or(out.prompt_tokens);
            if let Some(c) = u["completion_tokens"].as_u64() {
                out.completion_tokens = c;
                usage_seen = true;
            }
        }
        // llama.cpp reports its own timing block with exact counts as well
        if let Some(t) = v.get("timings") {
            out.prompt_tokens = t["prompt_n"].as_u64().or(out.prompt_tokens);
        }
        let text = event_text(&v);
        if !text.is_empty() {
            let now = Instant::now();
            match last {
                Some(l) => out.itl_s.push(now.duration_since(l).as_secs_f64()),
                None => {
                    first = Some(now);
                    out.ttft_s = now.duration_since(t0).as_secs_f64();
                }
            }
            last = Some(now);
            events += 1;
            out.text.push_str(text);
        }
        if let Some(f) = v["choices"][0]["finish_reason"].as_str() {
            out.finish = f.to_string();
        }
    }
    let end = last.unwrap_or_else(Instant::now);
    out.total_s = end.duration_since(t0).as_secs_f64();
    if first.is_none() {
        return Err("the engine returned no text".into());
    }
    if !usage_seen {
        out.completion_tokens = events;
        out.tokens_estimated = true;
    }
    Ok(out)
}

/// Blocking GET used for readiness probes; true when the status is 2xx.
pub fn healthy(url: &str) -> bool {
    ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(2))
        .build()
        .get(url)
        .call()
        .map(|r| (200..300).contains(&r.status()))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// A one-shot server speaking just enough HTTP + SSE, with a controllable gap between events.
    fn fake_server(events: Vec<String>, gap_ms: u64) -> String {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            // consume the whole request (headers and body) first: closing with unread bytes makes the kernel send a reset
            let mut req = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                let n = s.read(&mut buf).unwrap();
                req.extend_from_slice(&buf[..n]);
                if let Some(h) = req.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&req[..h]).to_ascii_lowercase();
                    let want = head
                        .lines()
                        .find_map(|l| {
                            l.strip_prefix("content-length:")
                                .and_then(|v| v.trim().parse::<usize>().ok())
                        })
                        .unwrap_or(0);
                    if req.len() >= h + 4 + want {
                        break;
                    }
                }
                if n == 0 {
                    break;
                }
            }
            s.write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n",
            )
            .unwrap();
            for e in events {
                std::thread::sleep(Duration::from_millis(gap_ms));
                s.write_all(format!("data: {e}\n\n").as_bytes()).unwrap();
                s.flush().unwrap();
            }
            s.write_all(b"data: [DONE]\n\n").unwrap();
            let _ = s.shutdown(std::net::Shutdown::Write);
        });
        format!("http://{addr}")
    }

    fn req(base: String, api: Api) -> Request {
        Request {
            base_url: base,
            api,
            model: "m".into(),
            prompt: "p".into(),
            max_tokens: 8,
            seed: 0,
            api_key: None,
            extra: Default::default(),
            timeout: Duration::from_secs(10),
        }
    }

    #[test]
    fn measures_ttft_itl_and_uses_reported_usage() {
        let ev = vec![
            r#"{"choices":[{"text":"","finish_reason":null}]}"#.to_string(),
            r#"{"choices":[{"text":"a"}]}"#.to_string(),
            r#"{"choices":[{"text":"b"}]}"#.to_string(),
            r#"{"choices":[{"text":"c","finish_reason":"length"}]}"#.to_string(),
            r#"{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3}}"#.to_string(),
        ];
        let r = run(&req(fake_server(ev, 30), Api::Completions)).unwrap();
        assert_eq!(r.text, "abc");
        assert_eq!(
            (r.prompt_tokens, r.completion_tokens, r.tokens_estimated),
            (Some(5), 3, false)
        );
        assert_eq!(r.finish, "length");
        // the empty first event does not start the clock: TTFT covers two gaps
        assert!(r.ttft_s >= 0.055 && r.ttft_s < 0.5, "{}", r.ttft_s);
        assert_eq!(r.itl_s.len(), 2);
        assert!(r.itl_s.iter().all(|g| *g >= 0.025));
        let tps = r.decode_tps().unwrap();
        assert!(tps > 5.0 && tps < 60.0, "{tps}");
        assert!(r.prefill_tps().unwrap() > 0.0);
    }

    #[test]
    fn chat_events_and_missing_usage_fall_back_to_counting_events() {
        let ev: Vec<String> = ["x", "y", "z", "w"]
            .iter()
            .map(|t| format!(r#"{{"choices":[{{"delta":{{"content":"{t}"}}}}]}}"#))
            .collect();
        let r = run(&req(fake_server(ev, 1), Api::Chat)).unwrap();
        assert_eq!(r.text, "xyzw");
        assert_eq!(
            (r.completion_tokens, r.tokens_estimated, r.prompt_tokens),
            (4, true, None)
        );
        assert!(r.prefill_tps().is_none());
    }

    #[test]
    fn an_engine_error_event_and_an_empty_stream_are_errors() {
        let e = run(&req(
            fake_server(vec![r#"{"error":{"message":"boom"}}"#.into()], 1),
            Api::Completions,
        ))
        .unwrap_err();
        assert!(e.contains("boom"), "{e}");
        let e = run(&req(fake_server(vec![], 1), Api::Completions)).unwrap_err();
        assert!(e.contains("no text"), "{e}");
    }

    #[test]
    fn request_body_carries_engine_specific_fields_and_both_prompt_shapes() {
        let mut r = req("http://x".into(), Api::Completions);
        r.extra.insert("cache_prompt".into(), json!(false));
        let b = body(&r);
        assert_eq!(b["cache_prompt"], false);
        assert_eq!(b["prompt"], "p");
        assert_eq!(b["stream_options"]["include_usage"], true);
        r.api = Api::Chat;
        assert_eq!(body(&r)["messages"][0]["content"], "p");
    }
}
