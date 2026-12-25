//! The server's second language: Ollama's own HTTP interface, for the many programs that speak only that.
//!
//! `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version`. Every request is
//! turned into the one the rest of the server understands; only the shape of the answers differs. Fetching, creating and deleting
//! models is not part of it: that is what the store is for.

use std::time::Instant;

use serde_json::{Map, Value, json};
use std::sync::Arc;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

use crate::server::{ApiError, Event, Server, Started, api_err, write_head, write_json};

/// The version of Ollama whose interface this is. Clients compare it with the least one they need.
const VERSION: &str = "0.9.6";

pub(crate) fn is_path(path: &str) -> bool {
    path == "/" || path.starts_with("/api/")
}

/// `name:latest` and `name` are one model.
pub(crate) fn plain_name(name: &str) -> &str {
    name.strip_suffix(":latest").unwrap_or(name)
}

fn now() -> String {
    let s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    date(s)
}

/// Seconds since 1970 as Ollama writes times.
fn date(s: u64) -> String {
    let (days, rest) = (s / 86_400, s % 86_400);
    // the civil calendar, counted from 1 March of year 0
    let z = days + 719_468;
    let era = z / 146_097;
    let d = z % 146_097;
    let y = (d - d / 1460 + d / 36_524 - d / 146_096) / 365;
    let day = d - (365 * y + y / 4 - y / 100);
    let m = (5 * day + 2) / 153;
    let dom = day - (153 * m + 2) / 5 + 1;
    let month = if m < 10 { m + 3 } else { m - 9 };
    let year = y + era * 400 + u64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{dom:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest / 60 % 60,
        rest % 60
    )
}

pub(crate) fn tag(name: &str, bytes: u64) -> Value {
    let full = if name.contains(':') {
        name.to_string()
    } else {
        format!("{name}:latest")
    };
    json!({
        "name": full, "model": full, "modified_at": now(), "size": bytes, "digest": "0".repeat(64),
        "details": {"parent_model": "", "format": "weightswarm", "family": "", "families": [], "parameter_size": "", "quantization_level": ""},
    })
}

/// A request to `/api/chat` or `/api/generate` as the server's own kind of request, and whether it is a chat.
pub(crate) fn translate(path: &str, v: &Value) -> Result<(bool, Value), ApiError> {
    let bad = |m: &str| api_err(400, "invalid_request_error", m);
    let mut out = Map::new();
    if let Some(m) = v.get("model").and_then(Value::as_str) {
        out.insert("model".into(), plain_name(m).into());
    }
    let none = Map::new();
    let options = v.get("options").and_then(Value::as_object).unwrap_or(&none);
    for (theirs, ours) in [
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("seed", "seed"),
        ("stop", "stop"),
    ] {
        if let Some(x) = options.get(theirs).filter(|x| !x.is_null()) {
            out.insert(ours.into(), x.clone());
        }
    }
    // Ollama's default; -1 and -2 mean "until it is done"
    if !out.contains_key("temperature") {
        out.insert("temperature".into(), json!(0.8));
    }
    match options.get("num_predict").and_then(Value::as_i64) {
        Some(n) if n > 0 => {
            out.insert("max_tokens".into(), json!(n));
        }
        _ => {
            out.insert("max_tokens".into(), json!("most"));
        }
    }
    match v.get("format") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if s.is_empty() => {}
        Some(Value::String(s)) if s == "json" => {
            out.insert("response_format".into(), json!({"type": "json_object"}));
        }
        Some(_) => return Err(bad("format may be \"json\"; a schema is not supported")),
    }
    if let Some(t) = v.get("tools") {
        out.insert("tools".into(), t.clone());
    }
    // the stream is made here, whatever its kind
    out.insert("stream".into(), json!(false));
    let picture = |b64: &Value| -> Option<Value> {
        Some(
            json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", b64.as_str()?)}}),
        )
    };
    let content = |text: &str, images: Option<&Value>| -> Value {
        match images.and_then(Value::as_array).filter(|i| !i.is_empty()) {
            None => text.into(),
            Some(list) => {
                let mut parts: Vec<Value> = list.iter().filter_map(picture).collect();
                parts.push(json!({"type": "text", "text": text}));
                Value::Array(parts)
            }
        }
    };
    let mut messages = Vec::new();
    if path == "/api/chat" {
        for m in v
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("messages is required"))?
        {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            let text = m.get("content").and_then(Value::as_str).unwrap_or("");
            messages.push(json!({"role": role, "content": content(text, m.get("images"))}));
        }
    } else {
        let prompt = v.get("prompt").and_then(Value::as_str).unwrap_or("");
        if v.get("raw").and_then(Value::as_bool) == Some(true) {
            out.insert("prompt".into(), prompt.into());
            return Ok((false, Value::Object(out)));
        }
        if let Some(s) = v
            .get("system")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            messages.push(json!({"role": "system", "content": s}));
        }
        if !prompt.is_empty() {
            messages.push(json!({"role": "user", "content": content(prompt, v.get("images"))}));
        }
    }
    out.insert("messages".into(), messages.into());
    Ok((true, Value::Object(out)))
}

async fn line(s: &mut TcpStream, v: &Value) -> bool {
    let text = format!("{v}\n");
    let frame = format!("{:x}\r\n{text}\r\n", text.len());
    s.write_all(frame.as_bytes()).await.is_ok()
}

/// What needs no model: also answered by a server of several.
pub(crate) async fn general(method: &str, path: &str, models: &[Value], s: &mut TcpStream) -> bool {
    match (method, path) {
        ("GET" | "HEAD", "/") => {
            let text = "Ollama is running";
            let n = text.len().to_string();
            write_head(
                s,
                200,
                &[
                    ("content-type", "text/plain; charset=utf-8"),
                    ("content-length", &n),
                ],
            )
            .await;
            if method == "GET" {
                let _ = s.write_all(text.as_bytes()).await;
            }
        }
        ("GET", "/api/version") => write_json(s, 200, &json!({"version": VERSION})).await,
        ("GET", "/api/tags" | "/api/ps") => write_json(s, 200, &json!({"models": models})).await,
        _ => return false,
    }
    true
}

impl Server {
    pub(crate) async fn ollama(
        self: &Arc<Self>,
        method: &str,
        path: &str,
        body: &[u8],
        s: &mut TcpStream,
    ) -> Result<(), ApiError> {
        let name = &self.cfg.model_name;
        if general(method, path, &[tag(name, 0)], s).await {
            return Ok(());
        }
        if method != "POST" {
            return Err(api_err(
                404,
                "invalid_request_error",
                format!("no such endpoint: {path}"),
            ));
        }
        let v: Value = serde_json::from_slice(body)
            .map_err(|e| api_err(400, "invalid_request_error", format!("invalid JSON: {e}")))?;
        match path {
            "/api/show" => {
                let mut can = vec!["completion"];
                if self.cfg.vision.is_some() {
                    can.push("vision");
                }
                let info = json!({"general.architecture": "weightswarm", "weightswarm.context_length": self.max_seq()});
                write_json(
                    s,
                    200,
                    &json!({"modelfile": "", "parameters": "", "template": "", "details": tag(name, 0)["details"], "model_info": info, "capabilities": can}),
                )
                .await;
                Ok(())
            }
            "/api/embed" | "/api/embeddings" => {
                let t0 = Instant::now();
                let input = v
                    .get("input")
                    .or(v.get("prompt"))
                    .cloned()
                    .unwrap_or(Value::Null);
                let r = self.embed(&json!({ "input": input })).await?;
                let each: Vec<Value> = r["data"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|d| d["embedding"].clone())
                    .collect();
                let out = if path == "/api/embed" {
                    json!({"model": name, "embeddings": each, "total_duration": t0.elapsed().as_nanos() as u64, "prompt_eval_count": r["usage"]["prompt_tokens"]})
                } else {
                    json!({"embedding": each.first()})
                };
                write_json(s, 200, &out).await;
                Ok(())
            }
            "/api/chat" | "/api/generate" => self.ollama_text(path, &v, s).await,
            _ => Err(api_err(
                404,
                "invalid_request_error",
                format!(
                    "{path} is not offered here; models are managed with the weightswarm program"
                ),
            )),
        }
    }

    async fn ollama_text(
        self: &Arc<Self>,
        path: &str,
        v: &Value,
        s: &mut TcpStream,
    ) -> Result<(), ApiError> {
        let name = v
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(&self.cfg.model_name)
            .to_string();
        let (chat, mut ours) = translate(path, v)?;
        let is_chat = path == "/api/chat";
        // the wish for a time to stay loaded comes without a text
        let empty = if chat {
            ours["messages"].as_array().is_none_or(Vec::is_empty)
        } else {
            ours["prompt"] == ""
        };
        let shape = |text: &str| -> Value {
            let mut a = json!({"model": name, "created_at": now(), "done": false});
            if is_chat {
                a["message"] = json!({"role": "assistant", "content": text});
            } else {
                a["response"] = text.into();
            }
            a
        };
        if empty {
            let mut a = shape("");
            a["done"] = true.into();
            a["done_reason"] = "load".into();
            write_json(s, 200, &a).await;
            return Ok(());
        }
        if ours["max_tokens"] == "most" {
            ours["max_tokens"] = json!(self.cfg.max_tokens_cap.min(self.max_seq() / 2).max(1));
        }
        let streaming = v.get("stream").and_then(Value::as_bool).unwrap_or(true);
        let Started { mut rx, t0, .. } = self.begin_fitting(chat, &ours, false).await?;
        if streaming {
            write_head(
                s,
                200,
                &[
                    ("content-type", "application/x-ndjson"),
                    ("transfer-encoding", "chunked"),
                ],
            )
            .await;
        }
        let (mut whole, mut first) = (String::new(), None);
        while let Some(ev) = rx.recv().await {
            match ev {
                Event::Text(t) => {
                    first.get_or_insert_with(Instant::now);
                    if !streaming {
                        whole.push_str(&t);
                    } else if !line(s, &shape(&t)).await {
                        return Ok(()); // dropping rx cancels generation
                    }
                }
                Event::Done {
                    finish,
                    prompt_tokens,
                    completion_tokens,
                    ..
                } => {
                    let mut a = shape(&whole);
                    let all = t0.elapsed().as_nanos() as u64;
                    let eval = first.map_or(0, |f| f.elapsed().as_nanos() as u64);
                    a["done"] = true.into();
                    a["done_reason"] = finish.into();
                    a["total_duration"] = all.into();
                    a["load_duration"] = 0.into();
                    a["prompt_eval_count"] = prompt_tokens.into();
                    a["prompt_eval_duration"] = (all - eval.min(all)).into();
                    a["eval_count"] = completion_tokens.into();
                    a["eval_duration"] = eval.into();
                    self.record_latency(t0, first, completion_tokens);
                    if streaming {
                        line(s, &a).await;
                    } else {
                        write_json(s, 200, &a).await;
                    }
                }
                Event::Failed(m) if streaming => {
                    line(s, &json!({ "error": m })).await;
                }
                Event::Failed(m) => return Err(api_err(500, "server_error", m)),
            }
        }
        if streaming {
            let _ = s.write_all(b"0\r\n\r\n").await;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_are_right() {
        assert_eq!(date(0), "1970-01-01T00:00:00Z");
        assert_eq!(date(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(
            date(1_798_212_345),
            "2026-12-25T14:05:45Z".replace("14:05:45", "15:25:45")
        );
    }

    #[test]
    fn requests_are_translated() {
        let v = json!({"model": "m:latest", "messages": [{"role": "user", "content": "hi", "images": ["QUJD"]}],
            "options": {"num_predict": 5, "top_k": 3, "stop": ["x"]}, "format": "json"});
        let (chat, o) = translate("/api/chat", &v).ok().unwrap();
        assert!(chat);
        assert_eq!(
            (&o["model"], &o["max_tokens"], &o["top_k"]),
            (&json!("m"), &json!(5), &json!(3))
        );
        assert_eq!(o["messages"][0]["content"][1]["text"], "hi");
        assert_eq!(o["response_format"]["type"], "json_object");
        let (chat, o) = translate("/api/generate", &json!({"prompt": "a", "raw": true}))
            .ok()
            .unwrap();
        assert!(!chat && o["prompt"] == "a" && o["max_tokens"] == "most");
        let (_, o) = translate("/api/generate", &json!({"prompt": "a", "system": "s"}))
            .ok()
            .unwrap();
        assert_eq!(o["messages"].as_array().unwrap().len(), 2);
        assert!(translate("/api/chat", &json!({})).is_err());
        assert!(
            translate(
                "/api/chat",
                &json!({"messages": [], "format": {"type": "object"}})
            )
            .is_err()
        );
    }
}
