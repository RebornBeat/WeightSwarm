//! Whisper models behind the HTTP interface of OpenAI's transcription service: `POST /v1/audio/transcriptions` and
//! `/v1/audio/translations` with a form of `file`, `model`, `language` and `response_format`, as chat programs send it for their
//! microphone button.

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::json;
use tokio::io::AsyncWriteExt;
use tokio::net::{TcpListener, TcpStream};

use crate::server::{
    ApiError, Req, api_err, authorize, read_request, write_error, write_head, write_json,
};
use crate::speech::{Listen, Segment, Sound, SpeechModel, Transcript};

pub struct SpeechServerConfig {
    pub model_name: String,
    pub api_key: Option<String>,
    /// Recordings that may wait while one is heard.
    pub max_waiting: usize,
    /// Largest recording as sent, bytes.
    pub max_body_bytes: usize,
}

impl Default for SpeechServerConfig {
    fn default() -> Self {
        SpeechServerConfig {
            model_name: "whisper".into(),
            api_key: None,
            max_waiting: 8,
            // what OpenAI's service takes
            max_body_bytes: 25 << 20,
        }
    }
}

pub struct SpeechServer {
    model: Arc<SpeechModel>,
    cfg: SpeechServerConfig,
    /// One recording at a time: each uses all threads.
    turn: tokio::sync::Semaphore,
    inside: AtomicUsize,
}

/// `00:01:02,345`
pub fn clock(seconds: f64, point: char) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{point}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// One subtitle, as SRT (`,`) or WebVTT (`.`) writes it.
pub fn caption(n: usize, s: &Segment, point: char) -> String {
    let number = if point == ',' {
        format!("{n}\n")
    } else {
        String::new()
    };
    format!(
        "{number}{} --> {}\n{}\n\n",
        clock(s.start, point),
        clock(s.end, point),
        s.text.trim()
    )
}

/// The parts of a `multipart/form-data` body: name and content.
fn form<'a>(content_type: &str, body: &'a [u8]) -> Option<Vec<(String, &'a [u8])>> {
    let (kind, rest) = content_type.split_once(';')?;
    if !kind.trim().eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    let boundary = rest.split(';').find_map(|p| {
        let (k, v) = p.trim().split_once('=')?;
        k.eq_ignore_ascii_case("boundary")
            .then(|| v.trim_matches('"').to_string())
    })?;
    if boundary.is_empty() || boundary.len() > 70 {
        return None;
    }
    let find = |hay: &[u8], needle: &[u8]| hay.windows(needle.len()).position(|w| w == needle);
    let first = format!("--{boundary}");
    let next = format!("\r\n--{boundary}");
    let mut at = find(body, first.as_bytes())? + first.len();
    let mut out = Vec::new();
    loop {
        let rest = &body[at..];
        if rest.starts_with(b"--") {
            return Some(out);
        }
        let rest = rest.strip_prefix(b"\r\n")?;
        let head_end = find(&rest[..rest.len().min(8 << 10)], b"\r\n\r\n")?;
        let head = std::str::from_utf8(&rest[..head_end]).ok()?;
        let data = &rest[head_end + 4..];
        let len = find(data, next.as_bytes())?;
        let name = head
            .split("\r\n")
            .find(|l| l.to_ascii_lowercase().starts_with("content-disposition:"))?
            .split(';')
            .find_map(|p| p.trim().strip_prefix("name="))?;
        out.push((name.trim_matches('"').to_string(), &data[..len]));
        at = body.len() - data.len() + len + next.len();
        if out.len() > 64 {
            return None;
        }
    }
}

impl SpeechServer {
    pub fn new(model: Arc<SpeechModel>, cfg: SpeechServerConfig) -> Arc<SpeechServer> {
        Arc::new(SpeechServer {
            model,
            cfg,
            turn: tokio::sync::Semaphore::new(1),
            inside: AtomicUsize::new(0),
        })
    }

    /// Recordings being heard or waiting.
    pub fn in_flight(&self) -> usize {
        self.inside.load(Ordering::Relaxed)
    }

    async fn handle(self: &Arc<Self>, req: Req, s: &mut TcpStream) -> Result<(), ApiError> {
        let path = req.path.split('?').next().unwrap_or("");
        if path != "/health" {
            authorize(&req, self.cfg.api_key.as_deref(), s)?;
        }
        match (req.method.as_str(), path) {
            ("GET", "/health") => write_json(s, 200, &json!({"status": "ok"})).await,
            ("GET", "/v1/models") => {
                let m = json!({"id": self.cfg.model_name, "object": "model", "owned_by": "weightswarm"});
                write_json(s, 200, &json!({"object": "list", "data": [m]})).await
            }
            ("POST", "/v1/audio/transcriptions") => return self.hear(req, false, s).await,
            ("POST", "/v1/audio/translations") => return self.hear(req, true, s).await,
            _ => {
                return Err(api_err(
                    404,
                    "invalid_request_error",
                    format!("no such endpoint: {path}"),
                ));
            }
        }
        Ok(())
    }

    async fn hear(
        self: &Arc<Self>,
        req: Req,
        translate: bool,
        s: &mut TcpStream,
    ) -> Result<(), ApiError> {
        let bad = |m: String| api_err(400, "invalid_request_error", m);
        let parts = form(req.header("content-type"), &req.body).ok_or_else(|| {
            bad("the request must be a multipart/form-data form with a 'file'".into())
        })?;
        let text = |name: &str| {
            let v = parts.iter().find(|p| p.0 == name)?.1;
            std::str::from_utf8(v)
                .ok()
                .map(str::trim)
                .filter(|v| !v.is_empty())
        };
        let file = parts
            .iter()
            .find(|p| p.0 == "file")
            .ok_or_else(|| bad("the form has no 'file'".into()))?
            .1
            .to_vec();
        let format = text("response_format").unwrap_or("json").to_string();
        if !["json", "text", "srt", "vtt", "verbose_json"].contains(&format.as_str()) {
            return Err(bad(format!(
                "response_format '{format}' is not one of json, text, srt, vtt, verbose_json"
            )));
        }
        let how = Listen {
            language: text("language").map(str::to_ascii_lowercase),
            translate,
        };
        struct Inside<'a>(&'a AtomicUsize);
        impl Drop for Inside<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let before = self.inside.fetch_add(1, Ordering::Relaxed);
        let _inside = Inside(&self.inside);
        if before > self.cfg.max_waiting {
            return Err(api_err(
                503,
                "server_busy",
                "too many recordings are waiting",
            ));
        }
        let _turn = self
            .turn
            .acquire()
            .await
            .map_err(|e| api_err(500, "server_error", e.to_string()))?;
        let me = self.clone();
        let heard = tokio::task::spawn_blocking(move || {
            let sound = Sound::from_bytes(&file)?;
            me.model
                .transcribe(&sound, &how, &mut |_| {})
                .map(|t| (t, sound.seconds()))
        });
        let (t, seconds) = heard
            .await
            .map_err(|e| api_err(500, "server_error", e.to_string()))?
            .map_err(|e| bad(e.to_string()))?;
        self.answer(&format, translate, &t, seconds, s).await;
        Ok(())
    }

    async fn answer(
        &self,
        format: &str,
        translate: bool,
        t: &Transcript,
        seconds: f64,
        s: &mut TcpStream,
    ) {
        let captions = |point| -> String {
            t.segments
                .iter()
                .enumerate()
                .map(|(i, g)| caption(i + 1, g, point))
                .collect()
        };
        let (kind, body) = match format {
            "json" => return write_json(s, 200, &json!({ "text": t.text })).await,
            "verbose_json" => {
                let segments: Vec<_> = t
                    .segments
                    .iter()
                    .enumerate()
                    .map(|(i, g)| json!({"id": i, "start": g.start, "end": g.end, "text": g.text, "tokens": g.tokens}))
                    .collect();
                let task = if translate { "translate" } else { "transcribe" };
                let v = json!({"task": task, "language": t.language, "duration": seconds, "text": t.text, "segments": segments});
                return write_json(s, 200, &v).await;
            }
            "srt" => ("application/x-subrip; charset=utf-8", captions(',')),
            "vtt" => (
                "text/vtt; charset=utf-8",
                format!("WEBVTT\n\n{}", captions('.')),
            ),
            _ => ("text/plain; charset=utf-8", format!("{}\n", t.text)),
        };
        write_head(
            s,
            200,
            &[
                ("content-type", kind),
                ("content-length", &body.len().to_string()),
            ],
        )
        .await;
        let _ = s.write_all(body.as_bytes()).await;
    }

    async fn connection(self: Arc<Self>, mut s: TcpStream) {
        let req = tokio::time::timeout(
            Duration::from_secs(60),
            read_request(&mut s, self.cfg.max_body_bytes),
        );
        let done = match req.await {
            Ok(Ok(r)) => self.handle(r, &mut s).await,
            Ok(Err(e)) => Err(e),
            Err(_) => Err(api_err(
                408,
                "invalid_request_error",
                "timed out reading the request",
            )),
        };
        if let Err(e) = done {
            write_error(&mut s, e).await;
        }
        let _ = s.shutdown().await;
    }
}

/// Answers until `shutdown` resolves, then lets what was begun finish (up to 30 s).
pub async fn serve(
    listener: TcpListener,
    server: Arc<SpeechServer>,
    shutdown: impl Future<Output = ()>,
) {
    let mut tasks = tokio::task::JoinSet::new();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            _ = &mut shutdown => break,
            accepted = listener.accept() => {
                if let Ok((mut s, _)) = accepted {
                    if tasks.len() >= 64 {
                        tasks.spawn(async move { write_error(&mut s, api_err(503, "server_busy", "too many open connections")).await });
                    } else {
                        tasks.spawn(server.clone().connection(s));
                    }
                }
            }
            Some(_) = tasks.join_next(), if !tasks.is_empty() => {}
        }
    }
    let _ = tokio::time::timeout(Duration::from_secs(30), async {
        while tasks.join_next().await.is_some() {}
    })
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forms_are_read_and_broken_ones_are_not() {
        let body = b"--XY\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRI\r\nFF--X\r\n--XY\r\ncontent-disposition: form-data; name=\"language\"\r\n\r\nen\r\n--XY--\r\n";
        let f = form("multipart/form-data; boundary=XY", body).unwrap();
        assert_eq!(
            f,
            [
                ("file".to_string(), &b"RI\r\nFF--X"[..]),
                ("language".to_string(), &b"en"[..])
            ]
        );
        assert_eq!(
            form("Multipart/Form-Data; boundary=\"XY\"", body)
                .unwrap()
                .len(),
            2
        );
        assert!(form("application/json", body).is_none());
        assert!(form("multipart/form-data; boundary=", body).is_none());
        for cut in 0..body.len() - 4 {
            assert!(
                form("multipart/form-data; boundary=XY", &body[..cut]).is_none(),
                "{cut}"
            );
        }
    }

    #[test]
    fn captions() {
        let s = Segment {
            start: 1.0,
            end: 3723.4564,
            text: " hello ".into(),
            tokens: vec![],
        };
        assert_eq!(
            caption(2, &s, ','),
            "2\n00:00:01,000 --> 01:02:03,456\nhello\n\n"
        );
        assert_eq!(
            caption(2, &s, '.'),
            "00:00:01.000 --> 01:02:03.456\nhello\n\n"
        );
        assert_eq!(clock(-1.0, '.'), "00:00:00.000");
    }
}
