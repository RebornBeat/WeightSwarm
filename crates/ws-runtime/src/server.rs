//! An OpenAI-compatible HTTP server over the engine.
//!
//! `POST /v1/completions`, `POST /v1/chat/completions` (with SSE streaming),
//! `GET /v1/models`, `GET /health` and `GET /metrics`. The HTTP layer is
//! small and strict: bounded headers and bodies, read timeouts, one request
//! per connection, optional bearer-token authentication, and a concurrency
//! limit that answers 503 rather than queueing without bound. Idle engines
//! are pooled so a chat that extends an earlier conversation reuses the KV
//! cache of the matching prefix.

use crate::engine::{Engine, GenParams};
use crate::kv::KvFormat;
use crate::model::Model;
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::Tokenizer;
use serde_json::{Value, json};
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, mpsc};
use ws_spec::draft::NgramDrafter;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_name: String,
    pub max_concurrent: usize,
    pub max_body_bytes: usize,
    /// Upper bound on `max_tokens` a client may ask for.
    pub max_tokens_cap: usize,
    pub kv: KvFormat,
    /// Bearer token required on every request except `/health`.
    pub api_key: Option<String>,
    /// Use n-gram speculative decoding with this many drafted tokens.
    pub speculative: Option<usize>,
    /// Use lookahead (Jacobi) decoding with this configuration: exact like plain decoding, fewer passes on repetitive text.
    pub lookahead: Option<ws_spec::lookahead::LookaheadConfig>,
    pub read_timeout: Duration,
    /// Simultaneous open connections (reading, waiting or streaming); beyond it new ones get 503 at once.
    pub max_connections: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            model_name: "weightswarm".into(),
            max_concurrent: 4,
            max_body_bytes: 1 << 20,
            max_tokens_cap: 4096,
            kv: KvFormat::F32,
            api_key: None,
            speculative: None,
            lookahead: None,
            read_timeout: Duration::from_secs(10),
            max_connections: 256,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Metrics {
    pub requests: u64,
    pub rejected_busy: u64,
    pub prompt_tokens: u64,
    pub reused_prefix_tokens: u64,
    pub generated_tokens: u64,
}

pub struct Server {
    model: Arc<Model>,
    tokenizer: Arc<Tokenizer>,
    cfg: ServerConfig,
    /// Exposed so embedders (and tests) can reserve capacity.
    pub slots: Arc<Semaphore>,
    pool: Mutex<Vec<Engine>>,
    /// Submission side of the continuous-batching worker (plain decoding only).
    batch_tx: Mutex<Option<std::sync::mpsc::Sender<crate::batch::Request>>>,
    json_texts: std::sync::OnceLock<Arc<Vec<Option<String>>>>,
    counters: [AtomicU64; 5],
    /// Queue, time-to-first-token, time-per-output-token and request latency distributions.
    pub latency: Arc<crate::metrics::Latency>,
    next_id: AtomicU64,
}

struct Req {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

struct ApiError {
    status: u16,
    kind: &'static str,
    message: String,
}

fn api_err(status: u16, kind: &'static str, message: impl Into<String>) -> ApiError {
    ApiError {
        status,
        kind,
        message: message.into(),
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

/// Releases generated text only once it can no longer change: it holds back
/// incomplete UTF-8 and any suffix that might still grow into a stop string,
/// and cuts at the first stop string.
struct Detok {
    tok: Arc<Tokenizer>,
    ids: Vec<u32>,
    sent: usize,
    stops: Vec<String>,
    stopped: bool,
}

impl Detok {
    fn new(tok: Arc<Tokenizer>, stops: Vec<String>) -> Detok {
        Detok {
            tok,
            ids: Vec::new(),
            sent: 0,
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            stopped: false,
        }
    }

    fn release(&mut self, flush: bool) -> String {
        let text = self.tok.decode(&self.ids);
        let mut end = text.len();
        if let Some(cut) = self
            .stops
            .iter()
            .filter_map(|s| {
                text[self.sent.min(text.len())..]
                    .find(s.as_str())
                    .map(|p| p + self.sent)
            })
            .min()
        {
            end = cut;
            self.stopped = true;
        } else if !flush {
            // hold back an incomplete character and anything that could become a stop string
            while end > self.sent
                && (!text.is_char_boundary(end) || text[..end].ends_with('\u{FFFD}'))
            {
                end -= 1;
            }
            let longest = self.stops.iter().map(|s| s.len()).max().unwrap_or(0);
            for k in (1..longest).rev() {
                if end >= self.sent + k
                    && text.is_char_boundary(end - k)
                    && self
                        .stops
                        .iter()
                        .any(|s| s.starts_with(&text[end - k..end]))
                {
                    end -= k;
                    break;
                }
            }
        }
        if end <= self.sent {
            return String::new();
        }
        let out = text[self.sent..end].to_string();
        self.sent = end;
        out
    }

    fn push(&mut self, id: u32) -> String {
        self.ids.push(id);
        self.release(false)
    }

    fn finish(&mut self) -> String {
        self.release(true)
    }
}

struct Params {
    max_tokens: usize,
    sampler: SamplerConfig,
    stop: Vec<String>,
    stream: bool,
    /// `response_format: {"type": "json_object"}`: only output that is a valid JSON object or array.
    json: bool,
}

fn parse_params(
    v: &Value,
    cap: usize,
    default_max: usize,
) -> std::result::Result<Params, ApiError> {
    let bad = |m: &str| Err(api_err(400, "invalid_request_error", m));
    let num = |k: &str| v.get(k).filter(|x| !x.is_null());
    let max_tokens = match num("max_tokens") {
        None => default_max.min(cap),
        Some(x) => match x.as_u64() {
            Some(n) if n >= 1 => (n as usize).min(cap),
            _ => return bad("max_tokens must be a positive integer"),
        },
    };
    let temperature = match num("temperature") {
        None => 0.8,
        Some(x) => match x.as_f64() {
            Some(t) if (0.0..=5.0).contains(&t) => t as f32,
            _ => return bad("temperature must be between 0 and 5"),
        },
    };
    let top_p = match num("top_p") {
        None => 1.0,
        Some(x) => match x.as_f64() {
            Some(p) if p > 0.0 && p <= 1.0 => p as f32,
            _ => return bad("top_p must be in (0, 1]"),
        },
    };
    let top_k = match num("top_k") {
        None => 0,
        Some(x) => match x.as_u64() {
            Some(k) => k as usize,
            None => return bad("top_k must be a non-negative integer"),
        },
    };
    let seed = match num("seed") {
        None => 0,
        Some(x) => match x.as_u64() {
            Some(s) => s,
            None => return bad("seed must be a non-negative integer"),
        },
    };
    let stop = match num("stop") {
        None => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) if a.len() <= 4 && a.iter().all(|x| x.is_string()) => a
            .iter()
            .map(|x| x.as_str().unwrap_or_default().to_string())
            .collect(),
        _ => return bad("stop must be a string or an array of at most 4 strings"),
    };
    let stream = match num("stream") {
        None => false,
        Some(x) => match x.as_bool() {
            Some(b) => b,
            None => return bad("stream must be a boolean"),
        },
    };
    let json = match v.get("response_format").filter(|x| !x.is_null()) {
        None => false,
        Some(f) => match f.get("type").and_then(|t| t.as_str()) {
            Some("json_object") => true,
            Some("text") => false,
            _ => return bad("response_format.type must be \"text\" or \"json_object\""),
        },
    };
    Ok(Params {
        json,
        max_tokens,
        sampler: SamplerConfig {
            temperature,
            top_k,
            top_p,
            repetition_penalty: 1.0,
            seed,
        },
        stop,
        stream,
    })
}

enum Event {
    Text(String),
    Done {
        finish: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Failed(String),
}

impl Server {
    pub fn new(model: Arc<Model>, tokenizer: Arc<Tokenizer>, cfg: ServerConfig) -> Arc<Server> {
        let slots = Arc::new(Semaphore::new(cfg.max_concurrent.max(1)));
        Arc::new(Server {
            model,
            tokenizer,
            cfg,
            slots,
            pool: Mutex::new(Vec::new()),
            batch_tx: Mutex::new(None),
            json_texts: std::sync::OnceLock::new(),
            counters: Default::default(),
            latency: Arc::default(),
            next_id: AtomicU64::new(1),
        })
    }

    pub fn metrics(&self) -> Metrics {
        let c = |i: usize| self.counters[i].load(Ordering::Relaxed);
        Metrics {
            requests: c(0),
            rejected_busy: c(1),
            prompt_tokens: c(2),
            reused_prefix_tokens: c(3),
            generated_tokens: c(4),
        }
    }

    /// Records the latency of one finished request: time to first text, mean time per later token, and the whole request.
    fn record_latency(
        &self,
        started: std::time::Instant,
        first_text: Option<std::time::Instant>,
        completion_tokens: usize,
    ) {
        let end = std::time::Instant::now();
        self.latency.e2e.observe(end - started);
        if let Some(first) = first_text {
            self.latency.ttft.observe(first - started);
            if completion_tokens > 1 {
                self.latency
                    .tpot
                    .observe((end - first) / (completion_tokens as u32 - 1));
            }
        }
    }

    /// Requests currently holding a slot.
    pub fn in_flight(&self) -> usize {
        self.cfg
            .max_concurrent
            .max(1)
            .saturating_sub(self.slots.available_permits())
    }

    fn bump(&self, i: usize, n: u64) {
        self.counters[i].fetch_add(n, Ordering::Relaxed);
    }

    fn stop_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = [
            "<|endoftext|>",
            "</s>",
            "<|im_end|>",
            "<|eot_id|>",
            "<end_of_turn>",
        ]
        .iter()
        .filter_map(|s| self.tokenizer.token_id(s))
        .collect();
        ids.extend(crate::chat::ChatTemplate::detect(&self.tokenizer).end_tokens(&self.tokenizer));
        ids.extend(self.tokenizer.eos.iter().copied());
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Takes the idle engine whose context shares the longest prefix with `prompt`.
    fn checkout(&self, prompt: &[u32]) -> Engine {
        let mut pool = self.pool.lock().unwrap_or_else(|p| p.into_inner());
        let best = pool
            .iter()
            .enumerate()
            .map(|(i, e)| {
                (
                    e.tokens()
                        .iter()
                        .zip(prompt)
                        .take_while(|(a, b)| a == b)
                        .count(),
                    i,
                )
            })
            .max();
        match best {
            Some((n, i)) if n > 0 => pool.swap_remove(i),
            _ => match pool.pop() {
                Some(e) => e,
                None => Engine::new(self.model.clone(), self.cfg.kv),
            },
        }
    }

    fn checkin(&self, e: Engine) {
        let mut pool = self.pool.lock().unwrap_or_else(|p| p.into_inner());
        pool.push(e);
        let cap = self.cfg.max_concurrent.max(1);
        while pool.len() > cap {
            pool.remove(0);
        }
    }

    /// Starts (once) the thread that owns the batch engine: it admits queued
    /// requests, runs one batched step at a time and mirrors the engine's
    /// counters into the server's metrics. It exits when the server is dropped.
    fn batch_sender(self: &Arc<Self>) -> std::sync::mpsc::Sender<crate::batch::Request> {
        let mut g = self.batch_tx.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(tx) = g.as_ref() {
            return tx.clone();
        }
        let (tx, rx) = std::sync::mpsc::channel::<crate::batch::Request>();
        let weak = Arc::downgrade(self);
        let model = self.model.clone();
        let latency = self.latency.clone();
        let cfg = crate::batch::BatchConfig {
            max_seqs: self.cfg.max_concurrent.max(1),
            kv: self.cfg.kv,
            ..Default::default()
        };
        std::thread::spawn(move || {
            let mut engine = crate::batch::BatchEngine::new(model, cfg);
            engine.queue_times = latency.queue.clone();
            let mut seen = crate::batch::BatchStats::default();
            loop {
                // pull in everything that has arrived; sleep only when there is nothing to do
                loop {
                    match rx.try_recv() {
                        Ok(r) => engine.submit(r),
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                    }
                }
                if !engine.has_work() {
                    match rx.recv_timeout(Duration::from_millis(200)) {
                        Ok(r) => engine.submit(r),
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            if weak.strong_count() == 0 {
                                return;
                            }
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
                    }
                    continue;
                }
                let info = engine.step();
                let Some(server) = weak.upgrade() else { return };
                let st = &engine.stats;
                server.bump(2, st.prompt_tokens - seen.prompt_tokens);
                server.bump(3, st.reused_prefix_tokens - seen.reused_prefix_tokens);
                server.bump(4, st.generated_tokens - seen.generated_tokens);
                seen = st.clone();
                // every active sequence is paused on a slow client: do not spin
                if info.decoded == 0 && info.prefill_tokens == 0 && info.finished == 0 {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
        });
        *g = Some(tx.clone());
        tx
    }

    /// Batched path: submits the request to the shared engine and turns its
    /// token stream into text events (with stop-string handling) on a task.
    fn spawn_batched(
        self: &Arc<Self>,
        prompt: Vec<u32>,
        p: Params,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) -> mpsc::Receiver<Event> {
        let (out_tx, out_rx) = mpsc::channel::<Event>(64);
        let (ev_tx, mut ev_rx) = mpsc::channel::<crate::batch::Ev>(64);
        struct TokioSink(mpsc::Sender<crate::batch::Ev>);
        impl crate::batch::Sink for TokioSink {
            fn ready(&self) -> bool {
                self.0.capacity() > 0
            }
            fn closed(&self) -> bool {
                self.0.is_closed()
            }
            fn send(&mut self, ev: crate::batch::Ev) -> crate::batch::Sent {
                match self.0.try_send(ev) {
                    Ok(()) => crate::batch::Sent::Ok,
                    Err(mpsc::error::TrySendError::Full(_)) => crate::batch::Sent::Full,
                    Err(mpsc::error::TrySendError::Closed(_)) => crate::batch::Sent::Closed,
                }
            }
        }
        let stop_ids = self.stop_ids();
        let prompt_len = prompt.len();
        let constraint: Option<Box<dyn crate::json::Constraint>> = p.json.then(|| {
            let texts = self
                .json_texts
                .get_or_init(|| Arc::new(self.tokenizer.token_texts()))
                .clone();
            Box::new(crate::json::JsonConstraint::new(texts, true))
                as Box<dyn crate::json::Constraint>
        });
        let request = crate::batch::Request {
            prompt,
            params: GenParams {
                max_new: p.max_tokens,
                stop: stop_ids.clone(),
            },
            sampler: p.sampler.clone(),
            sink: Box::new(TokioSink(ev_tx)),
            constraint,
        };
        if self.batch_sender().send(request).is_err() {
            let _ = out_tx.try_send(Event::Failed("the batch worker is not running".into()));
            return out_rx;
        }
        let tokenizer = self.tokenizer.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let mut detok = Detok::new(tokenizer, p.stop.clone());
            let mut completion = 0usize;
            let mut stopped_early = false;
            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    crate::batch::Ev::Token(t) => {
                        completion += 1;
                        if stop_ids.contains(&t) {
                            continue; // the Done event that follows carries the reason
                        }
                        let piece = detok.push(t);
                        if !piece.is_empty() && out_tx.send(Event::Text(piece)).await.is_err() {
                            return; // client gone: dropping ev_rx cancels the sequence
                        }
                        if detok.stopped {
                            stopped_early = true;
                            break; // dropping ev_rx tells the engine to stop
                        }
                    }
                    crate::batch::Ev::Done(f) => {
                        let tail = detok.finish();
                        if !tail.is_empty() {
                            let _ = out_tx.send(Event::Text(tail)).await;
                        }
                        let finish = match f {
                            crate::batch::Finish::Stop => "stop",
                            crate::batch::Finish::Length => "length",
                        };
                        let _ = out_tx
                            .send(Event::Done {
                                finish,
                                prompt_tokens: prompt_len,
                                completion_tokens: completion,
                            })
                            .await;
                        return;
                    }
                    crate::batch::Ev::Failed(m) => {
                        let _ = out_tx.send(Event::Failed(m)).await;
                        return;
                    }
                }
            }
            if stopped_early {
                let tail = detok.finish();
                if !tail.is_empty() {
                    let _ = out_tx.send(Event::Text(tail)).await;
                }
                let _ = out_tx
                    .send(Event::Done {
                        finish: "stop",
                        prompt_tokens: prompt_len,
                        completion_tokens: completion,
                    })
                    .await;
            }
        });
        out_rx
    }

    /// Runs generation on a blocking thread, sending text events as they become safe to release.
    fn spawn_generation(
        self: &Arc<Self>,
        prompt: Vec<u32>,
        p: Params,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) -> mpsc::Receiver<Event> {
        if self.cfg.speculative.is_none() && self.cfg.lookahead.is_none() {
            return self.spawn_batched(prompt, p, permit);
        }
        let (tx, rx) = mpsc::channel::<Event>(64);
        let me = self.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let mut engine = me.checkout(&prompt);
            let mut sampler = Sampler::new(p.sampler.clone());
            let stop_ids = me.stop_ids();
            let params = GenParams {
                max_new: p.max_tokens,
                stop: stop_ids.clone(),
            };
            let mut detok = Detok::new(me.tokenizer.clone(), p.stop.clone());
            let mut hit_stop_token = false;
            let mut completion = 0usize;
            let before = engine.stats.clone();
            let mut on_token = |t: u32| -> bool {
                completion += 1;
                if stop_ids.contains(&t) {
                    hit_stop_token = true;
                    return false;
                }
                let piece = detok.push(t);
                if !piece.is_empty() && tx.blocking_send(Event::Text(piece)).is_err() {
                    return false; // the client went away
                }
                !detok.stopped
            };
            let result = match (&me.cfg.lookahead, me.cfg.speculative) {
                (Some(cfg), _) => engine.generate_lookahead_streaming(
                    &prompt,
                    &params,
                    &mut sampler,
                    &mut ws_spec::lookahead::Lookahead::new(cfg.clone()),
                    &mut on_token,
                ),
                (None, Some(g)) => engine.generate_speculative_streaming(
                    &prompt,
                    &params,
                    &mut sampler,
                    &mut NgramDrafter::default(),
                    g.max(1),
                    &mut on_token,
                ),
                (None, None) => {
                    engine.generate_streaming(&prompt, &params, &mut sampler, &mut on_token)
                }
            };
            let generated = result.as_ref().map(|r| r.len()).unwrap_or(0);
            let ended_on_stop = hit_stop_token || detok.stopped;
            let tail = detok.finish();
            let s = &engine.stats;
            me.bump(2, (s.prompt_tokens - before.prompt_tokens) as u64);
            me.bump(3, (s.reused_prefix - before.reused_prefix) as u64);
            me.bump(4, (s.generated - before.generated) as u64);
            let _ = match result {
                Ok(_) => {
                    if !tail.is_empty() {
                        let _ = tx.blocking_send(Event::Text(tail));
                    }
                    let finish = if ended_on_stop
                        || generated < p.max_tokens && generated < me.model.cfg.max_seq
                    {
                        "stop"
                    } else {
                        "length"
                    };
                    tx.blocking_send(Event::Done {
                        finish,
                        prompt_tokens: prompt.len(),
                        completion_tokens: completion,
                    })
                }
                Err(e) => tx.blocking_send(Event::Failed(e.to_string())),
            };
            me.checkin(engine);
        });
        rx
    }

    fn chat_prompt(&self, messages: &[Value]) -> std::result::Result<String, ApiError> {
        let mut parsed = Vec::with_capacity(messages.len());
        for m in messages {
            let (Some(role), Some(content)) = (
                m.get("role").and_then(|r| r.as_str()),
                m.get("content").and_then(|c| c.as_str()),
            ) else {
                return Err(api_err(
                    400,
                    "invalid_request_error",
                    "every message needs a string 'role' and 'content'",
                ));
            };
            if !matches!(role, "system" | "user" | "assistant") {
                return Err(api_err(
                    400,
                    "invalid_request_error",
                    format!("unsupported role '{role}'"),
                ));
            }
            parsed.push(crate::chat::Message { role, content });
        }
        Ok(crate::chat::ChatTemplate::detect(&self.tokenizer).render(&parsed))
    }

    async fn handle(
        self: &Arc<Self>,
        req: Req,
        stream: &mut TcpStream,
    ) -> std::result::Result<(), ApiError> {
        let path = req.path.split('?').next().unwrap_or("");
        if path != "/health"
            && let Some(key) = &self.cfg.api_key
        {
            let given = req
                .headers
                .iter()
                .find(|(k, _)| k == "authorization")
                .map(|(_, v)| v.as_str())
                .unwrap_or("");
            if !constant_time_eq(
                given.strip_prefix("Bearer ").unwrap_or("").as_bytes(),
                key.as_bytes(),
            ) {
                return Err(api_err(
                    401,
                    "authentication_error",
                    "missing or invalid API key",
                ));
            }
        }
        match (req.method.as_str(), path) {
            ("GET", "/health") => {
                write_json(stream, 200, &json!({"status": "ok"})).await;
                Ok(())
            }
            ("GET", "/v1/models") => {
                write_json(stream, 200, &json!({"object": "list", "data": [{"id": self.cfg.model_name, "object": "model", "owned_by": "weightswarm"}]})).await;
                Ok(())
            }
            ("GET", "/metrics") => {
                let m = self.metrics();
                let mut v = json!({"requests": m.requests, "rejected_busy": m.rejected_busy, "prompt_tokens": m.prompt_tokens, "reused_prefix_tokens": m.reused_prefix_tokens, "generated_tokens": m.generated_tokens, "in_flight": self.in_flight(), "latency": self.latency.summary()});
                if let Some(p) = crate::metrics::process_stats() {
                    v["process"] = json!({"minor_page_faults": p.minor_faults, "major_page_faults": p.major_faults, "resident_bytes": p.resident_bytes});
                }
                write_json(stream, 200, &v).await;
                Ok(())
            }
            ("GET", "/metrics/prometheus") => {
                let m = self.metrics();
                let mut body = String::new();
                for (name, help, v) in [
                    (
                        "weightswarm_requests_total",
                        "Completion requests accepted.",
                        m.requests,
                    ),
                    (
                        "weightswarm_rejected_busy_total",
                        "Requests refused because every slot was busy.",
                        m.rejected_busy,
                    ),
                    (
                        "weightswarm_prompt_tokens_total",
                        "Prompt tokens received.",
                        m.prompt_tokens,
                    ),
                    (
                        "weightswarm_reused_prefix_tokens_total",
                        "Prompt tokens served from the shared prefix cache.",
                        m.reused_prefix_tokens,
                    ),
                    (
                        "weightswarm_generated_tokens_total",
                        "Tokens generated.",
                        m.generated_tokens,
                    ),
                ] {
                    body.push_str(&format!(
                        "# HELP {name} {help}\n# TYPE {name} counter\n{name} {v}\n"
                    ));
                }
                body.push_str(&format!("# HELP weightswarm_requests_in_flight Requests holding a decoding slot.\n# TYPE weightswarm_requests_in_flight gauge\nweightswarm_requests_in_flight {}\n", self.in_flight()));
                self.latency.render(&mut body);
                crate::metrics::render_process(&mut body);
                write_head(
                    stream,
                    200,
                    &[
                        ("content-type", "text/plain; version=0.0.4"),
                        ("content-length", &body.len().to_string()),
                    ],
                )
                .await;
                let _ = stream.write_all(body.as_bytes()).await;
                Ok(())
            }
            ("POST", "/v1/completions") | ("POST", "/v1/chat/completions") => {
                let chat = path.ends_with("chat/completions");
                let v: Value = serde_json::from_slice(&req.body).map_err(|e| {
                    api_err(400, "invalid_request_error", format!("invalid JSON: {e}"))
                })?;
                let params = parse_params(&v, self.cfg.max_tokens_cap, 256)?;
                let prompt_text = if chat {
                    let msgs = v
                        .get("messages")
                        .and_then(|m| m.as_array())
                        .filter(|m| !m.is_empty())
                        .ok_or_else(|| {
                            api_err(
                                400,
                                "invalid_request_error",
                                "'messages' must be a non-empty array",
                            )
                        })?;
                    self.chat_prompt(msgs)?
                } else {
                    v.get("prompt")
                        .and_then(|p| p.as_str())
                        .ok_or_else(|| {
                            api_err(400, "invalid_request_error", "'prompt' must be a string")
                        })?
                        .to_string()
                };
                let prompt = self.tokenizer.encode_prompt(&prompt_text);
                if prompt.is_empty() {
                    return Err(api_err(400, "invalid_request_error", "the prompt is empty"));
                }
                if let Some(t) = prompt.iter().find(|t| **t as usize >= self.model.cfg.vocab) {
                    return Err(api_err(
                        400,
                        "invalid_request_error",
                        format!(
                            "tokenizer id {t} is outside the model vocabulary (tokenizer and model do not match)"
                        ),
                    ));
                }
                let room = self.model.cfg.max_seq.saturating_sub(prompt.len() + 1);
                if room == 0 {
                    return Err(api_err(
                        400,
                        "invalid_request_error",
                        format!(
                            "the prompt of {} tokens does not fit the context window of {}",
                            prompt.len(),
                            self.model.cfg.max_seq
                        ),
                    ));
                }
                if params.json && (self.cfg.speculative.is_some() || self.cfg.lookahead.is_some()) {
                    return Err(api_err(
                        400,
                        "invalid_request_error",
                        "JSON mode is not available while the server uses speculative or lookahead decoding",
                    ));
                }
                let mut params = params;
                params.max_tokens = params.max_tokens.min(room);
                let permit = match self.slots.clone().try_acquire_owned() {
                    Ok(p) => p,
                    Err(_) => {
                        self.bump(1, 1);
                        return Err(api_err(
                            503,
                            "overloaded",
                            "the server is at capacity; retry shortly",
                        ));
                    }
                };
                let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                let created = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs());
                let streaming = params.stream;
                let t0 = std::time::Instant::now();
                let mut rx = self.spawn_generation(prompt, params, permit);
                let (mut first_text, mut completion_tokens) = (None::<std::time::Instant>, 0usize);
                let model = self.cfg.model_name.clone();
                if streaming {
                    write_head(
                        stream,
                        200,
                        &[
                            ("content-type", "text/event-stream"),
                            ("cache-control", "no-cache"),
                            ("transfer-encoding", "chunked"),
                        ],
                    )
                    .await;
                    let chunk = |delta: Value, finish: Value| {
                        if chat {
                            json!({"id": format!("chatcmpl-{id}"), "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
                        } else {
                            json!({"id": format!("cmpl-{id}"), "object": "text_completion", "created": created, "model": model, "choices": [{"index": 0, "text": delta.get("content").cloned().unwrap_or(json!("")), "finish_reason": finish}]})
                        }
                    };
                    if chat
                        && !send_sse(stream, &chunk(json!({"role": "assistant"}), Value::Null))
                            .await
                    {
                        return Ok(());
                    }
                    while let Some(ev) = rx.recv().await {
                        let ok = match ev {
                            Event::Text(t) => {
                                first_text.get_or_insert_with(std::time::Instant::now);
                                send_sse(stream, &chunk(json!({"content": t}), Value::Null)).await
                            }
                            Event::Done {
                                finish,
                                completion_tokens: n,
                                ..
                            } => {
                                completion_tokens = n;
                                send_sse(stream, &chunk(json!({}), json!(finish))).await
                            }
                            Event::Failed(m) => {
                                send_sse(
                                    stream,
                                    &json!({"error": {"message": m, "type": "server_error"}}),
                                )
                                .await
                            }
                        };
                        if !ok {
                            return Ok(()); // dropping rx cancels generation
                        }
                    }
                    self.record_latency(t0, first_text, completion_tokens);
                    let _ = stream
                        .write_all(b"13\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
                        .await;
                    Ok(())
                } else {
                    let mut text = String::new();
                    let (mut finish, mut pt, mut ct) = ("length", 0, 0);
                    while let Some(ev) = rx.recv().await {
                        match ev {
                            Event::Text(t) => {
                                first_text.get_or_insert_with(std::time::Instant::now);
                                text.push_str(&t)
                            }
                            Event::Done {
                                finish: f,
                                prompt_tokens,
                                completion_tokens,
                            } => (finish, pt, ct) = (f, prompt_tokens, completion_tokens),
                            Event::Failed(m) => return Err(api_err(500, "server_error", m)),
                        }
                    }
                    self.record_latency(t0, first_text, ct);
                    let usage = json!({"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct});
                    let body = if chat {
                        json!({"id": format!("chatcmpl-{id}"), "object": "chat.completion", "created": created, "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}], "usage": usage})
                    } else {
                        json!({"id": format!("cmpl-{id}"), "object": "text_completion", "created": created, "model": model, "choices": [{"index": 0, "text": text, "finish_reason": finish}], "usage": usage})
                    };
                    write_json(stream, 200, &body).await;
                    Ok(())
                }
            }
            (
                _,
                "/health"
                | "/v1/models"
                | "/metrics"
                | "/metrics/prometheus"
                | "/v1/completions"
                | "/v1/chat/completions",
            ) => Err(api_err(405, "invalid_request_error", "method not allowed")),
            _ => Err(api_err(
                404,
                "invalid_request_error",
                format!("no such endpoint: {path}"),
            )),
        }
    }

    async fn connection(self: Arc<Self>, mut stream: TcpStream) {
        let req = match tokio::time::timeout(
            self.cfg.read_timeout,
            read_request(&mut stream, self.cfg.max_body_bytes),
        )
        .await
        {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => return write_error(&mut stream, e).await,
            Err(_) => {
                return write_error(
                    &mut stream,
                    api_err(
                        408,
                        "invalid_request_error",
                        "timed out reading the request",
                    ),
                )
                .await;
            }
        };
        self.bump(0, 1);
        if let Err(e) = self.handle(req, &mut stream).await {
            write_error(&mut stream, e).await;
        }
        let _ = stream.shutdown().await;
    }
}

async fn read_request(s: &mut TcpStream, max_body: usize) -> std::result::Result<Req, ApiError> {
    const MAX_HEAD: usize = 16 * 1024;
    let mut buf = Vec::with_capacity(2048);
    let head_end = loop {
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEAD {
            return Err(api_err(
                413,
                "invalid_request_error",
                "request headers are too large",
            ));
        }
        let mut tmp = [0u8; 2048];
        let n = s
            .read(&mut tmp)
            .await
            .map_err(|e| api_err(400, "invalid_request_error", e.to_string()))?;
        if n == 0 {
            return Err(api_err(
                400,
                "invalid_request_error",
                "connection closed before a full request arrived",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = std::str::from_utf8(&buf[..head_end])
        .map_err(|_| api_err(400, "invalid_request_error", "headers are not valid UTF-8"))?;
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or("").split(' ');
    let (method, path, version) = (
        first.next().unwrap_or(""),
        first.next().unwrap_or(""),
        first.next().unwrap_or(""),
    );
    if method.is_empty() || !path.starts_with('/') || !version.starts_with("HTTP/1.") {
        return Err(api_err(
            400,
            "invalid_request_error",
            "malformed request line",
        ));
    }
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| {
            l.split_once(':')
                .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        })
        .collect();
    if headers.iter().any(|(k, _)| k == "transfer-encoding") {
        return Err(api_err(
            411,
            "invalid_request_error",
            "chunked request bodies are not supported; send Content-Length",
        ));
    }
    let len = match headers.iter().find(|(k, _)| k == "content-length") {
        Some((_, v)) => v
            .parse::<usize>()
            .map_err(|_| api_err(400, "invalid_request_error", "bad Content-Length"))?,
        None => 0,
    };
    if len > max_body {
        return Err(api_err(
            413,
            "invalid_request_error",
            format!("body of {len} bytes exceeds the {max_body} byte limit"),
        ));
    }
    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < len {
        let mut tmp = vec![0u8; (len - body.len()).min(64 * 1024)];
        let n = s
            .read(&mut tmp)
            .await
            .map_err(|e| api_err(400, "invalid_request_error", e.to_string()))?;
        if n == 0 {
            return Err(api_err(
                400,
                "invalid_request_error",
                "connection closed mid-body",
            ));
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(len);
    Ok(Req {
        method: method.to_string(),
        path: path.to_string(),
        headers,
        body,
    })
}

async fn write_head(s: &mut TcpStream, status: u16, headers: &[(&str, &str)]) {
    let mut h = format!(
        "HTTP/1.1 {status} {}\r\nconnection: close\r\n",
        reason(status)
    );
    for (k, v) in headers {
        h.push_str(&format!("{k}: {v}\r\n"));
    }
    h.push_str("\r\n");
    let _ = s.write_all(h.as_bytes()).await;
}

async fn write_json(s: &mut TcpStream, status: u16, v: &Value) {
    let body = v.to_string();
    write_head(
        s,
        status,
        &[
            ("content-type", "application/json"),
            ("content-length", &body.len().to_string()),
        ],
    )
    .await;
    let _ = s.write_all(body.as_bytes()).await;
}

async fn write_error(s: &mut TcpStream, e: ApiError) {
    let body = json!({"error": {"message": e.message, "type": e.kind}}).to_string();
    let mut extra: Vec<(&str, String)> = vec![
        ("content-type", "application/json".into()),
        ("content-length", body.len().to_string()),
    ];
    if e.status == 503 {
        extra.push(("retry-after", "1".into()));
    }
    let refs: Vec<(&str, &str)> = extra.iter().map(|(k, v)| (*k, v.as_str())).collect();
    write_head(s, e.status, &refs).await;
    let _ = s.write_all(body.as_bytes()).await;
    let _ = s.shutdown().await;
}

/// One server-sent event as an HTTP chunk. Returns false when the peer is gone.
async fn send_sse(s: &mut TcpStream, v: &Value) -> bool {
    let payload = format!("data: {v}\n\n");
    let frame = format!("{:x}\r\n{payload}\r\n", payload.len());
    s.write_all(frame.as_bytes()).await.is_ok()
}

/// Accepts connections until `shutdown` resolves, then lets in-flight
/// requests finish (up to 30 s).
pub async fn serve(listener: TcpListener, server: Arc<Server>, shutdown: impl Future<Output = ()>) {
    let mut tasks = tokio::task::JoinSet::new();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            _ = &mut shutdown => break,
            accepted = listener.accept() => {
                if let Ok((mut stream, _)) = accepted {
                    if tasks.len() >= server.cfg.max_connections.max(1) {
                        // shed load instead of exhausting file descriptors and memory
                        tasks.spawn(async move { write_error(&mut stream, api_err(503, "server_busy", "too many open connections")).await });
                    } else {
                        tasks.spawn(server.clone().connection(stream));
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

    fn tok() -> Arc<Tokenizer> {
        Arc::new(
            Tokenizer::train(
                &"the quick brown fox jumps over the lazy dog. ".repeat(20),
                300,
                &[],
            )
            .unwrap(),
        )
    }

    fn run(stops: &[&str], text: &str) -> (String, bool) {
        let t = tok();
        let mut d = Detok::new(t.clone(), stops.iter().map(|s| s.to_string()).collect());
        let mut out = String::new();
        for id in t.encode(text) {
            out.push_str(&d.push(id));
            if d.stopped {
                break;
            }
        }
        out.push_str(&d.finish());
        (out, d.stopped)
    }

    #[test]
    fn text_streams_through_unchanged_without_stops() {
        assert_eq!(
            run(&[], "the quick brown fox"),
            ("the quick brown fox".to_string(), false)
        );
        assert_eq!(
            run(&[], "ünïcödé 日本語 🙂"),
            ("ünïcödé 日本語 🙂".to_string(), false),
            "multi-byte characters split across tokens are held until complete"
        );
    }

    #[test]
    fn stop_strings_cut_the_output_and_never_leak_partially() {
        assert_eq!(
            run(&["fox"], "the quick brown fox jumps"),
            ("the quick brown ".to_string(), true)
        );
        assert_eq!(
            run(&["lazy dog"], "over the lazy dog."),
            ("over the ".to_string(), true),
            "a stop string spanning several tokens"
        );
        // a prefix of a stop string that never completes is released at the end
        assert_eq!(
            run(&["foxes"], "the quick brown fox"),
            ("the quick brown fox".to_string(), false)
        );
        assert_eq!(
            run(&["a", "the"], "the end"),
            (String::new(), true),
            "earliest stop wins; nothing before it to send"
        );
    }

    #[test]
    fn constant_time_comparison() {
        assert!(
            constant_time_eq(b"secret", b"secret")
                && !constant_time_eq(b"secret", b"secreT")
                && !constant_time_eq(b"a", b"ab")
        );
    }
}
