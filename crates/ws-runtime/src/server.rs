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

/// A trained draft head the server uses for every request (exact: output equals plain decoding; only the number of main-model passes
/// changes). EAGLE-1 heads go through the same path as MTP heads.
#[derive(Clone)]
pub enum DraftHead {
    Medusa {
        heads: Arc<crate::medusa::MedusaHeads>,
        gamma: usize,
    },
    Mtp {
        head: Arc<crate::mtp::MtpHead>,
        gamma: usize,
    },
    DFlash(Arc<crate::dflash::DFlashDraft>),
    /// A smaller model, or the served model's own first layers.
    Model(crate::engine::DraftModel),
}

impl std::fmt::Debug for DraftHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DraftHead::Medusa { gamma, .. } => write!(f, "Medusa(gamma {gamma})"),
            DraftHead::Mtp { gamma, .. } => write!(f, "Mtp(gamma {gamma})"),
            DraftHead::DFlash(_) => write!(f, "DFlash"),
            DraftHead::Model(d) => write!(f, "Model(depth {:?}, gamma {})", d.depth, d.gamma),
        }
    }
}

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
    /// Draft with a trained head (Medusa, MTP/EAGLE, DFlash). Takes precedence over `lookahead` and `speculative`.
    pub draft: Option<DraftHead>,
    pub read_timeout: Duration,
    /// Simultaneous open connections (reading, waiting or streaming); beyond it new ones get 503 at once.
    pub max_connections: usize,
    /// Memory for the shared context bridge of the batching engine (0 = off). See [`crate::batch::BatchConfig::kv_cache_bytes`].
    pub kv_cache_bytes: u64,
    /// Where and how much of it may continue on disk.
    pub kv_cache_disk: Option<(std::path::PathBuf, u64)>,
    /// Other machines that share their context with this one (needs `kv_cache_bytes`).
    pub group: Option<Arc<crate::workgroup::Group>>,
    /// Lets chat messages contain pictures.
    pub vision: Option<Arc<crate::vision::VisionModel>>,
    /// Replace the oldest messages of a chat that no longer fits by a summary the model writes ([`crate::compact`]).
    pub compact: bool,
    /// Latency targets for the batching engine's scheduler.
    pub slo: Option<crate::batch::Slo>,
}

impl ServerConfig {
    /// True when requests go through a single-sequence speculative engine instead of the continuous-batching one. N-gram
    /// speculation alone does not need to: the batching engine does it.
    pub fn uses_speculation(&self) -> bool {
        self.lookahead.is_some() || self.draft.is_some()
    }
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
            draft: None,
            read_timeout: Duration::from_secs(10),
            max_connections: 256,
            kv_cache_bytes: 0,
            kv_cache_disk: None,
            group: None,
            vision: None,
            compact: false,
            slo: None,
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
    /// Chats whose beginning was replaced by a summary.
    pub compacted: u64,
}

/// The kinds of model one server can hold.
#[derive(Clone)]
enum Backend {
    Attention(Arc<Model>),
    /// A recurrent model (Mamba): one request at a time per sequence, no KV cache.
    Recurrent(Arc<crate::mamba::MambaModel>),
    /// A text encoder: embeddings only.
    Encoder(
        Arc<crate::encoder::EncoderModel>,
        Arc<crate::wordpiece::TextTokenizer>,
    ),
}

pub struct Server {
    backend: Backend,
    tokenizer: Arc<Tokenizer>,
    pub(crate) cfg: ServerConfig,
    /// Exposed so embedders (and tests) can reserve capacity.
    pub slots: Arc<Semaphore>,
    pool: Mutex<Vec<Engine>>,
    recurrent: Mutex<Vec<crate::mamba::Session>>,
    /// Submission side of the continuous-batching worker (plain decoding only).
    batch_tx: Mutex<Option<std::sync::mpsc::Sender<crate::batch::Request>>>,
    json_texts: std::sync::OnceLock<Arc<Vec<Option<String>>>>,
    counters: [AtomicU64; 6],
    notes: Mutex<crate::compact::Notes>,
    /// Queue, time-to-first-token, time-per-output-token and request latency distributions.
    pub latency: Arc<crate::metrics::Latency>,
    next_id: AtomicU64,
}

pub(crate) struct Req {
    pub(crate) method: String,
    pub(crate) path: String,
    headers: Vec<(String, String)>,
    pub(crate) body: Vec<u8>,
}

impl Req {
    /// A header by its lower-case name, or nothing.
    pub(crate) fn header(&self, name: &str) -> &str {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map_or("", |(_, v)| v.as_str())
    }
}

pub(crate) struct ApiError {
    status: u16,
    kind: &'static str,
    message: String,
    /// The error is a text by itself, as Ollama's clients expect.
    plain: bool,
}

impl ApiError {
    pub(crate) fn plain(mut self) -> ApiError {
        self.plain = true;
        self
    }
}

pub(crate) fn api_err(status: u16, kind: &'static str, message: impl Into<String>) -> ApiError {
    ApiError {
        status,
        kind,
        message: message.into(),
        plain: false,
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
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

/// A page in the user's browser can have its own name point at this machine and then ask as if it were a program here. Its requests
/// carry that name, so a name of the public kind is not answered when nothing but being on this machine protects the server.
pub fn is_public_name(host: &str) -> bool {
    let name = if host.starts_with('[') {
        return false; // an IPv6 address
    } else {
        host.split(':')
            .next()
            .unwrap_or(host)
            .trim_end_matches('.')
            .to_ascii_lowercase()
    };
    name.contains('.')
        && name.parse::<std::net::Ipv4Addr>().is_err()
        && ![".localhost", ".local", ".internal", ".lan", ".home.arpa"]
            .iter()
            .any(|s| name.ends_with(s))
}

/// Checks the bearer key, when one is configured, and without one that the asker means this machine.
pub(crate) fn authorize(
    req: &Req,
    key: Option<&str>,
    stream: &TcpStream,
) -> std::result::Result<(), ApiError> {
    let Some(key) = key else {
        let host = req.header("host");
        let here = stream.local_addr().is_ok_and(|a| a.ip().is_loopback());
        // and a page on another site can send a form to this address; no answer reaches it, but the work would be done
        let origin = req.header("origin");
        let page = origin == "null" || is_public_name(origin.split("://").nth(1).unwrap_or(""));
        if here && page {
            return Err(api_err(
                403,
                "authentication_error",
                format!(
                    "this server has no API key and does not answer web pages from elsewhere ({origin}); start it with --api-key"
                ),
            ));
        }
        if here && is_public_name(host) {
            return Err(api_err(
                403,
                "authentication_error",
                format!(
                    "this server has no API key and answers only to this machine's own names, not to {host}; start it with --api-key"
                ),
            ));
        }
        return Ok(());
    };
    let given = req
        .headers
        .iter()
        .find(|(k, _)| k == "authorization")
        .map_or("", |(_, v)| v.as_str());
    if constant_time_eq(
        given.strip_prefix("Bearer ").unwrap_or("").as_bytes(),
        key.as_bytes(),
    ) {
        return Ok(());
    }
    Err(api_err(
        401,
        "authentication_error",
        "missing or invalid API key",
    ))
}

/// A finished, unstreamed answer.
pub(crate) struct Answer {
    pub body: Value,
    pub text: String,
    pub confidence: Option<f32>,
}

/// A request that passed validation and is generating.
pub(crate) struct Started {
    pub(crate) rx: mpsc::Receiver<Event>,
    id: u64,
    created: u64,
    streaming: bool,
    include_usage: bool,
    pub(crate) t0: std::time::Instant,
    /// What [`Server::compacted`] did, for the answer to say.
    compacted: Option<Value>,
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
    meta: crate::batch::Meta,
    /// The pictures of the prompt: they stay known to the model as long as this lives.
    images: Vec<Arc<crate::vision::ImageRows>>,
}

/// Stands for a picture in the text of a chat message. Users cannot write it: it is taken out of their text.
const PICTURE: &str = "\u{f8ff}\u{fff9}picture\u{fffb}";

/// The picture inside a `data:` URL. Other addresses are refused: a server that fetches what a client names can be used to
/// reach places the client cannot.
fn picture_bytes(part: &Value) -> std::result::Result<Vec<u8>, ApiError> {
    use base64::Engine as _;
    let bad = |m: &str| api_err(400, "invalid_request_error", m);
    let url = part.get("image_url");
    let url = url
        .and_then(|u| u.get("url").or(Some(u)))
        .and_then(|u| u.as_str())
        .ok_or_else(|| bad("an 'image_url' part needs a url"))?;
    let data = url
        .strip_prefix("data:")
        .and_then(|r| r.split_once(";base64,"))
        .ok_or_else(|| {
            bad("pictures must be sent inside the request, as data:image/...;base64,... URLs")
        })?;
    base64::engine::general_purpose::STANDARD
        .decode(data.1.trim())
        .map_err(|_| bad("the picture is not valid base64"))
}

fn parse_params(
    v: &Value,
    cap: usize,
    default_max: usize,
) -> std::result::Result<Params, ApiError> {
    let bad = |m: &str| Err(api_err(400, "invalid_request_error", m));
    let num = |k: &str| v.get(k).filter(|x| !x.is_null());
    // better said than left out: the program would wait for a call that never comes
    if v.get("tools")
        .and_then(|t| t.as_array())
        .is_some_and(|t| !t.is_empty())
        && v.get("tool_choice").and_then(|c| c.as_str()) != Some("none")
    {
        return Err(api_err(
            400,
            "invalid_request_error",
            "this server does not support tools",
        ));
    }
    let max_tokens = match num("max_tokens").or(num("max_completion_tokens")) {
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
    // `service_tier: "batch"` marks throughput work; `cache_salt` (else `user`) separates cached context between users
    let class = match num("service_tier").map(|x| x.as_str()) {
        None | Some(Some("auto" | "default" | "priority")) => crate::batch::Class::Interactive,
        Some(Some("batch" | "flex")) => crate::batch::Class::Batch,
        _ => return bad("service_tier must be auto, default, priority, flex or batch"),
    };
    let salt = match num("cache_salt")
        .or_else(|| num("user"))
        .map(|x| x.as_str())
    {
        None => [0; 16],
        Some(Some(s)) => {
            let mut salt = [0; 16];
            salt.copy_from_slice(&ws_core::ObjectId::of(s.as_bytes()).as_bytes()[..16]);
            salt
        }
        _ => return bad("cache_salt and user must be strings"),
    };
    Ok(Params {
        images: Vec::new(),
        meta: crate::batch::Meta {
            salt,
            class,
            confidence: false,
        },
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

pub(crate) enum Event {
    Text(String),
    Done {
        finish: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        /// Geometric mean token probability, when it was asked for.
        confidence: Option<f32>,
    },
    Failed(String),
}

impl Server {
    pub fn new(model: Arc<Model>, tokenizer: Arc<Tokenizer>, cfg: ServerConfig) -> Arc<Server> {
        Server::with_backend(Backend::Attention(model), tokenizer, cfg)
    }

    /// Serves a recurrent model.
    pub fn recurrent(
        model: Arc<crate::mamba::MambaModel>,
        tokenizer: Arc<Tokenizer>,
        cfg: ServerConfig,
    ) -> Arc<Server> {
        Server::with_backend(Backend::Recurrent(model), tokenizer, cfg)
    }

    /// Serves embeddings from a text encoder.
    pub fn encoder(
        model: Arc<crate::encoder::EncoderModel>,
        tokenizer: Arc<crate::wordpiece::TextTokenizer>,
        cfg: ServerConfig,
    ) -> Arc<Server> {
        // the generation tokenizer is never reached: such a server answers embedding requests only
        let none = Arc::new(Tokenizer::train("a", 256, &[]).expect("the byte vocabulary"));
        Server::with_backend(Backend::Encoder(model, tokenizer), none, cfg)
    }

    fn with_backend(backend: Backend, tokenizer: Arc<Tokenizer>, cfg: ServerConfig) -> Arc<Server> {
        let slots = Arc::new(Semaphore::new(cfg.max_concurrent.max(1)));
        Arc::new(Server {
            backend,
            recurrent: Mutex::new(Vec::new()),
            tokenizer,
            cfg,
            slots,
            pool: Mutex::new(Vec::new()),
            batch_tx: Mutex::new(None),
            json_texts: std::sync::OnceLock::new(),
            counters: Default::default(),
            notes: Mutex::default(),
            latency: Arc::default(),
            next_id: AtomicU64::new(1),
        })
    }

    /// A server for a variant of this one's model (an adapter), with the same settings and tokenizer.
    pub fn variant(
        &self,
        name: &str,
        make: impl FnOnce(&Model) -> crate::Result<Model>,
    ) -> crate::Result<Arc<Server>> {
        let model = Arc::new(make(self.model())?);
        let cfg = ServerConfig {
            model_name: name.to_string(),
            ..self.cfg.clone()
        };
        Ok(Server::new(model, self.tokenizer.clone(), cfg))
    }

    pub fn metrics(&self) -> Metrics {
        let c = |i: usize| self.counters[i].load(Ordering::Relaxed);
        Metrics {
            requests: c(0),
            rejected_busy: c(1),
            prompt_tokens: c(2),
            reused_prefix_tokens: c(3),
            generated_tokens: c(4),
            compacted: c(5),
        }
    }

    /// Records the latency of one finished request: time to first text, mean time per later token, and the whole request.
    pub(crate) fn record_latency(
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
                None => Engine::new(self.model().clone(), self.cfg.kv),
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
        let model = self.model().clone();
        let latency = self.latency.clone();
        let cfg = crate::batch::BatchConfig {
            max_seqs: self.cfg.max_concurrent.max(1),
            kv: self.cfg.kv,
            kv_cache_bytes: self.cfg.kv_cache_bytes,
            kv_cache_disk: self.cfg.kv_cache_disk.clone(),
            group: self.cfg.group.clone(),
            slo: self.cfg.slo,
            speculate: self.cfg.speculative.unwrap_or(0),
            ..Default::default()
        };
        std::thread::spawn(move || {
            let mut engine = crate::batch::BatchEngine::new(model, cfg);
            engine.queue_times = latency.queue.clone();
            let (mut seen, to) = (crate::batch::BatchStats::default(), weak.clone());
            engine.report = Some(Box::new(move |st| {
                let Some(server) = to.upgrade() else { return };
                server.bump(2, st.prompt_tokens - seen.prompt_tokens);
                server.bump(3, st.reused_prefix_tokens - seen.reused_prefix_tokens);
                server.bump(4, st.generated_tokens - seen.generated_tokens);
                seen = st.clone();
            }));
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
                if weak.strong_count() == 0 {
                    return;
                }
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
                // a step may send a token, a confidence and the end
                self.0.capacity() >= 3
            }
            fn room(&self) -> usize {
                self.0.capacity()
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
            meta: p.meta,
        };
        let sender = self.batch_sender();
        let group = self.cfg.group.clone().map(|g| {
            let scope = ws_kv::CacheScope {
                security_salt: request.meta.salt,
                ..g.scope(format!("{:?}", self.cfg.kv))
            };
            let bytes = crate::KvCache::new(&self.model().cfg, self.cfg.kv).block_bytes();
            (g, scope, request.prompt.clone(), bytes)
        });
        let tokenizer = self.tokenizer.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let _images = p.images;
            if let Some((g, scope, prompt, bytes)) = group {
                // while this waits for the network, the engine goes on with the others
                let _ =
                    tokio::task::spawn_blocking(move || g.prefetch(&scope, &prompt, bytes)).await;
            }
            if sender.send(request).is_err() {
                let m = "the batch worker is not running".to_string();
                let _ = out_tx.send(Event::Failed(m)).await;
                return;
            }
            let mut detok = Detok::new(tokenizer, p.stop.clone());
            let mut completion = 0usize;
            let mut confidence = None;
            let mut stopped_early = false;
            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    crate::batch::Ev::Token(t) => {
                        if stop_ids.contains(&t) {
                            continue; // the Done event that follows carries the reason; the stop token is not a completion token
                        }
                        completion += 1;
                        let piece = detok.push(t);
                        if !piece.is_empty() && out_tx.send(Event::Text(piece)).await.is_err() {
                            return; // client gone: dropping ev_rx cancels the sequence
                        }
                        if detok.stopped {
                            stopped_early = true;
                            break; // dropping ev_rx tells the engine to stop
                        }
                    }
                    crate::batch::Ev::Confidence(c) => confidence = Some(c),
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
                                confidence,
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
                        confidence,
                    })
                    .await;
            }
        });
        out_rx
    }

    /// Generation with a recurrent model on a blocking thread. A conversation that continues an earlier one picks up its
    /// state.
    fn spawn_recurrent(
        self: &Arc<Self>,
        model: Arc<crate::mamba::MambaModel>,
        prompt: Vec<u32>,
        p: Params,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) -> mpsc::Receiver<Event> {
        let (tx, rx) = mpsc::channel::<Event>(64);
        let me = self.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let mut session = {
                let mut pool = me.recurrent.lock().unwrap_or_else(|p| p.into_inner());
                let best = (0..pool.len()).max_by_key(|i| pool[*i].reusable(&prompt));
                match best {
                    Some(i) if pool[i].reusable(&prompt) > 0 => pool.swap_remove(i),
                    _ => crate::mamba::Session::new(&model),
                }
            };
            let stop_ids = me.stop_ids();
            let mut sampler = Sampler::new(p.sampler.clone());
            let mut detok = Detok::new(me.tokenizer.clone(), p.stop.clone());
            let (mut ended, mut completion) = (false, 0usize);
            let result = session.generate(
                &model,
                &prompt,
                p.max_tokens,
                &stop_ids,
                &mut sampler,
                &mut |t| {
                    completion += 1;
                    let piece = detok.push(t);
                    (piece.is_empty() || tx.blocking_send(Event::Text(piece)).is_ok())
                        && !detok.stopped
                },
            );
            let event = match result {
                Ok((out, reused)) => {
                    if let Some(t) = out.last()
                        && stop_ids.contains(t)
                    {
                        ended = true;
                    }
                    me.bump(2, prompt.len() as u64);
                    me.bump(3, reused as u64);
                    me.bump(4, completion as u64);
                    ended |= detok.stopped;
                    let tail = detok.finish();
                    if !tail.is_empty() {
                        let _ = tx.blocking_send(Event::Text(tail));
                    }
                    let mut pool = me.recurrent.lock().unwrap_or_else(|p| p.into_inner());
                    pool.push(session);
                    if pool.len() > me.cfg.max_concurrent.max(1) {
                        pool.remove(0);
                    }
                    Event::Done {
                        finish: if ended { "stop" } else { "length" },
                        prompt_tokens: prompt.len(),
                        completion_tokens: completion,
                        confidence: None,
                    }
                }
                Err(e) => Event::Failed(e.to_string()),
            };
            let _ = tx.blocking_send(event);
        });
        rx
    }

    /// `POST /v1/embeddings`.
    pub(crate) async fn embed(self: &Arc<Self>, v: &Value) -> std::result::Result<Value, ApiError> {
        use crate::encoder::{Pooling, finish};
        let bad = |m: String| api_err(400, "invalid_request_error", m);
        enum Item {
            Text(String),
            Tokens(Vec<u32>),
        }
        let ids = |a: &[Value]| -> Option<Vec<u32>> {
            a.iter()
                .map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()))
                .collect()
        };
        let one = |x: &Value| match x {
            Value::String(s) => Some(Item::Text(s.clone())),
            Value::Array(a) if !a.is_empty() => ids(a).map(Item::Tokens),
            _ => None,
        };
        let input = v.get("input").unwrap_or(&Value::Null);
        let items: Vec<Item> = match input {
            Value::Array(a) if a.first().is_some_and(Value::is_u64) => {
                one(input).into_iter().collect()
            }
            Value::Array(a) => a.iter().map(one).collect::<Option<_>>().unwrap_or_default(),
            x => one(x).into_iter().collect(),
        };
        if items.is_empty() || items.len() > 2048 {
            return Err(bad(
                "'input' must be a text, a list of token ids, or a list of up to 2048 of either"
                    .into(),
            ));
        }
        let width = match &self.backend {
            Backend::Attention(m) => m.cfg.dim,
            Backend::Encoder(m, _) => m.cfg.dim,
            Backend::Recurrent(_) => {
                return Err(bad("this model does not produce embeddings".into()));
            }
        };
        let dimensions = match v.get("dimensions") {
            None | Some(Value::Null) => None,
            Some(d) => Some(
                d.as_u64()
                    .map(|d| d as usize)
                    .filter(|d| (1..=width).contains(d))
                    .ok_or_else(|| bad(format!("'dimensions' must be 1 to {width}")))?,
            ),
        };
        let base64 = match v.get("encoding_format").and_then(|e| e.as_str()) {
            None | Some("float") => false,
            Some("base64") => true,
            Some(f) => return Err(bad(format!("unknown encoding_format '{f}'"))),
        };
        // not part of the OpenAI interface: which token vectors make the text's, and whether to scale it to length one
        let pooling =
            match v.get("pooling").and_then(|p| p.as_str()) {
                Some(p) => Some(Pooling::parse(p).ok_or_else(|| {
                    bad(format!("'pooling' must be mean, cls or last, not '{p}'"))
                })?),
                None => None,
            };
        let normalise = v.get("normalize").and_then(|n| n.as_bool()).unwrap_or(true);
        let max = self.max_seq();
        let mut texts = Vec::with_capacity(items.len());
        for (i, it) in items.into_iter().enumerate() {
            let t = match (it, &self.backend) {
                (Item::Tokens(t), _) => t,
                (Item::Text(s), Backend::Encoder(_, tok)) => tok.encode(&s, max),
                (Item::Text(s), _) => self.tokenizer.encode_prompt(&s),
            };
            if t.is_empty() || t.len() > max {
                return Err(bad(format!(
                    "input {i} has {} tokens; it must have 1 to {max}",
                    t.len()
                )));
            }
            if let Some(x) = t.iter().find(|x| **x as usize >= self.vocab()) {
                return Err(bad(format!(
                    "input {i}: token {x} is outside the vocabulary"
                )));
            }
            texts.push(t);
        }
        let Ok(permit) = self.slots.clone().try_acquire_owned() else {
            self.bump(1, 1);
            return Err(api_err(
                503,
                "overloaded",
                "the server is at capacity; retry shortly",
            ));
        };
        let total: usize = texts.iter().map(Vec::len).sum();
        self.bump(2, total as u64);
        let backend = self.backend.clone();
        let vectors = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            texts
                .iter()
                .map(|t| {
                    let (rows, own) = match &backend {
                        Backend::Encoder(m, _) => (m.forward(t)?, m.pooling),
                        Backend::Attention(m) => {
                            let mut cache = crate::KvCache::new(&m.cfg, KvFormat::F32);
                            let mut rows = Vec::with_capacity(t.len());
                            for chunk in t.chunks(64) {
                                rows.extend(m.forward_hidden(chunk, &mut cache)?);
                            }
                            (rows, Pooling::Mean)
                        }
                        Backend::Recurrent(_) => unreachable!("refused above"),
                    };
                    Ok(finish(
                        pooling.unwrap_or(own).apply(&rows),
                        dimensions,
                        normalise,
                    ))
                })
                .collect::<crate::Result<Vec<Vec<f32>>>>()
        })
        .await
        .map_err(|e| api_err(500, "server_error", e.to_string()))?
        .map_err(|e| api_err(500, "server_error", e.to_string()))?;
        let data: Vec<Value> = vectors
            .into_iter()
            .enumerate()
            .map(|(i, e)| {
                let e = if base64 {
                    use base64::Engine as _;
                    let raw: Vec<u8> = e.iter().flat_map(|x| x.to_le_bytes()).collect();
                    json!(base64::engine::general_purpose::STANDARD.encode(raw))
                } else {
                    json!(e)
                };
                json!({"object": "embedding", "index": i, "embedding": e})
            })
            .collect();
        Ok(
            json!({"object": "list", "data": data, "model": self.cfg.model_name,
            "usage": {"prompt_tokens": total, "total_tokens": total}}),
        )
    }

    /// Runs generation on a blocking thread, sending text events as they become safe to release.
    fn spawn_generation(
        self: &Arc<Self>,
        prompt: Vec<u32>,
        p: Params,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) -> mpsc::Receiver<Event> {
        if let Backend::Recurrent(m) = &self.backend {
            return self.spawn_recurrent(m.clone(), prompt, p, permit);
        }
        if !self.cfg.uses_speculation() {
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
                if stop_ids.contains(&t) {
                    hit_stop_token = true;
                    return false;
                }
                completion += 1;
                let piece = detok.push(t);
                if !piece.is_empty() && tx.blocking_send(Event::Text(piece)).is_err() {
                    return false; // the client went away
                }
                !detok.stopped
            };
            let result = match (&me.cfg.draft, &me.cfg.lookahead, me.cfg.speculative) {
                (Some(DraftHead::Medusa { heads, gamma }), _, _) => engine
                    .generate_medusa_streaming(
                        &prompt,
                        &params,
                        &mut sampler,
                        heads,
                        (*gamma).max(1),
                        &mut on_token,
                    ),
                (Some(DraftHead::Mtp { head, gamma }), _, _) => engine.generate_mtp_streaming(
                    &prompt,
                    &params,
                    &mut sampler,
                    head,
                    (*gamma).max(1),
                    &mut on_token,
                ),
                (Some(DraftHead::DFlash(d)), _, _) => engine.generate_dflash_streaming(
                    &prompt,
                    &params,
                    &mut sampler,
                    d,
                    &mut on_token,
                ),
                (Some(DraftHead::Model(d)), _, _) => {
                    engine.draft_cost = d.cost(me.model());
                    engine.generate_speculative_streaming(
                        &prompt,
                        &params,
                        &mut sampler,
                        &mut d.drafter(&p.sampler),
                        d.gamma.max(1),
                        &mut on_token,
                    )
                }
                (None, Some(cfg), _) => engine.generate_lookahead_streaming(
                    &prompt,
                    &params,
                    &mut sampler,
                    &mut ws_spec::lookahead::Lookahead::new(cfg.clone()),
                    &mut on_token,
                ),
                (None, None, Some(g)) => engine.generate_speculative_streaming(
                    &prompt,
                    &params,
                    &mut sampler,
                    &mut NgramDrafter::default(),
                    g.max(1),
                    &mut on_token,
                ),
                (None, None, None) => {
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
                    let finish =
                        if ended_on_stop || generated < p.max_tokens && generated < me.max_seq() {
                            "stop"
                        } else {
                            "length"
                        };
                    tx.blocking_send(Event::Done {
                        finish,
                        prompt_tokens: prompt.len(),
                        completion_tokens: completion,
                        confidence: None,
                    })
                }
                Err(e) => tx.blocking_send(Event::Failed(e.to_string())),
            };
            me.checkin(engine);
        });
        rx
    }

    /// The text of a message: a string, or a list of parts whose pictures are added to `pictures`.
    fn content(
        &self,
        c: Option<&Value>,
        pictures: &mut Vec<Vec<u8>>,
    ) -> std::result::Result<Option<String>, ApiError> {
        let clean = |t: &str| t.replace(PICTURE, "");
        let parts = match c {
            Some(Value::String(t)) => return Ok(Some(clean(t))),
            Some(Value::Array(p)) => p,
            _ => return Ok(None),
        };
        let mut out = String::new();
        for p in parts {
            match p.get("type").and_then(|t| t.as_str()) {
                Some("text") => {
                    let Some(t) = p.get("text").and_then(|t| t.as_str()) else {
                        return Ok(None);
                    };
                    out.push_str(&clean(t));
                }
                Some("image_url") if self.cfg.vision.is_some() => {
                    pictures.push(picture_bytes(p)?);
                    out.push_str(PICTURE);
                    out.push('\n');
                }
                Some("image_url") => {
                    return Err(api_err(
                        400,
                        "invalid_request_error",
                        "this model does not take pictures",
                    ));
                }
                _ => {
                    return Err(api_err(
                        400,
                        "invalid_request_error",
                        "message parts must be of type 'text' or 'image_url'",
                    ));
                }
            }
        }
        Ok(Some(out))
    }

    fn chat_prompt(
        &self,
        messages: &[Value],
    ) -> std::result::Result<(String, Vec<Vec<u8>>), ApiError> {
        let mut texts = Vec::with_capacity(messages.len());
        let mut pictures = Vec::new();
        for m in messages {
            let content = self.content(m.get("content"), &mut pictures)?;
            let (Some(role), Some(content)) = (m.get("role").and_then(|r| r.as_str()), content)
            else {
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
            texts.push((role, content));
        }
        let parsed: Vec<_> = texts
            .iter()
            .map(|(role, content)| crate::chat::Message { role, content })
            .collect();
        let text = crate::chat::ChatTemplate::detect(&self.tokenizer).render(&parsed);
        Ok((text, pictures))
    }

    /// Pictures need more room than text.
    fn body_limit(&self) -> usize {
        match &self.cfg.vision {
            Some(_) => self.cfg.max_body_bytes.max(32 << 20),
            None => self.cfg.max_body_bytes,
        }
    }

    /// The tokens of a prompt with pictures.
    fn look(
        &self,
        text: &str,
        pictures: Vec<Vec<u8>>,
    ) -> std::result::Result<(Vec<u32>, Vec<Arc<crate::vision::ImageRows>>), ApiError> {
        let (Some(vision), Backend::Attention(model)) = (&self.cfg.vision, &self.backend) else {
            return Ok((self.tokenizer.encode_prompt(text), Vec::new()));
        };
        if pictures.is_empty() {
            return Ok((self.tokenizer.encode_prompt(text), Vec::new()));
        }
        let bad = |e: crate::Error| api_err(400, "invalid_request_error", e.to_string());
        if pictures.len() * vision.cfg.rows() >= self.max_seq() {
            return Err(api_err(
                400,
                "invalid_request_error",
                "the pictures do not fit the context window",
            ));
        }
        // looking takes a while: not for requests that will be turned away
        if self.slots.available_permits() == 0 {
            self.bump(1, 1);
            return Err(api_err(
                503,
                "overloaded",
                "the server is at capacity; retry shortly",
            ));
        }
        let work = || -> crate::Result<_> {
            let rows = pictures
                .iter()
                .map(|b| vision.image(model, b))
                .collect::<crate::Result<Vec<_>>>()?;
            Ok((vision.prompt(&self.tokenizer, text, PICTURE, &rows)?, rows))
        };
        let many = tokio::runtime::Handle::try_current()
            .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
        if many {
            tokio::task::block_in_place(work)
        } else {
            work()
        }
        .map_err(bad)
    }

    fn begin(
        self: &Arc<Self>,
        chat: bool,
        v: &Value,
        confidence: bool,
    ) -> std::result::Result<Started, ApiError> {
        if matches!(self.backend, Backend::Encoder(..)) {
            return Err(api_err(
                400,
                "invalid_request_error",
                "this is an embedding model: it answers POST /v1/embeddings",
            ));
        }
        let params = parse_params(v, self.cfg.max_tokens_cap, 256)?;
        let (prompt_text, pictures) = if chat {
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
                .ok_or_else(|| api_err(400, "invalid_request_error", "'prompt' must be a string"))
                .map(|p| (p.to_string(), Vec::new()))?
        };
        let (prompt, images) = self.look(&prompt_text, pictures)?;
        if prompt.is_empty() {
            return Err(api_err(400, "invalid_request_error", "the prompt is empty"));
        }
        let outside =
            |t: &&u32| (self.vocab()..crate::vision::IMAGE_BASE as usize).contains(&(**t as usize));
        if let Some(t) = prompt.iter().find(outside) {
            return Err(api_err(
                400,
                "invalid_request_error",
                format!(
                    "tokenizer id {t} is outside the model vocabulary (tokenizer and model do not match)"
                ),
            ));
        }
        let room = self.max_seq().saturating_sub(prompt.len() + 1);
        if room == 0 {
            return Err(api_err(
                400,
                "invalid_request_error",
                format!(
                    "the prompt of {} tokens does not fit the context window of {}",
                    prompt.len(),
                    self.max_seq()
                ),
            ));
        }
        if params.json && matches!(self.backend, Backend::Recurrent(_)) {
            return Err(api_err(
                400,
                "invalid_request_error",
                "JSON mode is not available for recurrent models",
            ));
        }
        if params.json && self.cfg.uses_speculation() {
            return Err(api_err(
                400,
                "invalid_request_error",
                "JSON mode is not available while the server uses speculative or lookahead decoding",
            ));
        }
        let mut params = params;
        params.meta.confidence = confidence;
        params.images = images;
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
        let include_usage = v
            .pointer("/stream_options/include_usage")
            .and_then(|b| b.as_bool())
            .unwrap_or(false);
        let t0 = std::time::Instant::now();
        let rx = self.spawn_generation(prompt, params, permit);
        Ok(Started {
            rx,
            id,
            created,
            streaming,
            include_usage,
            t0,
            compacted: None,
        })
    }

    /// [`begin`](Self::begin), after making room in a chat that is too long.
    pub(crate) async fn begin_fitting(
        self: &Arc<Self>,
        chat: bool,
        v: &Value,
        confidence: bool,
    ) -> std::result::Result<Started, ApiError> {
        if chat
            && self.cfg.compact
            && let Some((messages, done)) = self.compacted(v).await?
        {
            let mut v = v.clone();
            v["messages"] = Value::Array(messages);
            let mut s = self.begin(chat, &v, confidence)?;
            s.compacted = Some(done);
            self.bump(5, 1);
            return Ok(s);
        }
        self.begin(chat, v, confidence)
    }

    /// The chat with its oldest messages summarised, when it leaves too little room for the answer it asks for.
    async fn compacted(
        self: &Arc<Self>,
        v: &Value,
    ) -> std::result::Result<Option<(Vec<Value>, Value)>, ApiError> {
        use crate::compact::{INSTRUCTION, cut, passages, rebuilt, said};
        let Some(messages) = v.get("messages").and_then(|m| m.as_array()) else {
            return Ok(None);
        };
        if messages.is_empty() || matches!(self.backend, Backend::Encoder(..)) {
            return Ok(None);
        }
        let tokens = |s: &str| self.tokenizer.encode(s).len();
        let whole = tokens(&self.chat_prompt(messages)?.0);
        let limit = self.max_seq();
        let answer = parse_params(v, self.cfg.max_tokens_cap, 256)?
            .max_tokens
            .min(limit / 4);
        if whole + answer < limit {
            return Ok(None);
        }
        let Some(c) = cut(messages, (limit - answer) / 2, tokens) else {
            return Ok(None);
        };
        let old = &messages[c.system..c.keep];
        if old.is_empty() {
            return Ok(None);
        }
        // at most a sixth of the window for the user's words and as much for the summary
        let share = (limit / 6).clamp(16, 1024);
        let room = limit.saturating_sub(tokens(INSTRUCTION) + 2 * share + 48);
        if room < 32 {
            return Ok(None);
        }
        let ask = async |part: &str| -> std::result::Result<String, ApiError> {
            let v = json!({
                "messages": [
                    {"role": "system", "content": INSTRUCTION},
                    {"role": "user", "content": part}
                ],
                "max_tokens": share.min(160),
                "temperature": 0
            });
            let started = self.begin(true, &v, false)?;
            Ok(self.finish(true, started).await?.text.trim().to_string())
        };
        let lock = || self.notes.lock().unwrap_or_else(|p| p.into_inner());
        let (known, mut notes) = lock().longest(old);
        for part in passages(&old[known..], room, tokens) {
            let new = ask(&part).await?;
            if !notes.is_empty() {
                notes.push('\n');
            }
            notes.push_str(&new);
            if tokens(&notes) > share {
                notes = ask(&notes).await?;
            }
        }
        lock().put(old, notes.clone());
        let user = said(old, share, tokens);
        let notes = format!("The user said:\n{user}Summary:\n{notes}");
        let done = json!({"messages": old.len(), "prompt_tokens_before": whole, "notes": &notes});
        Ok(Some((rebuilt(messages, c, &notes), done)))
    }

    /// Collects a whole answer.
    async fn finish(&self, chat: bool, started: Started) -> std::result::Result<Answer, ApiError> {
        let Started {
            mut rx,
            id,
            created,
            t0,
            compacted,
            ..
        } = started;
        let model = &self.cfg.model_name;
        let mut first_text = None;
        let mut text = String::new();
        let (mut finish, mut pt, mut ct, mut sure) = ("length", 0, 0, None);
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
                    confidence,
                } => (finish, pt, ct, sure) = (f, prompt_tokens, completion_tokens, confidence),
                Event::Failed(m) => return Err(api_err(500, "server_error", m)),
            }
        }
        self.record_latency(t0, first_text, ct);
        let usage = json!({"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct});
        let mut body = if chat {
            json!({"id": format!("chatcmpl-{id}"), "object": "chat.completion", "created": created, "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}], "usage": usage})
        } else {
            json!({"id": format!("cmpl-{id}"), "object": "text_completion", "created": created, "model": model, "choices": [{"index": 0, "text": text, "finish_reason": finish}], "usage": usage})
        };
        if let Some(c) = compacted {
            body["compacted"] = c;
        }
        Ok(Answer {
            body,
            text,
            confidence: sure,
        })
    }

    /// Answers a completion request without streaming, with the model's confidence in it.
    pub(crate) async fn answer(
        self: &Arc<Self>,
        chat: bool,
        v: &Value,
    ) -> std::result::Result<Answer, ApiError> {
        let started = self.begin_fitting(chat, v, true).await?;
        self.finish(chat, started).await
    }

    pub(crate) fn count_request(&self) {
        self.bump(0, 1);
    }

    /// The attention model. Only code that serves one gets here: `begin` sends the other kinds elsewhere.
    pub(crate) fn model(&self) -> &Arc<Model> {
        match &self.backend {
            Backend::Attention(m) => m,
            _ => unreachable!("not an attention model"),
        }
    }

    fn vocab(&self) -> usize {
        match &self.backend {
            Backend::Attention(m) => m.cfg.vocab,
            Backend::Recurrent(m) => m.cfg.vocab,
            Backend::Encoder(m, _) => m.cfg.vocab,
        }
    }

    /// The longest context; a recurrent model has no limit of its own.
    pub(crate) fn max_seq(&self) -> usize {
        match &self.backend {
            Backend::Attention(m) => m.cfg.max_seq,
            Backend::Recurrent(_) => 1 << 20,
            Backend::Encoder(m, _) => m.cfg.max_tokens(),
        }
    }

    pub(crate) async fn handle(
        self: &Arc<Self>,
        req: Req,
        stream: &mut TcpStream,
    ) -> std::result::Result<(), ApiError> {
        let path = req.path.split('?').next().unwrap_or("");
        if path != "/health" {
            authorize(&req, self.cfg.api_key.as_deref(), stream)?;
        }
        if crate::ollama::is_path(path) {
            let r = self.ollama(&req.method, path, &req.body, stream).await;
            return r.map_err(ApiError::plain);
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
                let mut v = json!({"requests": m.requests, "rejected_busy": m.rejected_busy, "prompt_tokens": m.prompt_tokens, "reused_prefix_tokens": m.reused_prefix_tokens, "generated_tokens": m.generated_tokens, "compacted_chats": m.compacted, "in_flight": self.in_flight(), "latency": self.latency.summary()});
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
                    (
                        "weightswarm_compacted_chats_total",
                        "Chats whose beginning was replaced by a summary.",
                        m.compacted,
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
            ("POST", "/v1/embeddings") => {
                let v: Value = serde_json::from_slice(&req.body).map_err(|e| {
                    api_err(400, "invalid_request_error", format!("invalid JSON: {e}"))
                })?;
                let t0 = std::time::Instant::now();
                let body = self.embed(&v).await?;
                self.record_latency(t0, None, 0);
                write_json(stream, 200, &body).await;
                Ok(())
            }
            ("POST", "/v1/completions") | ("POST", "/v1/chat/completions") => {
                let chat = path.ends_with("chat/completions");
                let v: Value = serde_json::from_slice(&req.body).map_err(|e| {
                    api_err(400, "invalid_request_error", format!("invalid JSON: {e}"))
                })?;
                let Started {
                    mut rx,
                    id,
                    created,
                    streaming,
                    include_usage,
                    t0,
                    compacted,
                } = self.begin_fitting(chat, &v, false).await?;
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
                                prompt_tokens,
                                completion_tokens: n,
                                ..
                            } => {
                                completion_tokens = n;
                                let mut last = chunk(json!({}), json!(finish));
                                if let Some(c) = &compacted {
                                    last["compacted"] = c.clone();
                                }
                                let ok = send_sse(stream, &last).await;
                                // OpenAI `stream_options.include_usage`: a last chunk with no choices carries the exact counts,
                                // which benchmark clients need (text chunks are not one token each)
                                if ok && include_usage {
                                    let mut u = chunk(json!({}), Value::Null);
                                    u["choices"] = json!([]);
                                    u["usage"] = json!({"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n});
                                    send_sse(stream, &u).await
                                } else {
                                    ok
                                }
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
                        .write_all(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
                        .await;
                    Ok(())
                } else {
                    let started = Started {
                        rx,
                        id,
                        created,
                        streaming,
                        include_usage,
                        t0,
                        compacted,
                    };
                    let body = self.finish(chat, started).await?.body;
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
                | "/v1/chat/completions"
                | "/v1/embeddings",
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
            read_request(&mut stream, self.body_limit()),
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

pub(crate) async fn read_request(
    s: &mut TcpStream,
    max_body: usize,
) -> std::result::Result<Req, ApiError> {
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

pub(crate) async fn write_head(s: &mut TcpStream, status: u16, headers: &[(&str, &str)]) {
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

pub(crate) async fn write_json(s: &mut TcpStream, status: u16, v: &Value) {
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

pub(crate) async fn write_error(s: &mut TcpStream, e: ApiError) {
    let body = if e.plain {
        json!({ "error": e.message })
    } else {
        json!({"error": {"message": e.message, "type": e.kind}})
    }
    .to_string();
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
pub(crate) async fn send_sse(s: &mut TcpStream, v: &Value) -> bool {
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
