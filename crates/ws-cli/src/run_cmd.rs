//! `weightswarm run`: generate text from a stored model on the CPU.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use ws_core::{Error, Result};
use ws_provider::{ReadOptions, WeightProvider};
use ws_quant::formats::Format;
use ws_runtime::loader::{LoadOptions, Scheme, detect_scheme, load_model};
use ws_runtime::{Config, Engine, GenParams, KvFormat, Sampler, SamplerConfig, Tokenizer};
use ws_spec::draft::NgramDrafter;

pub struct RunArgs {
    pub prompt: String,
    pub max_new: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub heads: Option<usize>,
    pub quantize: Option<String>,
    pub kv: String,
    pub tokenizer: Option<PathBuf>,
    pub config: Option<PathBuf>,
    pub speculative: Option<usize>,
    pub threads: Option<usize>,
    pub stream_budget: Option<u64>,
    pub prefetch: usize,
}

fn err(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

async fn manifest_file(p: &WeightProvider, name: &str) -> Option<Vec<u8>> {
    let size = p.manifest().files.iter().find(|f| f.path == name)?.size;
    Some(p.read_range(name, 0, size, ReadOptions::default()).await.ok()?.to_bytes().to_vec())
}

pub struct LoadArgs {
    pub heads: Option<usize>,
    pub quantize: Option<String>,
    pub tokenizer: Option<PathBuf>,
    pub config: Option<PathBuf>,
    pub threads: Option<usize>,
    /// Stream layers on demand within this many bytes instead of loading them all.
    pub stream_budget: Option<u64>,
    /// Layers to fetch ahead while streaming.
    pub prefetch: usize,
}

pub struct Loaded {
    pub model: Arc<ws_runtime::Model>,
    pub tokenizer: Arc<Tokenizer>,
    pub cfg: Config,
}

pub fn parse_kv(s: &str) -> Result<KvFormat> {
    match s {
        "f32" => Ok(KvFormat::F32),
        "q8_0" | "q8" => Ok(KvFormat::Q8_0),
        other => Err(err(format!("--kv must be f32 or q8_0, not '{other}'"))),
    }
}

/// Reads configuration and tokenizer, then streams the weights into memory.
pub async fn load(provider: &WeightProvider, a: &LoadArgs) -> Result<Loaded> {
    let started = Instant::now();
    // configuration: an explicit file wins; otherwise the model describes itself (GGUF
    // metadata, a stored config.json) and only then is it inferred from tensor shapes
    let (discovered, embedded_tok) = if a.config.is_some() && a.tokenizer.is_some() { (None, None) } else { ws_runtime::loader::discover(provider, a.heads).await.map(|(c, t)| (Some(c), t)).map_err(err)? };
    let scheme = detect_scheme(provider.manifest()).ok_or_else(|| err("this model has no Llama-style tensor names; only Llama-family decoders can run"))?;
    let mut cfg = match (&a.config, discovered) {
        (Some(p), _) => {
            let mut c = Config::from_hf_json(&std::fs::read_to_string(p)?).map_err(err)?;
            c.rope_interleaved = scheme == Scheme::Gguf;
            c.tie_embeddings = provider.manifest().tensor(scheme.names().output).is_none();
            c
        }
        (None, Some(c)) => c,
        (None, None) => return Err(err("no configuration available")),
    };
    cfg.max_seq = cfg.max_seq.min(8192); // the KV cache grows with use; cap what is reserved up front
    let tok = match (&a.tokenizer, embedded_tok) {
        (Some(p), _) => Tokenizer::from_hf_json(&std::fs::read_to_string(p)?).map_err(err)?,
        (None, Some(t)) => t,
        (None, None) => match manifest_file(provider, "tokenizer.json").await.and_then(|b| String::from_utf8(b).ok()) {
            Some(t) => Tokenizer::from_hf_json(&t).map_err(err)?,
            None => return Err(err("no tokenizer: pass --tokenizer, or import a model directory containing tokenizer.json, or use a GGUF file that embeds one")),
        },
    };
    let quantize = match a.quantize.as_deref() {
        None | Some("none") => None,
        Some(s) => Some(Format::parse(s).ok_or_else(|| err(format!("unknown quantization format '{s}'")))?),
    };
    let opts = LoadOptions { quantize, threads: a.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())) };
    println!("model       {} layers, dim {}, {} heads ({} kv), vocab {}", cfg.layers, cfg.dim, cfg.heads, cfg.kv_heads, cfg.vocab);
    let model = match a.stream_budget {
        Some(budget) => {
            let (m, _) = ws_runtime::loader::load_streamed(provider, &cfg, &opts, budget as usize, a.prefetch).await.map_err(err)?;
            println!("streaming   layers on demand within {:.0} MiB, {} ahead", budget as f64 / 1048576.0, a.prefetch);
            Arc::new(m)
        }
        None => Arc::new(load_model(provider, &cfg, &opts).await.map_err(err)?),
    };
    println!("loaded      {:.1} MiB resident in {:.2}s", model.bytes() as f64 / 1048576.0, started.elapsed().as_secs_f64());
    Ok(Loaded { model, tokenizer: Arc::new(tok), cfg })
}

pub async fn run(provider: &WeightProvider, a: RunArgs) -> Result<()> {
    let kv = parse_kv(&a.kv)?;
    let Loaded { model, tokenizer: tok, cfg } = load(provider, &LoadArgs { heads: a.heads, quantize: a.quantize.clone(), tokenizer: a.tokenizer.clone(), config: a.config.clone(), threads: a.threads, stream_budget: a.stream_budget, prefetch: a.prefetch }).await?;
    let prompt = tok.encode_prompt(&a.prompt);
    if prompt.is_empty() {
        return Err(err("the prompt is empty"));
    }
    if let Some(bad) = prompt.iter().find(|t| **t as usize >= cfg.vocab) {
        return Err(err(format!("the tokenizer produced id {bad}, outside the model's vocabulary of {}", cfg.vocab)));
    }
    let mut sampler = Sampler::new(SamplerConfig { temperature: a.temperature, top_k: a.top_k, top_p: a.top_p, repetition_penalty: 1.0, seed: a.seed });
    let params = GenParams { max_new: a.max_new, stop: tok.token_id("<|endoftext|>").into_iter().chain(tok.token_id("</s>")).chain(tok.eos.iter().copied()).collect() };
    let t0 = Instant::now();
    // generation blocks on layer fetches when streaming, so it runs off the async threads
    let speculative = a.speculative;
    let (out, engine) = tokio::task::spawn_blocking(move || {
        let mut engine = Engine::new(model, kv);
        let out = match speculative {
            Some(gamma) => engine.generate_speculative(&prompt, &params, &mut sampler, &mut NgramDrafter::default(), gamma.max(1)),
            None => engine.generate(&prompt, &params, &mut sampler),
        };
        out.map(|o| (o, engine))
    })
    .await
    .map_err(err)?
    .map_err(err)?;
    let secs = t0.elapsed().as_secs_f64();
    println!("{}{}", a.prompt, tok.decode(&out));
    let s = &engine.stats;
    eprintln!("---\n{} prompt tokens, {} generated in {:.2}s ({:.1} tok/s), {} model passes, KV {:.1} KiB", s.prompt_tokens, s.generated, secs, s.generated as f64 / secs.max(1e-9), s.forwards, engine.cache().bytes() as f64 / 1024.0);
    if s.drafted > 0 {
        eprintln!("speculation: {}/{} drafted tokens accepted", s.accepted, s.drafted);
    }
    Ok(())
}

pub struct ServeArgs {
    pub addr: String,
    pub api_key: Option<String>,
    pub name: Option<String>,
    pub max_concurrent: usize,
    pub kv: String,
    pub speculative: Option<usize>,
    pub load: LoadArgs,
}

pub async fn serve(provider: &WeightProvider, reference: &str, a: ServeArgs) -> Result<()> {
    let kv = parse_kv(&a.kv)?;
    let Loaded { model, tokenizer, .. } = load(provider, &a.load).await?;
    let listener = tokio::net::TcpListener::bind(&a.addr).await?;
    let addr = listener.local_addr()?;
    let cfg = ws_runtime::server::ServerConfig { model_name: a.name.unwrap_or_else(|| reference.to_string()), max_concurrent: a.max_concurrent, kv, api_key: a.api_key, speculative: a.speculative, ..Default::default() };
    println!("listening   http://{addr}  (POST /v1/chat/completions, /v1/completions; GET /v1/models, /health, /metrics)");
    if cfg.api_key.is_none() && !addr.ip().is_loopback() {
        eprintln!("warning: listening on a non-loopback address without --api-key; anyone who can reach it can use the model");
    }
    let server = ws_runtime::server::Server::new(model, tokenizer, cfg);
    ws_runtime::server::serve(listener, server, async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await;
    println!("stopped");
    Ok(())
}

pub struct ChatArgs {
    pub system: Option<String>,
    pub max_new: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub kv: String,
    pub load: LoadArgs,
}

/// An interactive conversation on stdin/stdout. The engine keeps its cache
/// between turns, so each reply only has to process the new user message.
pub async fn chat(provider: &WeightProvider, a: ChatArgs) -> Result<()> {
    use ws_runtime::chat::{ChatTemplate, Message};
    let kv = parse_kv(&a.kv)?;
    let Loaded { model, tokenizer: tok, .. } = load(provider, &a.load).await?;
    let template = ChatTemplate::detect(&tok);
    eprintln!("chat        {template:?} format; /reset starts over, /exit (or end of input) quits");
    tokio::task::spawn_blocking(move || -> Result<()> {
        use std::io::{BufRead, Write};
        let mut engine = Engine::new(model, kv);
        let mut sampler = Sampler::new(SamplerConfig { temperature: a.temperature, top_k: a.top_k, top_p: a.top_p, repetition_penalty: 1.0, seed: a.seed });
        let params = GenParams { max_new: a.max_new, stop: template.end_tokens(&tok) };
        let mut history: Vec<(String, String)> = a.system.iter().map(|s| ("system".to_string(), s.clone())).collect();
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = line?;
            let line = line.trim();
            match line {
                "" => continue,
                "/exit" | "/quit" => break,
                "/reset" => {
                    history.retain(|(r, _)| r == "system");
                    eprintln!("(conversation cleared)");
                    continue;
                }
                _ => {}
            }
            history.push(("user".into(), line.to_string()));
            let msgs: Vec<Message<'_>> = history.iter().map(|(r, c)| Message { role: r, content: c }).collect();
            let prompt = tok.encode_prompt(&template.render(&msgs));
            let (mut shown, mut produced) = (String::new(), Vec::new());
            let out = std::io::stdout();
            let reply = engine
                .generate_streaming(&prompt, &params, &mut sampler, &mut |t| {
                    produced.push(t);
                    let text = tok.decode(&produced);
                    // hold back an incomplete character until it is whole
                    if !text.ends_with('\u{FFFD}') && text.len() > shown.len() && text.is_char_boundary(shown.len()) {
                        let mut o = out.lock();
                        let _ = write!(o, "{}", &text[shown.len()..]);
                        let _ = o.flush();
                        shown = text;
                    }
                    true
                })
                .map_err(err)?;
            println!();
            let text: Vec<u32> = reply.into_iter().filter(|t| !params.stop.contains(t)).collect();
            history.push(("assistant".into(), tok.decode(&text)));
        }
        let s = &engine.stats;
        eprintln!("---\n{} prompt tokens ({} reused from the cache), {} generated", s.prompt_tokens, s.reused_prefix, s.generated);
        Ok(())
    })
    .await
    .map_err(err)?
}
