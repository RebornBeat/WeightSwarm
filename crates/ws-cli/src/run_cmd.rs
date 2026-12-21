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
}

fn err(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

async fn manifest_file(p: &WeightProvider, name: &str) -> Option<Vec<u8>> {
    let size = p.manifest().files.iter().find(|f| f.path == name)?.size;
    Some(p.read_range(name, 0, size, ReadOptions::default()).await.ok()?.to_bytes().to_vec())
}

pub async fn run(provider: &WeightProvider, a: RunArgs) -> Result<()> {
    let started = Instant::now();
    // configuration: explicit file, the model's own config.json, or inference from weights
    let cfg_text = match &a.config {
        Some(p) => Some(std::fs::read_to_string(p)?),
        None => manifest_file(provider, "config.json").await.and_then(|b| String::from_utf8(b).ok()),
    };
    let scheme = detect_scheme(provider.manifest()).ok_or_else(|| err("this model has no Llama-style tensor names; only Llama-family decoders can run"))?;
    let mut cfg = match cfg_text {
        Some(t) => Config::from_hf_json(&t).map_err(err)?,
        None => Config::infer(provider.manifest(), a.heads).map_err(err)?,
    };
    cfg.rope_interleaved = scheme == Scheme::Gguf;
    cfg.max_seq = cfg.max_seq.min(8192); // the KV cache grows with use; cap what is reserved up front
    let tok_text = match &a.tokenizer {
        Some(p) => Some(std::fs::read_to_string(p)?),
        None => manifest_file(provider, "tokenizer.json").await.and_then(|b| String::from_utf8(b).ok()),
    };
    let tok = Tokenizer::from_hf_json(&tok_text.ok_or_else(|| err("no tokenizer: pass --tokenizer or import a model directory containing tokenizer.json"))?).map_err(err)?;
    let quantize = match a.quantize.as_deref() {
        None | Some("none") => None,
        Some(s) => Some(Format::parse(s).ok_or_else(|| err(format!("unknown quantization format '{s}'")))?),
    };
    let kv = match a.kv.as_str() {
        "f32" => KvFormat::F32,
        "q8_0" | "q8" => KvFormat::Q8_0,
        other => return Err(err(format!("--kv must be f32 or q8_0, not '{other}'"))),
    };
    let opts = LoadOptions { quantize, threads: a.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())) };
    println!("model       {} layers, dim {}, {} heads ({} kv), vocab {}", cfg.layers, cfg.dim, cfg.heads, cfg.kv_heads, cfg.vocab);
    let model = Arc::new(load_model(provider, &cfg, &opts).await.map_err(err)?);
    println!("loaded      {:.1} MiB resident in {:.2}s", model.bytes() as f64 / 1048576.0, started.elapsed().as_secs_f64());

    let prompt = tok.encode(&a.prompt);
    if prompt.is_empty() {
        return Err(err("the prompt is empty"));
    }
    if let Some(bad) = prompt.iter().find(|t| **t as usize >= cfg.vocab) {
        return Err(err(format!("the tokenizer produced id {bad}, outside the model's vocabulary of {}", cfg.vocab)));
    }
    let mut sampler = Sampler::new(SamplerConfig { temperature: a.temperature, top_k: a.top_k, top_p: a.top_p, repetition_penalty: 1.0, seed: a.seed });
    let params = GenParams { max_new: a.max_new, stop: tok.token_id("<|endoftext|>").into_iter().chain(tok.token_id("</s>")).collect() };
    let mut engine = Engine::new(model, kv);
    let t0 = Instant::now();
    let out = match a.speculative {
        Some(gamma) => engine.generate_speculative(&prompt, &params, &mut sampler, &mut NgramDrafter::default(), gamma.max(1)),
        None => engine.generate(&prompt, &params, &mut sampler),
    }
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
