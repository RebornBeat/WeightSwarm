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
    pub dflash: Option<WeightProvider>,
    pub eagle: Option<WeightProvider>,
    pub ctx: Option<usize>,
    pub expert_budget: Option<u64>,
    pub adapter: Option<Arc<ws_runtime::lora::Adapter>>,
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
    pub lookahead: Option<ws_spec::lookahead::LookaheadConfig>,
    pub threads: Option<usize>,
    pub stream_budget: Option<u64>,
    pub prefetch: usize,
}

fn err(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

async fn manifest_file(p: &WeightProvider, name: &str) -> Option<Vec<u8>> {
    let size = p.manifest().files.iter().find(|f| f.path == name)?.size;
    Some(
        p.read_range(name, 0, size, ReadOptions::default())
            .await
            .ok()?
            .to_bytes()
            .to_vec(),
    )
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
    /// A LoRA adapter applied alongside the base weights.
    pub adapter: Option<Arc<ws_runtime::lora::Adapter>>,
    /// Context window to allocate (default: the model's, capped at 8192).
    pub ctx: Option<usize>,
    pub expert_budget: Option<u64>,
}

pub struct Loaded {
    pub model: Arc<ws_runtime::Model>,
    pub tokenizer: Option<Arc<Tokenizer>>,
    pub tokenizer_problem: Option<String>,
    pub cfg: Config,
    /// Present when layers stream from the provider; carries the load/compute timeline.
    pub streamer: Option<Arc<ws_runtime::loader::StreamedLayers>>,
}

static STREAM_TRACE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// Where `run` writes the layer-streaming timeline (JSON) when it streams.
pub fn set_stream_trace(path: std::path::PathBuf) {
    let _ = STREAM_TRACE.set(path);
}

impl Loaded {
    pub fn tokenizer(&self) -> Result<Arc<Tokenizer>> {
        self.tokenizer.clone().ok_or_else(|| match &self.tokenizer_problem {
            Some(p) => err(format!("this model's tokenizer.json cannot be used: {p}")),
            None => err("no tokenizer: pass --tokenizer, or import a model directory containing tokenizer.json, or use a GGUF file that embeds one"),
        })
    }
}

static UPGRADE_TO: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

/// Records the global `--upgrade-precision` choice.
pub fn set_upgrade_precision(f: Option<String>) {
    let _ = UPGRADE_TO.set(f);
}

fn upgrade_format() -> Result<Option<Format>> {
    match UPGRADE_TO.get().and_then(|f| f.as_deref()) {
        None | Some("none") => Ok(None),
        Some(s) => Format::parse(s)
            .map(Some)
            .ok_or_else(|| err(format!("unknown --upgrade-precision format '{s}'"))),
    }
}

static MEDUSA: std::sync::OnceLock<(Option<PathBuf>, usize)> = std::sync::OnceLock::new();

/// Records the global `--medusa` / `--medusa-gamma` choice.
pub fn set_medusa(path: Option<PathBuf>, gamma: usize) {
    let _ = MEDUSA.set((path, gamma));
}

static MTP: std::sync::OnceLock<(bool, usize)> = std::sync::OnceLock::new();

/// Records the global `--mtp` / `--mtp-gamma` choice.
pub fn set_mtp(on: bool, gamma: usize) {
    let _ = MTP.set((on, gamma));
}

fn medusa_heads(dim: usize) -> Result<Option<(ws_runtime::medusa::MedusaHeads, usize)>> {
    let Some((Some(path), gamma)) = MEDUSA.get() else {
        return Ok(None);
    };
    let heads = ws_runtime::medusa::MedusaHeads::from_bytes(&std::fs::read(path)?).map_err(err)?;
    if heads.dim != dim {
        return Err(err(format!(
            "{} holds heads for a model of width {}, this one is {dim}",
            path.display(),
            heads.dim
        )));
    }
    Ok(Some((heads, (*gamma).max(1))))
}

pub struct TrainHeadsArgs {
    pub out: PathBuf,
    pub num_heads: usize,
    pub samples: usize,
    pub length: usize,
    pub epochs: usize,
    pub lr: f32,
    pub seed: u64,
    pub corpus: Option<PathBuf>,
    pub load: LoadArgs,
}

/// Trains Medusa heads on the model's own greedy text and writes them to `a.out`.
pub async fn train_heads(provider: &WeightProvider, a: TrainHeadsArgs) -> Result<()> {
    use ws_runtime::medusa::{MedusaHeads, TrainConfig, self_generate};
    if a.num_heads == 0 || a.samples < 5 || a.length < a.num_heads + 4 {
        return Err(err(
            "need at least 1 head, 5 samples, and sequences longer than the heads reach",
        ));
    }
    let loaded = load(provider, &a.load).await?;
    let (model, cfg) = (loaded.model.clone(), loaded.cfg.clone());
    // prompts: windows of a corpus when given, otherwise pseudo-random token ids
    let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(a.samples);
    if let Some(path) = &a.corpus {
        let tok = loaded.tokenizer()?;
        let ids = tok.encode_prompt(&std::fs::read_to_string(path)?);
        let w = 8usize.min(ids.len());
        if ids.len() < w || w == 0 {
            return Err(err("the corpus is too short to cut prompts from"));
        }
        let span = ids.len() - w + 1;
        prompts.extend((0..a.samples).map(|i| ids[(i * span / a.samples)..][..w].to_vec()));
    } else {
        let mut s = a.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for _ in 0..a.samples {
            prompts.push(
                (0..4)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        (s % cfg.vocab as u64) as u32
                    })
                    .collect(),
            );
        }
    }
    let (length, epochs, lr, seed, n) = (a.length, a.epochs, a.lr, a.seed, a.num_heads);
    let t0 = Instant::now();
    let (heads, report) = tokio::task::spawn_blocking(move || -> ws_runtime::Result<_> {
        let seqs = self_generate(&model, &prompts, length)?;
        let mut heads = MedusaHeads::zeros(model.cfg.dim, n);
        let report = heads.train(
            &model,
            &seqs,
            &TrainConfig {
                lr,
                epochs,
                seed,
                ..Default::default()
            },
        )?;
        Ok((heads, report))
    })
    .await
    .map_err(err)?
    .map_err(err)?;
    std::fs::write(&a.out, heads.to_bytes())?;
    println!(
        "trained {} heads on {} positions in {:.1}s -> {}",
        heads.len(),
        report.samples,
        t0.elapsed().as_secs_f64(),
        a.out.display()
    );
    for j in 0..heads.len() {
        match report.val_loss_before.get(j) {
            Some(vb) => println!(
                "head {}  held-out loss {:.3} -> {:.3}  top-1 {:.1}% -> {:.1}%  (epoch {})",
                j + 1,
                vb,
                report.val_loss_after[j],
                report.val_top1_before[j] * 100.0,
                report.val_top1_after[j] * 100.0,
                report.best_epoch[j]
            ),
            None => println!(
                "head {}  loss {:.3} -> {:.3}  top-1 {:.1}% -> {:.1}%",
                j + 1,
                report.loss_before[j],
                report.loss_after[j],
                report.top1_before[j] * 100.0,
                report.top1_after[j] * 100.0
            ),
        }
    }
    Ok(())
}

pub fn parse_kv(s: &str) -> Result<KvFormat> {
    match s {
        "f32" => Ok(KvFormat::F32),
        "q8_0" | "q8" => Ok(KvFormat::Q8_0),
        "q4_0" | "q4" => Ok(KvFormat::Q4_0),
        "fp8" | "fp8_e4m3" | "e4m3" => Ok(KvFormat::Fp8E4M3),
        "fp8_e5m2" | "e5m2" => Ok(KvFormat::Fp8E5M2),
        "tiled" | "f32_tiled" => Ok(KvFormat::Tiled),
        other => Err(err(format!(
            "--kv must be f32, tiled, q8_0, q4_0, fp8 (e4m3) or fp8_e5m2, not '{other}'"
        ))),
    }
}

/// Reads and parses a Mamba model's config.json.
async fn mamba_load(
    provider: &WeightProvider,
    a: &LoadArgs,
) -> Result<ws_runtime::mamba::MambaModel> {
    let text = match &a.config {
        Some(p) => std::fs::read_to_string(p)?,
        None => String::from_utf8(
            manifest_file(provider, "config.json")
                .await
                .ok_or_else(|| err("a Mamba model needs a config.json (or --config)"))?,
        )
        .map_err(err)?,
    };
    let cfg = ws_runtime::mamba::MambaConfig::from_hf_json(&text).map_err(err)?;
    let quantize = match a.quantize.as_deref() {
        None | Some("none") => None,
        Some(s) => Some(
            Format::parse(s).ok_or_else(|| err(format!("unknown quantization format '{s}'")))?,
        ),
    };
    let opts = LoadOptions {
        quantize,
        threads: a
            .threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        adapter: None,
    };
    let m = ws_runtime::loader::load_mamba(provider, &cfg, &opts)
        .await
        .map_err(err)?;
    println!(
        "model       mamba, {} layers, dim {}, inner {}, state {}, vocab {} ({:.1} MiB resident)",
        cfg.layers,
        cfg.dim,
        cfg.inner,
        cfg.state,
        cfg.vocab,
        m.bytes() as f64 / 1048576.0
    );
    Ok(m)
}

async fn run_mamba(provider: &WeightProvider, a: RunArgs) -> Result<()> {
    let load_args = LoadArgs {
        heads: a.heads,
        quantize: a.quantize.clone(),
        tokenizer: a.tokenizer.clone(),
        config: a.config.clone(),
        threads: a.threads,
        stream_budget: None,
        prefetch: 0,
        ctx: a.ctx,
        expert_budget: None,
        adapter: None,
    };
    let model = Arc::new(mamba_load(provider, &load_args).await?);
    let tok = match (
        &a.tokenizer,
        manifest_file(provider, "tokenizer.json")
            .await
            .and_then(|b| String::from_utf8(b).ok()),
    ) {
        (Some(p), _) => Tokenizer::from_hf_json(&std::fs::read_to_string(p)?).map_err(err)?,
        (None, Some(t)) => Tokenizer::from_hf_json(&t).map_err(err)?,
        (None, None) => return Err(err("no tokenizer found; pass --tokenizer")),
    };
    let prompt = tok.encode_prompt(&a.prompt);
    if prompt.is_empty() {
        return Err(err("the prompt is empty"));
    }
    let mut sampler = Sampler::new(SamplerConfig {
        temperature: a.temperature,
        top_k: a.top_k,
        top_p: a.top_p,
        repetition_penalty: 1.0,
        seed: a.seed,
    });
    let stop: Vec<u32> = tok
        .token_id("<|endoftext|>")
        .into_iter()
        .chain(tok.token_id("</s>"))
        .chain(tok.eos.iter().copied())
        .collect();
    let (max_new, t0) = (a.max_new, Instant::now());
    let m = model.clone();
    let p2 = prompt.clone();
    let (out, st) = tokio::task::spawn_blocking(move || {
        ws_runtime::mamba::generate(&m, &p2, max_new, &stop, &mut sampler, &mut |_| true)
    })
    .await
    .map_err(err)?
    .map_err(err)?;
    let secs = t0.elapsed().as_secs_f64();
    println!("{}{}", a.prompt, tok.decode(&out));
    eprintln!(
        "---\n{} prompt tokens, {} generated in {:.2}s ({:.1} tok/s), recurrent state {:.1} KiB (constant in the context length)",
        prompt.len(),
        out.len(),
        secs,
        out.len() as f64 / secs.max(1e-9),
        st.bytes() as f64 / 1024.0
    );
    Ok(())
}

/// Reads configuration and tokenizer, then streams the weights into memory.
pub async fn load(provider: &WeightProvider, a: &LoadArgs) -> Result<Loaded> {
    let started = Instant::now();
    // configuration: an explicit file wins; otherwise the model describes itself (GGUF
    // metadata, a stored config.json) and only then is it inferred from tensor shapes
    let (discovered, embedded_tok) = if a.config.is_some() && a.tokenizer.is_some() {
        (None, None)
    } else {
        ws_runtime::loader::discover(provider, a.heads)
            .await
            .map(|(c, t)| (Some(c), t))
            .map_err(err)?
    };
    let scheme = detect_scheme(provider.manifest()).ok_or_else(|| err("this model has no Llama-style tensor names; only Llama-family decoders can run here (Mamba models run through `run` and `check`)"))?;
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
    cfg.max_seq = a.ctx.unwrap_or(cfg.max_seq.min(8192)); // the KV cache grows with use; cap what is reserved up front
    // a big tokenizer.json (hundreds of thousands of merges) parses on another thread while the weights stream in
    enum TokJob {
        Ready(Box<Option<Tokenizer>>),
        Parsing(tokio::task::JoinHandle<std::result::Result<Tokenizer, String>>),
    }
    let job = match (&a.tokenizer, embedded_tok) {
        (Some(p), _) => TokJob::Ready(Box::new(Some(
            Tokenizer::from_hf_json(&std::fs::read_to_string(p)?).map_err(err)?,
        ))),
        (None, Some(t)) => TokJob::Ready(Box::new(Some(t))),
        (None, None) => match manifest_file(provider, "tokenizer.json")
            .await
            .and_then(|b| String::from_utf8(b).ok())
        {
            Some(t) => TokJob::Parsing(tokio::task::spawn_blocking(move || {
                Tokenizer::from_hf_json(&t).map_err(|e| e.to_string())
            })),
            None => TokJob::Ready(Box::new(None)),
        },
    };
    let quantize = match a.quantize.as_deref() {
        None | Some("none") => None,
        Some(s) => Some(
            Format::parse(s).ok_or_else(|| err(format!("unknown quantization format '{s}'")))?,
        ),
    };
    let opts = LoadOptions {
        quantize,
        threads: a
            .threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        adapter: a.adapter.clone(),
    };
    if let Some(ad) = &a.adapter {
        println!(
            "adapter     rank {} (scale {}), {} matrices, {:.1} MiB",
            ad.rank,
            ad.scale,
            ad.updates.len(),
            ad.bytes() as f64 / 1048576.0
        );
    }
    println!(
        "model       {} layers, dim {}, {} heads ({} kv), vocab {}",
        cfg.layers, cfg.dim, cfg.heads, cfg.kv_heads, cfg.vocab
    );
    let mut streamer = None;
    let model = match a.stream_budget {
        Some(budget) => {
            let (m, layers) = ws_runtime::loader::load_streamed_with(
                provider,
                &cfg,
                &opts,
                budget as usize,
                a.prefetch,
                a.expert_budget.unwrap_or(budget) as usize,
            )
            .await
            .map_err(err)?;
            println!(
                "streaming   layers on demand within {:.0} MiB, {} ahead",
                budget as f64 / 1048576.0,
                a.prefetch
            );
            if layers.all_layers_fit() {
                let n = layers.complete_in_background();
                println!(
                    "policy      the whole model fits the budget: {n} layers load in the background while inference starts"
                );
            }
            streamer = Some(layers);
            Arc::new(m)
        }
        None => match upgrade_format()? {
            Some(to) => {
                // serve at the load precision now; replace the layers with `to` copies in the background
                let (m, swap) = ws_runtime::precision::load_model_swappable(provider, &cfg, &opts)
                    .await
                    .map_err(err)?;
                println!(
                    "precision   serving {} now; layers upgrade to {} in the background",
                    opts.quantize
                        .map_or("as stored".to_string(), |q| format!("{q:?}")),
                    format_args!("{to:?}")
                );
                let began = Instant::now();
                tokio::spawn(async move {
                    match swap.upgrade_all(Some(to), |_| {}).await {
                        Ok(n) => eprintln!(
                            "precision   {n} layers upgraded to {to:?} in {:.1}s",
                            began.elapsed().as_secs_f64()
                        ),
                        Err(e) => eprintln!(
                            "precision   upgrade stopped, the model keeps serving what it has: {e}"
                        ),
                    }
                });
                Arc::new(m)
            }
            None => Arc::new(load_model(provider, &cfg, &opts).await.map_err(err)?),
        },
    };
    println!(
        "loaded      {:.1} MiB resident in {:.2}s",
        model.bytes() as f64 / 1048576.0,
        started.elapsed().as_secs_f64()
    );
    let mut tokenizer_problem: Option<String> = None;
    // a tokenizer this reader cannot handle only matters to commands that tokenize text
    let tok = match job {
        TokJob::Ready(t) => *t,
        TokJob::Parsing(h) => match h.await.map_err(err)? {
            Ok(t) => Some(t),
            Err(e) => {
                tokenizer_problem = Some(e);
                None
            }
        },
    };
    Ok(Loaded {
        model,
        tokenizer: tok.map(Arc::new),
        tokenizer_problem,
        cfg,
        streamer,
    })
}

pub async fn run(provider: &WeightProvider, a: RunArgs) -> Result<()> {
    if ws_runtime::loader::is_mamba(provider) {
        return run_mamba(provider, a).await;
    }
    let kv = parse_kv(&a.kv)?;
    let loaded = load(
        provider,
        &LoadArgs {
            heads: a.heads,
            quantize: a.quantize.clone(),
            tokenizer: a.tokenizer.clone(),
            config: a.config.clone(),
            threads: a.threads,
            stream_budget: a.stream_budget,
            prefetch: a.prefetch,
            ctx: a.ctx,
            expert_budget: a.expert_budget,
            adapter: a.adapter.clone(),
        },
    )
    .await?;
    let tok = loaded.tokenizer()?;
    let (model, cfg, streamer) = (loaded.model, loaded.cfg, loaded.streamer);
    let prompt = tok.encode_prompt(&a.prompt);
    if prompt.is_empty() {
        return Err(err("the prompt is empty"));
    }
    if let Some(bad) = prompt.iter().find(|t| **t as usize >= cfg.vocab) {
        return Err(err(format!(
            "the tokenizer produced id {bad}, outside the model's vocabulary of {}",
            cfg.vocab
        )));
    }
    let mut sampler = Sampler::new(SamplerConfig {
        temperature: a.temperature,
        top_k: a.top_k,
        top_p: a.top_p,
        repetition_penalty: 1.0,
        seed: a.seed,
    });
    let params = GenParams {
        max_new: a.max_new,
        stop: tok
            .token_id("<|endoftext|>")
            .into_iter()
            .chain(tok.token_id("</s>"))
            .chain(tok.eos.iter().copied())
            .collect(),
    };
    let t0 = Instant::now();
    // generation blocks on layer fetches when streaming, so it runs off the async threads
    let (speculative, lookahead) = (a.speculative, a.lookahead.clone());
    let medusa = medusa_heads(cfg.dim)?;
    let mtp = match MTP.get() {
        _ if a.eagle.is_some() => {
            let g = MTP.get().map_or(3, |(_, g)| *g).max(1);
            let quantize = match a.quantize.as_deref() {
                None | Some("none") => None,
                Some(s) => Some(
                    Format::parse(s)
                        .ok_or_else(|| err(format!("unknown quantization format '{s}'")))?,
                ),
            };
            let opts = LoadOptions {
                quantize,
                threads: a
                    .threads
                    .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
                adapter: None,
            };
            let head =
                ws_runtime::loader::load_eagle(a.eagle.as_ref().expect("checked"), &cfg, &opts)
                    .await
                    .map_err(err)?;
            println!(
                "eagle head  {:.1} MiB, drafting {g} tokens per pass",
                head.bytes() as f64 / 1048576.0
            );
            Some((head, g))
        }
        Some((true, g)) => {
            let quantize = match a.quantize.as_deref() {
                None | Some("none") => None,
                Some(s) => Some(
                    Format::parse(s)
                        .ok_or_else(|| err(format!("unknown quantization format '{s}'")))?,
                ),
            };
            let opts = LoadOptions {
                quantize,
                threads: a
                    .threads
                    .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
                adapter: None,
            };
            let head = ws_runtime::loader::load_mtp(provider, &cfg, &opts).await.map_err(err)?.ok_or_else(|| err("--mtp: this checkpoint has no multi-token-prediction head (model.mtp_layers.0.*)"))?;
            println!(
                "mtp head    {:.1} MiB, drafting {} tokens per pass",
                head.bytes() as f64 / 1048576.0,
                (*g).max(1)
            );
            Some((head, (*g).max(1)))
        }
        _ => None,
    };
    let dflash = match &a.dflash {
        Some(dp) => {
            let quantize = match a.quantize.as_deref() {
                None | Some("none") => None,
                Some(s) => Some(
                    Format::parse(s)
                        .ok_or_else(|| err(format!("unknown quantization format '{s}'")))?,
                ),
            };
            let opts = LoadOptions {
                quantize,
                threads: a
                    .threads
                    .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
                adapter: None,
            };
            let d = ws_runtime::loader::load_dflash(dp, &cfg, &opts)
                .await
                .map_err(err)?;
            println!(
                "dflash      {:.1} MiB, blocks of {} tokens, reading target layers {:?}",
                d.bytes() as f64 / 1048576.0,
                d.block_size,
                d.target_layer_ids
            );
            Some(d)
        }
        None => None,
    };
    let (out, engine) = tokio::task::spawn_blocking(move || {
        let mut engine = Engine::new(model, kv);
        let out = match (lookahead, medusa, speculative) {
            _ if dflash.is_some() => engine.generate_dflash(
                &prompt,
                &params,
                &mut sampler,
                dflash.as_ref().expect("checked"),
            ),
            _ if mtp.is_some() => {
                let (h, g) = mtp.as_ref().expect("checked");
                engine.generate_mtp(&prompt, &params, &mut sampler, h, *g)
            }
            (Some(cfg), _, _) => engine.generate_lookahead(
                &prompt,
                &params,
                &mut sampler,
                &mut ws_spec::lookahead::Lookahead::new(cfg),
            ),
            (None, Some((h, g)), _) => {
                engine.generate_medusa(&prompt, &params, &mut sampler, &h, g)
            }
            (None, None, Some(gamma)) => engine.generate_speculative(
                &prompt,
                &params,
                &mut sampler,
                &mut NgramDrafter::default(),
                gamma.max(1),
            ),
            (None, None, None) => engine.generate(&prompt, &params, &mut sampler),
        };
        out.map(|o| (o, engine))
    })
    .await
    .map_err(err)?
    .map_err(err)?;
    let secs = t0.elapsed().as_secs_f64();
    println!("{}{}", a.prompt, tok.decode(&out));
    let s = &engine.stats;
    eprintln!(
        "---\n{} prompt tokens, {} generated in {:.2}s ({:.1} tok/s), {} model passes, KV {:.1} KiB",
        s.prompt_tokens,
        s.generated,
        secs,
        s.generated as f64 / secs.max(1e-9),
        s.forwards,
        engine.cache().bytes() as f64 / 1024.0
    );
    if s.drafted > 0 {
        eprintln!(
            "speculation: {}/{} drafted tokens accepted ({:.2} tokens per pass)",
            s.accepted,
            s.drafted,
            s.generated as f64 / s.forwards.max(1) as f64
        );
    }
    if let Some(layers) = streamer {
        let r = layers.overlap_report();
        eprintln!(
            "streaming: {} layer loads ({} read ahead, {} on demand); waited {:.0} ms of {:.0} ms load time ({:.0}% hidden), {} loads overlapped compute",
            r.prefetched_loads + r.demand_loads,
            r.prefetched_loads,
            r.demand_loads,
            r.wait_ms,
            r.load_ms,
            r.hidden_fraction * 100.0,
            r.loads_overlapping_compute
        );
        if let Some(path) = STREAM_TRACE.get() {
            let doc = serde_json::json!({ "report": r, "events": layers.trace() });
            std::fs::write(path, serde_json::to_vec_pretty(&doc).map_err(err)?)?;
            eprintln!("streaming: timeline written to {}", path.display());
        }
    }
    Ok(())
}

/// `--lookahead W,N,G`: window, n-gram size and candidates per round; omitted trailing values keep their defaults.
pub fn parse_lookahead(spec: Option<&str>) -> Result<Option<ws_spec::lookahead::LookaheadConfig>> {
    let Some(spec) = spec else { return Ok(None) };
    let mut cfg = ws_spec::lookahead::LookaheadConfig::default();
    let nums: std::result::Result<Vec<usize>, _> =
        spec.split(',').map(|p| p.trim().parse::<usize>()).collect();
    let nums = nums.map_err(|_| {
        err(format!(
            "--lookahead takes WINDOW,NGRAM,CANDIDATES (numbers), got '{spec}'"
        ))
    })?;
    if nums.len() > 3 {
        return Err(err(format!(
            "--lookahead takes at most three numbers, got '{spec}'"
        )));
    }
    if let Some(w) = nums.first() {
        cfg.window = *w;
    }
    if let Some(n) = nums.get(1) {
        if *n < 2 {
            return Err(err("the lookahead n-gram size must be at least 2"));
        }
        cfg.ngram = *n;
    }
    if let Some(g) = nums.get(2) {
        cfg.candidates = *g;
    }
    if cfg.window > 64 || cfg.candidates > 64 || cfg.ngram > 16 {
        return Err(err(
            "lookahead is limited to window ≤ 64, n-gram ≤ 16 and candidates ≤ 64",
        ));
    }
    Ok(Some(cfg))
}

#[cfg(test)]
mod lookahead_args {
    use super::parse_lookahead;

    #[test]
    fn the_lookahead_spec_parses_with_defaults_and_rejects_nonsense() {
        assert!(parse_lookahead(None).unwrap().is_none());
        let d = ws_spec::lookahead::LookaheadConfig::default();
        let c = parse_lookahead(Some("0,4,2")).unwrap().unwrap();
        assert_eq!(
            (c.window, c.ngram, c.candidates),
            (d.window, d.ngram, d.candidates),
            "the flag's bare form is the library default"
        );
        let c = parse_lookahead(Some("4,4,4")).unwrap().unwrap();
        assert_eq!((c.window, c.ngram, c.candidates), (4, 4, 4));
        let c = parse_lookahead(Some("6")).unwrap().unwrap();
        assert_eq!(
            (c.window, c.ngram, c.candidates),
            (6, d.ngram, d.candidates)
        );
        let c = parse_lookahead(Some("0, 2, 9")).unwrap().unwrap();
        assert_eq!((c.window, c.ngram, c.candidates), (0, 2, 9));
        for bad in [
            "", "a", "1,2,3,4", "4,1,4", "65,4,4", "4,4,65", "4,17,4", "-1",
        ] {
            assert!(parse_lookahead(Some(bad)).is_err(), "{bad}");
        }
    }
}

pub struct ServeArgs {
    pub addr: String,
    pub api_key: Option<String>,
    pub name: Option<String>,
    pub max_concurrent: usize,
    pub kv: String,
    pub speculative: Option<usize>,
    pub lookahead: Option<ws_spec::lookahead::LookaheadConfig>,
    pub load: LoadArgs,
}

pub async fn serve(provider: &WeightProvider, reference: &str, a: ServeArgs) -> Result<()> {
    let kv = parse_kv(&a.kv)?;
    let loaded = load(provider, &a.load).await?;
    let (model, tokenizer) = (loaded.model.clone(), loaded.tokenizer()?);
    let listener = tokio::net::TcpListener::bind(&a.addr).await?;
    let addr = listener.local_addr()?;
    let cfg = ws_runtime::server::ServerConfig {
        model_name: a.name.unwrap_or_else(|| reference.to_string()),
        max_concurrent: a.max_concurrent,
        kv,
        api_key: a.api_key,
        speculative: a.speculative,
        lookahead: a.lookahead,
        ..Default::default()
    };
    println!(
        "listening   http://{addr}  (POST /v1/chat/completions, /v1/completions; GET /v1/models, /health, /metrics)"
    );
    if cfg.api_key.is_none() && !addr.ip().is_loopback() {
        eprintln!(
            "warning: listening on a non-loopback address without --api-key; anyone who can reach it can use the model"
        );
    }
    let server = ws_runtime::server::Server::new(model, tokenizer, cfg);
    ws_runtime::server::serve(listener, server, shutdown_signal()).await;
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
    let loaded = load(provider, &a.load).await?;
    let (model, tok) = (loaded.model.clone(), loaded.tokenizer()?);
    let template = ChatTemplate::detect(&tok);
    eprintln!("chat        {template:?} format; /reset starts over, /exit (or end of input) quits");
    tokio::task::spawn_blocking(move || -> Result<()> {
        use std::io::{BufRead, Write};
        let mut engine = Engine::new(model, kv);
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: a.temperature,
            top_k: a.top_k,
            top_p: a.top_p,
            repetition_penalty: 1.0,
            seed: a.seed,
        });
        let params = GenParams {
            max_new: a.max_new,
            stop: template.end_tokens(&tok),
        };
        let mut history: Vec<(String, String)> = a
            .system
            .iter()
            .map(|s| ("system".to_string(), s.clone()))
            .collect();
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
            let msgs: Vec<Message<'_>> = history
                .iter()
                .map(|(r, c)| Message {
                    role: r,
                    content: c,
                })
                .collect();
            let prompt = tok.encode_prompt(&template.render(&msgs));
            let (mut shown, mut produced) = (String::new(), Vec::new());
            let out = std::io::stdout();
            let reply = engine
                .generate_streaming(&prompt, &params, &mut sampler, &mut |t| {
                    produced.push(t);
                    let text = tok.decode(&produced);
                    // hold back an incomplete character until it is whole
                    if !text.ends_with('\u{FFFD}')
                        && text.len() > shown.len()
                        && text.is_char_boundary(shown.len())
                    {
                        let mut o = out.lock();
                        let _ = write!(o, "{}", &text[shown.len()..]);
                        let _ = o.flush();
                        shown = text;
                    }
                    true
                })
                .map_err(err)?;
            println!();
            let text: Vec<u32> = reply
                .into_iter()
                .filter(|t| !params.stop.contains(t))
                .collect();
            history.push(("assistant".into(), tok.decode(&text)));
        }
        let s = &engine.stats;
        eprintln!(
            "---\n{} prompt tokens ({} reused from the cache), {} generated",
            s.prompt_tokens, s.reused_prefix, s.generated
        );
        Ok(())
    })
    .await
    .map_err(err)?
}

pub struct CheckArgs {
    pub tokens: Vec<u32>,
    pub expect: Option<PathBuf>,
    pub top: usize,
    pub tolerance: f32,
    pub load: LoadArgs,
}

/// Runs a forward pass on fixed token ids and prints (or checks) the top
/// logits, so a model's output can be compared with another implementation's.
pub async fn check(provider: &WeightProvider, a: CheckArgs) -> Result<()> {
    let tokens = a.tokens.clone();
    let logits = if ws_runtime::loader::is_mamba(provider) {
        let model = mamba_load(provider, &a.load)
            .await
            .map_err(|e| err(format!("could not load the model: {e}")))?;
        if a.tokens.iter().any(|t| *t as usize >= model.cfg.vocab) {
            return Err(err(format!(
                "a token id is outside the vocabulary of {}",
                model.cfg.vocab
            )));
        }
        tokio::task::spawn_blocking(move || model.forward(&tokens, &mut model.new_state()))
            .await
            .map_err(err)?
            .map_err(err)?
    } else {
        let Loaded { model, cfg, .. } = load(provider, &a.load)
            .await
            .map_err(|e| err(format!("could not load the model: {e}")))?;
        if a.tokens.iter().any(|t| *t as usize >= cfg.vocab) {
            return Err(err(format!(
                "a token id is outside the vocabulary of {}",
                cfg.vocab
            )));
        }
        tokio::task::spawn_blocking(move || {
            let mut cache = ws_runtime::KvCache::new(&model.cfg, KvFormat::F32);
            model
                .forward(&tokens, &mut cache, ws_runtime::Want::Last)
                .map(|mut v| v.remove(0))
        })
        .await
        .map_err(err)?
        .map_err(err)?
    };
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|x, y| logits[*y].total_cmp(&logits[*x]).then(x.cmp(y)));
    let top: Vec<(usize, f32)> = idx.iter().take(a.top).map(|i| (*i, logits[*i])).collect();
    println!("top {} logits after {} tokens:", top.len(), a.tokens.len());
    for (i, l) in &top {
        println!("  {i:>8}  {l:>12.5}");
    }
    let Some(path) = a.expect else { return Ok(()) };
    // expected: {"top": [[token, logit], ...]} from a reference implementation
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path)?).map_err(err)?;
    let want: Vec<(usize, f32)> = v
        .get("top")
        .and_then(|t| t.as_array())
        .ok_or_else(|| err("expected file needs a \"top\" array of [token, logit] pairs"))?
        .iter()
        .filter_map(|p| Some((p.get(0)?.as_u64()? as usize, p.get(1)?.as_f64()? as f32)))
        .collect();
    if want.is_empty() {
        return Err(err("the expected file lists no tokens"));
    }
    let mut worst = 0f32;
    for (t, l) in &want {
        worst = worst.max((logits.get(*t).copied().unwrap_or(f32::NAN) - l).abs());
    }
    let top1_ok = top.first().map(|x| x.0) == want.first().map(|x| x.0);
    let overlap = want
        .iter()
        .filter(|(t, _)| top.iter().any(|(u, _)| u == t))
        .count();
    println!(
        "compared with the reference: top-1 {} · {overlap}/{} of its top tokens in ours · worst logit difference {worst:.5} (tolerance {})",
        if top1_ok { "matches" } else { "DIFFERS" },
        want.len(),
        a.tolerance
    );
    if !top1_ok || worst.is_nan() || worst > a.tolerance {
        return Err(err(
            "the model's output does not match the reference within tolerance",
        ));
    }
    println!("ok");
    Ok(())
}

/// Opens a stored adapter (a PEFT directory imported as its own model).
pub async fn open_adapter(
    store: &ws_store::ObjectStore,
    reference: Option<&str>,
    merge: bool,
) -> Result<Option<Arc<ws_runtime::lora::Adapter>>> {
    let Some(r) = reference else { return Ok(None) };
    let root = store.resolve(r)?;
    let p = WeightProvider::open_local(store, &root, ws_provider::ProviderConfig::default())?;
    let adapter = ws_runtime::loader::load_adapter(&p).await.map_err(err)?;
    Ok(Some(Arc::new(if merge {
        adapter.merged()
    } else {
        adapter
    })))
}

/// Prints the token ids a model's tokenizer produces for `text` (without loading any weights).
pub async fn tokenize(
    provider: &WeightProvider,
    text: &str,
    file: Option<&PathBuf>,
    add_bos: bool,
) -> Result<()> {
    let (_, embedded) = if file.is_some() {
        (None, None)
    } else {
        ws_runtime::loader::discover(provider, None)
            .await
            .map(|(c, t)| (Some(c), t))
            .map_err(err)?
    };
    let tok = match (file, embedded) {
        (Some(p), _) => Tokenizer::from_hf_json(&std::fs::read_to_string(p)?).map_err(err)?,
        (None, Some(t)) => t,
        (None, None) => match manifest_file(provider, "tokenizer.json")
            .await
            .and_then(|b| String::from_utf8(b).ok())
        {
            Some(t) => Tokenizer::from_hf_json(&t).map_err(err)?,
            None => return Err(err("no tokenizer found")),
        },
    };
    let ids = if add_bos {
        tok.encode_prompt(text)
    } else {
        tok.encode(text)
    };
    println!("{}", serde_json::to_string(&ids).map_err(err)?);
    Ok(())
}

/// Resolves when the process is asked to stop: Ctrl-C (SIGINT) or, on Unix, SIGTERM, which is what
/// systemd, Docker and Kubernetes send. The handlers are installed when this is *called*, not when
/// the future is first polled, so a signal that arrives in between is not lost to the default action.
pub fn shutdown_signal() -> impl std::future::Future<Output = ()> {
    #[cfg(unix)]
    let term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
    async move {
        #[cfg(unix)]
        {
            let mut term = term;
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async { match term.as_mut() { Some(t) => { t.recv().await; } None => std::future::pending::<()>().await } } => {}
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
    }
}

#[cfg(all(test, unix))]
mod signal_tests {
    #[tokio::test]
    async fn sigterm_is_a_graceful_shutdown_request() {
        let stop = super::shutdown_signal();
        let pid = std::process::id().to_string();
        assert!(
            std::process::Command::new("kill")
                .args(["-TERM", &pid])
                .status()
                .unwrap()
                .success()
        );
        tokio::time::timeout(std::time::Duration::from_secs(5), stop)
            .await
            .expect("SIGTERM resolved the shutdown future");
    }
}
