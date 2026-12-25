//! `weightswarm run`: generate text from a stored model on the CPU.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use ws_core::{Error, Result};
use ws_provider::WeightProvider;
use ws_quant::formats::Format;
use ws_runtime::loader::{LoadOptions, Scheme, detect_scheme, load_model};
use ws_runtime::{Config, Engine, GenParams, KvFormat, Sampler, SamplerConfig, Tokenizer};
use ws_spec::draft::NgramDrafter;

pub struct RunArgs {
    pub dflash: Option<WeightProvider>,
    pub eagle: Option<WeightProvider>,
    pub draft_model: Option<WeightProvider>,
    pub ctx: Option<usize>,
    pub expert_budget: Option<u64>,
    pub adapter: Option<Arc<ws_runtime::lora::Adapter>>,
    pub prompt: String,
    pub images: Vec<PathBuf>,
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

static QUIET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Stops [`load`] from describing the model on standard output (for commands whose output is a report or JSON).
pub fn set_quiet() {
    QUIET.store(true, std::sync::atomic::Ordering::Relaxed);
}

macro_rules! say {
    ($($t:tt)*) => {
        if !QUIET.load(std::sync::atomic::Ordering::Relaxed) {
            println!($($t)*);
        }
    };
}

fn err(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

async fn manifest_file(p: &WeightProvider, name: &str) -> Option<Vec<u8>> {
    ws_runtime::encoder::side_file(p, name)
        .await
        .map(String::into_bytes)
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

impl LoadArgs {
    /// The same machine-level options for another model: its own configuration, tokenizer and no adapter.
    fn like(&self) -> LoadArgs {
        LoadArgs {
            heads: None,
            quantize: self.quantize.clone(),
            tokenizer: None,
            config: None,
            threads: self.threads,
            stream_budget: self.stream_budget,
            prefetch: self.prefetch,
            adapter: None,
            ctx: self.ctx,
            expert_budget: self.expert_budget,
        }
    }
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

static EXPERT_LOW: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
static EXPERT_NOTES: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Records the global `--expert-low-precision` choice and where expert statistics are kept.
pub fn set_expert_options(low: Option<String>, home: &std::path::Path) {
    let _ = EXPERT_LOW.set(low);
    let _ = EXPERT_NOTES.set(home.join("experts"));
}

/// What `--tune-threads` asked for, and the file that remembers the outcomes.
static TUNE: std::sync::OnceLock<(ws_runtime::pace::Aim, PathBuf)> = std::sync::OnceLock::new();

pub fn parse_aim(s: &str) -> std::result::Result<ws_runtime::pace::Aim, String> {
    match s {
        "speed" => Ok(ws_runtime::pace::Aim::Speed),
        "energy" => Ok(ws_runtime::pace::Aim::Energy),
        _ => Err("must be speed or energy".into()),
    }
}

/// Applies `--tune-threads` and `--max-temperature`.
pub fn set_pace(
    aim: Option<ws_runtime::pace::Aim>,
    limit: Option<f64>,
    home: &std::path::Path,
) -> Result<()> {
    if let Some(a) = aim {
        let _ = TUNE.set((a, home.join("threads.json")));
    }
    if let Some(c) = limit {
        if !(30.0..=120.0).contains(&c) {
            return Err(err("--max-temperature must be between 30 and 120"));
        }
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        ws_runtime::pace::watch_temperature(c, cores).map_err(err)?;
    }
    Ok(())
}

/// Finds (or recalls) the best thread counts for `model` and uses them from now on.
fn tune_threads(provider: &WeightProvider, model: &ws_runtime::Model) -> Result<()> {
    use ws_runtime::pace::{Aim, Threads, choose, measure, set};
    let Some((aim, file)) = TUNE.get() else {
        return Ok(());
    };
    let key = format!(
        "{} {} {aim:?} {}",
        provider.manifest().root_id()?,
        model.threads,
        model.bytes()
    );
    let mut known: std::collections::BTreeMap<String, Threads> = std::fs::read(file)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let found = match known.get(&key) {
        Some(t) => *t,
        None => {
            let trials = measure(model, &ws_infer::energy::EnergyMeter::system()).map_err(err)?;
            let pick = |t: &[ws_runtime::pace::Trial]| {
                choose(t, *aim).ok_or_else(|| {
                    err("--tune-threads energy: this machine's energy counters cannot be read; use speed")
                })
            };
            let t = Threads {
                prompt: pick(&trials[0])?,
                token: pick(&trials[1])?,
            };
            known.insert(key, t);
            std::fs::write(file, serde_json::to_vec_pretty(&known)?)?;
            t
        }
    };
    set(found);
    say!(
        "threads     {} for prompts, {} for single tokens ({})",
        found.prompt,
        found.token,
        if *aim == Aim::Speed {
            "the fastest here"
        } else {
            "the least energy per token here"
        }
    );
    Ok(())
}

/// How often each expert of a model was used: here, or by others as the swarm reports it.
pub fn expert_usage(home: &std::path::Path, root: &ws_core::ObjectId) -> Option<Vec<Vec<f64>>> {
    let dir = home.join("experts");
    [format!("{root}.json"), crate::swarm_cmd::typical_name(root)]
        .iter()
        .find_map(|f| {
            let b = std::fs::read(dir.join(f)).ok()?;
            serde_json::from_slice::<ws_moe::controller::Learned>(&b).ok()
        })
        .map(|l| l.usage)
}

/// Starts prediction from what the last session learned about this model's experts, and keeps writing down what this one
/// learns. The file stays on this machine.
fn remember_experts(provider: &WeightProvider, e: Arc<ws_runtime::loader::StreamedExperts>) {
    use ws_runtime::model::ExpertSource;
    let (Some(dir), Ok(root)) = (EXPERT_NOTES.get(), provider.manifest().root_id()) else {
        return;
    };
    let path = dir.join(format!("{root}.json"));
    let start = |p: &std::path::Path| {
        std::fs::read(p)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .is_some_and(|l| e.start_from(&l))
    };
    if start(&path) {
        say!("experts     prediction starts from the last session's usage");
    } else if start(&dir.join(crate::swarm_cmd::typical_name(&root))) {
        say!("experts     prediction starts from what other users of this model report");
    }
    let weak = Arc::downgrade(&e);
    let dir = dir.clone();
    std::thread::spawn(move || {
        let mut loads = 0;
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let Some(e) = weak.upgrade() else { return };
            if e.loads() == loads {
                continue;
            }
            loads = e.loads();
            if let Some(l) = e.learned() {
                let write = || -> std::io::Result<()> {
                    let data = serde_json::to_vec(&l)?;
                    ws_store::fsutil::write_atomic(&dir.join("tmp"), &path, &data, false)
                };
                if let Err(err) = write() {
                    tracing::warn!("expert statistics not saved: {err}");
                    return;
                }
            }
        }
    });
}

static EARLY_EXIT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();

/// Records the global `--early-exit` choice.
pub fn set_early_exit(depth: Option<usize>) {
    let _ = EARLY_EXIT.set(depth);
}

/// The model `--draft-model` or `--early-exit` drafts with.
/// The largest stored model that can draft for `target` (lever 1): the same tokens, at most a third of the bytes.
pub async fn find_draft(
    store: &ws_store::ObjectStore,
    target: &ws_core::ObjectId,
) -> Result<Option<WeightProvider>> {
    async fn tokens(p: &WeightProvider) -> Option<Tokenizer> {
        match ws_runtime::loader::discover(p, None).await.ok()? {
            (_, Some(t)) => Some(t),
            _ => Tokenizer::from_hf_json(&tokenizer_text(p, None).await.ok()?).ok(),
        }
    }
    let open = |root: &ws_core::ObjectId| {
        WeightProvider::open_local(store, root, ws_provider::ProviderConfig::default())
    };
    let main = open(target)?;
    let limit = main.manifest().total_size() / 3;
    let Some(want) = tokens(&main).await else {
        return Ok(None);
    };
    let mut small: Vec<_> = store
        .list_manifests()?
        .into_iter()
        .filter(|(root, env)| root != target && env.manifest.total_size() <= limit)
        .collect();
    small.sort_by_key(|(_, env)| std::cmp::Reverse(env.manifest.total_size()));
    for (root, env) in small {
        let Ok(p) = open(&root) else { continue };
        if tokens(&p).await.is_some_and(|t| t.same_tokens(&want)) {
            say!(
                "drafting    with {}@{}",
                env.manifest.name,
                env.manifest.revision
            );
            return Ok(Some(p));
        }
    }
    say!("drafting    no stored model is small enough and has the same tokens");
    Ok(None)
}

async fn draft_model(
    provider: Option<&WeightProvider>,
    load_args: &LoadArgs,
    target: &Arc<ws_runtime::Model>,
) -> Result<Option<ws_runtime::engine::DraftModel>> {
    let depth = EARLY_EXIT.get().copied().flatten();
    let gamma = MTP.get().map_or(3, |(_, g)| *g).max(1);
    let d = match (provider, depth) {
        (Some(_), Some(_)) => return Err(err("choose one of --draft-model and --early-exit")),
        (Some(p), None) => ws_runtime::engine::DraftModel {
            model: load(p, &load_args.like()).await?.model,
            depth: None,
            gamma,
        },
        (None, Some(_)) => ws_runtime::engine::DraftModel {
            model: target.clone(),
            depth,
            gamma,
        },
        (None, None) => return Ok(None),
    };
    d.check(target).map_err(err)?;
    println!(
        "draft       {}, up to {gamma} tokens per pass, {:.0}% of a step per token",
        match d.depth {
            Some(n) => format!("the model's own first {n} layers"),
            None => format!("{} layers", d.model.cfg.layers),
        },
        d.cost(target) * 100.0
    );
    Ok(Some(d))
}

static GPU_RESIDENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Records the global `--gpu-resident` choice.
pub fn set_gpu_resident(on: bool) {
    GPU_RESIDENT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Plain generation with every layer, the KV cache and the activations on a CUDA/ROCm device.
fn generate_resident(
    model: std::sync::Arc<ws_runtime::model::Model>,
    prompt: &[u32],
    params: &GenParams,
    sampler: &mut Sampler,
    stats: &mut ws_runtime::engine::Stats,
) -> ws_runtime::Result<Vec<u32>> {
    let gpu = ws_runtime::matrix::gpu_device()
        .ok_or_else(|| ws_runtime::Error::Config("--gpu-resident needs --gpu".into()))?;
    let want = prompt.len() + params.max_new + 1;
    fn go<D: ws_runtime::resident::DeviceOps>(
        mut dec: ws_runtime::resident::ResidentDecoder<D>,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
    ) -> ws_runtime::Result<(Vec<u32>, usize)> {
        let out =
            dec.generate_streaming(prompt, params, sampler, &mut Vec::new(), &mut |_| true)?;
        Ok((out, dec.position()))
    }
    use ws_runtime::resident::ResidentDecoder;
    let (out, positions) = match (gpu.native(), gpu.wgpu()) {
        (Some(d), _) => go(
            ResidentDecoder::new(model, d.clone(), want)?,
            prompt,
            params,
            sampler,
        )?,
        (None, Some(d)) => go(
            ResidentDecoder::new(model, d.clone(), want)?,
            prompt,
            params,
            sampler,
        )?,
        (None, None) => unreachable!("a GPU is one or the other"),
    };
    stats.prompt_tokens = prompt.len();
    stats.generated = out.len();
    stats.forwards = prompt.len().saturating_sub(1) + out.len();
    eprintln!("device-resident decode: {positions} positions on the device");
    Ok(out)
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

/// `--kv`: one format, or a plan that has to wait for the model.
pub enum Kv {
    Fixed(KvFormat),
    /// The best format per layer for a full context within this many bytes.
    Plan(u64),
}

const SAMPLE: &str = "The library opened at nine, but by half past eight there was already a queue along the wall. \
A woman with a red umbrella asked whether the maps from 1847 could be photographed; the librarian, who had answered \
that question many times, said yes, without a flash, and only on the second floor. Meanwhile two students argued about \
whether 17 is larger than the square root of 300 (it is not: sqrt(300) = 17.32...). `for i in range(10): print(i)` was \
written on the board from yesterday's class, next to a half-erased drawing of a bridge.";

impl Kv {
    fn resolve(self, l: &Loaded) -> Result<KvFormat> {
        let budget = match self {
            Kv::Fixed(f) => return Ok(f),
            Kv::Plan(b) => b,
        };
        let mut ids = l.tokenizer.as_ref().map_or_else(
            || {
                (0..128)
                    .map(|i| (i * 7919 + 13) % l.cfg.vocab as u32)
                    .collect()
            },
            |t| t.encode_prompt(SAMPLE),
        );
        ids.truncate(l.cfg.max_seq.min(256));
        let f = ws_runtime::kv::plan(&l.model, &ids, budget).map_err(err)?;
        let mut count: std::collections::BTreeMap<String, usize> = Default::default();
        for i in 0..l.cfg.layers {
            *count.entry(format!("{:?}", f.layer(i))).or_default() += 1;
        }
        let parts: Vec<String> = count.iter().map(|(f, n)| format!("{n}×{f}")).collect();
        eprintln!(
            "kv plan     {} for {} positions within {:.0} MiB",
            parts.join(" "),
            l.cfg.max_seq,
            budget as f64 / 1048576.0
        );
        Ok(f)
    }
}

pub fn parse_kv(s: &str) -> Result<Kv> {
    if let Some(size) = s.strip_prefix("plan:") {
        return crate::parse_size(size).map(Kv::Plan).map_err(err);
    }
    match s {
        "f16" => Ok(KvFormat::F16),
        "q5_0" | "q5" => Ok(KvFormat::Q5_0),
        "f32" => Ok(KvFormat::F32),
        "q8_0" | "q8" => Ok(KvFormat::Q8_0),
        "q4_0" | "q4" => Ok(KvFormat::Q4_0),
        "fp8" | "fp8_e4m3" | "e4m3" => Ok(KvFormat::Fp8E4M3),
        "fp8_e5m2" | "e5m2" => Ok(KvFormat::Fp8E5M2),
        "tiled" | "f32_tiled" => Ok(KvFormat::Tiled),
        other => Err(err(format!(
            "--kv must be f32, f16, tiled, q8_0, q5_0, q4_0, fp8 (e4m3), fp8_e5m2 or plan:SIZE, not '{other}'"
        ))),
    }
    .map(Kv::Fixed)
}

/// The part of the model that looks at pictures, if it has one.
async fn vision(
    provider: &WeightProvider,
    a: &LoadArgs,
    dim: usize,
) -> Result<Option<Arc<ws_runtime::vision::VisionModel>>> {
    let opts = LoadOptions {
        prepack: true,
        quantize: match a.quantize.as_deref() {
            None | Some("none") => None,
            Some(s) => Format::parse(s),
        },
        threads: a
            .threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        adapter: None,
    };
    ws_runtime::vision::load_vision(provider, dim, &opts)
        .await
        .map(|v| v.map(Arc::new))
        .map_err(err)
}

/// Looks at the pictures in these files.
async fn look(
    provider: &WeightProvider,
    a: &LoadArgs,
    model: &Arc<ws_runtime::Model>,
    files: &[PathBuf],
) -> Result<(
    Arc<ws_runtime::vision::VisionModel>,
    Vec<Arc<ws_runtime::vision::ImageRows>>,
)> {
    let v = vision(provider, a, model.cfg.dim).await?.ok_or_else(|| {
        err("this model does not take pictures (LLaVA models with a CLIP or SigLIP tower do)")
    })?;
    let (seer, model) = (v.clone(), model.clone());
    let bytes = files
        .iter()
        .map(std::fs::read)
        .collect::<std::io::Result<Vec<_>>>()?;
    let rows = tokio::task::spawn_blocking(move || {
        bytes
            .iter()
            .map(|b| seer.image(&model, b))
            .collect::<ws_runtime::Result<Vec<_>>>()
    })
    .await
    .map_err(err)?
    .map_err(err)?;
    Ok((v, rows))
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
    let opts = load_options(a)?;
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

/// The text of the tokenizer file: `file`, or the model's own tokenizer.json.
pub async fn tokenizer_text(provider: &WeightProvider, file: Option<&PathBuf>) -> Result<String> {
    if let Some(p) = file {
        return Ok(std::fs::read_to_string(p)?);
    }
    manifest_file(provider, "tokenizer.json")
        .await
        .and_then(|b| String::from_utf8(b).ok())
        .ok_or_else(|| err("no tokenizer found; pass --tokenizer"))
}

async fn hf_tokenizer(provider: &WeightProvider, file: Option<&PathBuf>) -> Result<Tokenizer> {
    Tokenizer::from_hf_json(&tokenizer_text(provider, file).await?).map_err(err)
}

/// A text encoder with its tokenizer.
pub async fn load_encoder(
    provider: &WeightProvider,
    a: &LoadArgs,
) -> Result<(
    Arc<ws_runtime::encoder::EncoderModel>,
    Arc<ws_runtime::wordpiece::TextTokenizer>,
)> {
    let opts = LoadOptions {
        quantize: match a.quantize.as_deref() {
            None | Some("none") => None,
            Some(s) => Some(
                Format::parse(s)
                    .ok_or_else(|| err(format!("unknown quantization format '{s}'")))?,
            ),
        },
        threads: a
            .threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        adapter: None,
        prepack: a.quantize.is_some() && PREPACK.get() != Some(&Prepack::Never),
    };
    let m = ws_runtime::encoder::load_encoder(provider, &opts)
        .await
        .map_err(err)?;
    let text = tokenizer_text(provider, a.tokenizer.as_ref()).await?;
    let t = ws_runtime::wordpiece::TextTokenizer::from_hf_json(&text).map_err(err)?;
    say!(
        "model       text encoder, {} layers, dim {}, up to {} tokens, {:?} pooling ({:.1} MiB resident)",
        m.cfg.layers,
        m.cfg.dim,
        m.cfg.max_tokens(),
        m.pooling,
        m.bytes() as f64 / 1048576.0
    );
    Ok((Arc::new(m), Arc::new(t)))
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
    let tok = hf_tokenizer(provider, a.tokenizer.as_ref()).await?;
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
    // attention layers keep keys and values for every position
    let attends = model
        .cfg
        .hybrid
        .as_ref()
        .is_some_and(|h| h.kinds.iter().any(|k| *k != ws_runtime::mamba::Kind::Mamba));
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
        "---\n{} prompt tokens, {} generated in {:.2}s ({:.1} tok/s), state {:.1} KiB{}",
        prompt.len(),
        out.len(),
        secs,
        out.len() as f64 / secs.max(1e-9),
        st.bytes() as f64 / 1024.0,
        if attends {
            ""
        } else {
            " (constant in the context length)"
        }
    );
    Ok(())
}

/// Reads configuration and tokenizer, then streams the weights into memory.
/// When to rearrange Q8_0/Q4_0 weights for this CPU's int8 instructions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Prepack {
    /// When the weights take at most half of the free memory.
    #[default]
    Auto,
    Always,
    Never,
}

static PREPACK: std::sync::OnceLock<Prepack> = std::sync::OnceLock::new();

pub fn set_prepack(p: Prepack) {
    let _ = PREPACK.set(p);
}

static FFN_DROP: std::sync::OnceLock<f64> = std::sync::OnceLock::new();

pub fn set_ffn_drop(share: f64) {
    let _ = FFN_DROP.set(share);
}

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
    let size = provider.manifest().total_size();
    let prepack = a.stream_budget.is_none()
        && match PREPACK.get().copied().unwrap_or_default() {
            Prepack::Always => true,
            Prepack::Never => false,
            // a packed copy replaces a view of the mapped file, so it needs real memory
            Prepack::Auto => {
                quantize.is_some()
                    || crate::meminfo_kib("MemAvailable:").is_none_or(|k| size <= k * 512)
            }
        };
    let opts = LoadOptions {
        prepack,
        quantize,
        threads: a
            .threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        adapter: a.adapter.clone(),
    };
    if let Some(ad) = &a.adapter {
        say!(
            "adapter     rank {} (scale {}), {} matrices, {:.1} MiB",
            ad.rank,
            ad.scale,
            ad.updates.len(),
            ad.bytes() as f64 / 1048576.0
        );
    }
    say!(
        "model       {} layers, dim {}, {} heads ({} kv), vocab {}",
        cfg.layers,
        cfg.dim,
        cfg.heads,
        cfg.kv_heads,
        cfg.vocab
    );
    let mut streamer = None;
    let model = match a.stream_budget {
        Some(budget) => {
            let expert_budget = a.expert_budget.unwrap_or(budget);
            let low = match EXPERT_LOW.get().and_then(|f| f.as_deref()) {
                None => None,
                Some(s) => Some(ws_runtime::loader::LowExperts {
                    format: Format::parse(s).ok_or_else(|| {
                        err(format!("unknown --expert-low-precision format '{s}'"))
                    })?,
                    full_bytes: expert_budget / 2,
                }),
            };
            let (m, layers, experts) = ws_runtime::loader::load_streamed_approx(
                provider,
                &cfg,
                &opts,
                budget as usize,
                a.prefetch,
                expert_budget as usize,
                low,
            )
            .await
            .map_err(err)?;
            if let Some(e) = experts {
                if ws_runtime::loader::is_nested(provider, &cfg) {
                    say!(
                        "experts     small bases, with refinements for the most used ones within half the expert budget: the output is an approximation"
                    );
                }
                if low.is_some() {
                    say!(
                        "experts     little-used ones are held in a smaller format: the output is an approximation"
                    );
                }
                remember_experts(provider, e);
            }
            say!(
                "streaming   layers on demand within {:.0} MiB, {} ahead",
                budget as f64 / 1048576.0,
                a.prefetch
            );
            if layers.all_layers_fit() {
                let n = layers.complete_in_background();
                say!(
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
                say!(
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
            None => {
                let mut m = load_model(provider, &cfg, &opts).await.map_err(err)?;
                m.ffn_drop = FFN_DROP.get().copied().unwrap_or(0.0);
                Arc::new(m)
            }
        },
    };
    say!(
        "loaded      {:.1} MiB resident in {:.2}s",
        model.bytes() as f64 / 1048576.0,
        started.elapsed().as_secs_f64()
    );
    if a.stream_budget.is_none() {
        tune_threads(provider, &model)?;
    }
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
    let load_args = LoadArgs {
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
    };
    let loaded = load(provider, &load_args).await?;
    let kv = kv.resolve(&loaded)?;
    let tok = loaded.tokenizer()?;
    let (model, cfg, streamer) = (loaded.model, loaded.cfg, loaded.streamer);
    // held to the end: the model knows a picture as long as someone does
    let mut pictures = Vec::new();
    let prompt = if a.images.is_empty() {
        tok.encode_prompt(&a.prompt)
    } else {
        let (v, rows) = look(provider, &load_args, &model, &a.images).await?;
        let mark = ws_runtime::vision::PLACEHOLDER;
        let p = v.prompt(&tok, &a.prompt, mark, &rows).map_err(err)?;
        pictures = rows;
        p
    };
    if prompt.is_empty() {
        return Err(err("the prompt is empty"));
    }
    let known =
        |t: &u32| (*t as usize) < cfg.vocab || pictures.iter().any(|p| p.tokens().any(|x| x == *t));
    if let Some(bad) = prompt.iter().find(|t| !known(t)) {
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
                prepack: false,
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
                prepack: false,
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
                prepack: false,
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
    let machine = LoadArgs {
        heads: None,
        quantize: a.quantize.clone(),
        tokenizer: None,
        config: None,
        threads: a.threads,
        stream_budget: None,
        prefetch: a.prefetch,
        adapter: None,
        ctx: a.ctx,
        expert_budget: None,
    };
    let draft_model = draft_model(a.draft_model.as_ref(), &machine, &model).await?;
    let sampling = sampler.cfg.clone();
    let meter = ws_infer::energy::EnergyMeter::system();
    let energy_before = meter.read();
    let (out, engine) = tokio::task::spawn_blocking(move || {
        let resident_model = model.clone();
        let mut engine = Engine::new(model, kv);
        let resident = GPU_RESIDENT.load(std::sync::atomic::Ordering::Relaxed);
        if resident
            && (dflash.is_some()
                || mtp.is_some()
                || lookahead.is_some()
                || medusa.is_some()
                || draft_model.is_some()
                || speculative.is_some())
        {
            return Err(ws_runtime::Error::Config(
                "--gpu-resident decodes plainly; drop the speculative-decoding options".into(),
            ));
        }
        let out = match (lookahead, medusa, speculative) {
            _ if resident => generate_resident(
                resident_model.clone(),
                &prompt,
                &params,
                &mut sampler,
                &mut engine.stats,
            ),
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
            _ if draft_model.is_some() => {
                let d = draft_model.as_ref().expect("checked");
                engine.draft_cost = d.cost(&resident_model);
                engine.generate_speculative(
                    &prompt,
                    &params,
                    &mut sampler,
                    &mut d.drafter(&sampling),
                    d.gamma,
                )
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
    if let (true, Some(b), Some(e)) = (meter.available(), &energy_before, meter.read()) {
        let j = meter.joules_between(b, &e);
        if let Some(per) = ws_infer::energy::joules_per_token(j, s.generated as u64) {
            eprintln!(
                "energy: {j:.1} J for the CPU package ({per:.3} J per generated token, prompt included)"
            );
        }
    }
    if let [Some(z), Some(n)] = [0, 1].map(|i| {
        let v = engine.model().ffn_skipped[i].load(std::sync::atomic::Ordering::Relaxed);
        (v > 0).then_some(v)
    }) {
        eprintln!(
            "feed-forward: {:.1}% of the activation blocks were quiet enough to skip",
            100.0 * z as f64 / n as f64
        );
    }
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
    /// Provider of an EAGLE head (`--eagle`) / DFlash draft (`--dflash`), when given.
    pub eagle: Option<WeightProvider>,
    pub draft_model: Option<WeightProvider>,
    pub dflash: Option<WeightProvider>,
    pub serving: ServingOpts,
    pub load: LoadArgs,
}

/// The draft head `serve` should use, from the global `--medusa` / `--mtp` flags and `--eagle` / `--dflash`. At most one is allowed.
async fn build_draft(
    provider: &WeightProvider,
    a: &ServeArgs,
    loaded: &Loaded,
) -> Result<Option<ws_runtime::server::DraftHead>> {
    use ws_runtime::server::DraftHead;
    let cfg = &loaded.model.cfg;
    let medusa = medusa_heads(cfg.dim)?;
    let mtp_on = MTP.get().is_some_and(|(on, _)| *on);
    let chosen = [
        medusa.is_some(),
        mtp_on,
        a.eagle.is_some(),
        a.dflash.is_some(),
        a.draft_model.is_some() || EARLY_EXIT.get().is_some_and(|d| d.is_some()),
    ]
    .iter()
    .filter(|b| **b)
    .count();
    if chosen > 1 {
        return Err(err(
            "choose one of --medusa, --mtp, --eagle, --dflash, --draft-model, --early-exit",
        ));
    }
    let opts = load_options(&a.load)?;
    let gamma = MTP.get().map_or(3, |(_, g)| *g).max(1);
    if let Some((heads, g)) = medusa {
        println!(
            "medusa      {} heads, drafting {g} tokens per pass",
            heads.len()
        );
        return Ok(Some(DraftHead::Medusa {
            heads: Arc::new(heads),
            gamma: g,
        }));
    }
    if let Some(ep) = &a.eagle {
        let head = ws_runtime::loader::load_eagle(ep, cfg, &opts)
            .await
            .map_err(err)?;
        println!(
            "eagle head  {:.1} MiB, drafting {gamma} tokens per pass",
            head.bytes() as f64 / 1048576.0
        );
        return Ok(Some(DraftHead::Mtp {
            head: Arc::new(head),
            gamma,
        }));
    }
    if mtp_on {
        let head = ws_runtime::loader::load_mtp(provider, cfg, &opts)
            .await
            .map_err(err)?
            .ok_or_else(|| err("--mtp: this checkpoint has no multi-token-prediction head (model.mtp_layers.0.*)"))?;
        println!(
            "mtp head    {:.1} MiB, drafting {gamma} tokens per pass",
            head.bytes() as f64 / 1048576.0
        );
        return Ok(Some(DraftHead::Mtp {
            head: Arc::new(head),
            gamma,
        }));
    }
    if let Some(d) = draft_model(a.draft_model.as_ref(), &a.load, &loaded.model).await? {
        return Ok(Some(DraftHead::Model(d)));
    }
    if let Some(dp) = &a.dflash {
        let d = ws_runtime::loader::load_dflash(dp, cfg, &opts)
            .await
            .map_err(err)?;
        println!(
            "dflash      {:.1} MiB, blocks of {} tokens",
            d.bytes() as f64 / 1048576.0,
            d.block_size
        );
        return Ok(Some(DraftHead::DFlash(Arc::new(d))));
    }
    Ok(None)
}

/// `NAME=REFERENCE`, or just a reference, which is then also the name.
fn named(s: &str) -> std::result::Result<(String, String), String> {
    let (n, r) = s.split_once('=').unwrap_or((s, s));
    if n.is_empty() || r.is_empty() {
        return Err(format!("expected NAME=REFERENCE, got '{s}'"));
    }
    Ok((n.to_string(), r.to_string()))
}

/// Serving options beyond a single model.
#[derive(clap::Args, Clone, Debug)]
pub struct ServingOpts {
    /// Serve another stored model under this name; requests choose with their `model` field. Repeatable. It loads when
    /// first asked for, with this command's --quantize, --threads and --ctx.
    #[arg(long = "also", value_name = "NAME=REFERENCE", value_parser = named)]
    pub also: Vec<(String, String)>,
    /// Serve a stored LoRA adapter of the first model under this name, sharing that model's weights. Repeatable.
    #[arg(long = "adapter-as", value_name = "NAME=REFERENCE", value_parser = named)]
    pub adapter_as: Vec<(String, String)>,
    /// Memory all loaded models may use together; the least valuable are released when another is needed (default:
    /// 80 % of the memory available now).
    #[arg(long, value_parser = crate::parse_size)]
    pub model_memory: Option<u64>,
    /// Do not load the model that usually comes next before it is asked for.
    #[arg(long)]
    pub no_prewarm: bool,
    /// Add a model called `auto` that answers with SMALL when it is confident and with LARGE when it is not. Both are
    /// names being served.
    #[arg(long, value_name = "SMALL,LARGE")]
    pub cascade: Option<String>,
    /// Escalate when the small model's mean token probability is below this.
    #[arg(long, default_value_t = 0.6)]
    pub cascade_threshold: f64,
    /// Ask the large model too after every this many accepted answers and adjust the threshold (0: never).
    #[arg(long, default_value_t = 0)]
    pub cascade_check: u64,
    /// A JSON file that says which model follows which, how long steps take and which models stay loaded (see the user
    /// guide): the expected next model is then loaded early from the first run on.
    #[arg(long, value_name = "FILE")]
    pub workflow: Option<PathBuf>,
    /// Memory for reusing context between requests with the same beginning, per model. Requests with a different
    /// `cache_salt` (or `user`) never share any.
    #[arg(long, value_parser = crate::parse_size, default_value = "0")]
    pub kv_cache: u64,
    /// Let that context continue in files of this total size when the memory is full (in the store's `kv` directory,
    /// readable by you only, deleted when the server ends). Needs --kv-cache.
    #[arg(long, value_parser = crate::parse_size, default_value = "0", requires = "kv_cache")]
    pub kv_cache_disk: u64,
    /// When a chat gets too long for the context window, replace its oldest messages by notes instead of refusing the
    /// request: the user's short messages word for word and a summary the model writes. The system message and the latest
    /// messages stay as they are; details the notes leave out are lost to the model. Answers then carry a `compacted` field
    /// with the notes.
    #[arg(long)]
    pub compact_context: bool,
    /// Share that context with other machines serving the same model with the same options: answer them at this private
    /// address (e.g. 192.168.1.10:7450). Needs --kv-cache, --kv-peer and --kv-group-key; single models only.
    #[arg(long, value_name = "IP:PORT", requires_all = ["kv_cache", "kv_peer", "kv_group_key"])]
    pub kv_group: Option<std::net::SocketAddr>,
    /// Another member's --kv-group address (repeatable).
    #[arg(long, value_name = "IP:PORT", requires = "kv_group")]
    pub kv_peer: Vec<std::net::SocketAddr>,
    /// File with the secret all members share. It is created if it does not exist; copy it to the others.
    #[arg(long, value_name = "FILE", requires = "kv_group")]
    pub kv_group_key: Option<PathBuf>,
    /// Keep running streams at this many milliseconds per token while prompts are processed; requests with
    /// `service_tier: "batch"` then use only what is left. Takes effect with --ttft-target-ms or alone.
    #[arg(long)]
    pub itl_target_ms: Option<f64>,
    /// Time to first token meant for interactive requests; batch requests that waited ten times this are served as
    /// interactive ones.
    #[arg(long)]
    pub ttft_target_ms: Option<f64>,
}

impl ServingOpts {
    fn slo(&self) -> Result<Option<ws_runtime::batch::Slo>> {
        for (n, v) in [
            ("--itl-target-ms", self.itl_target_ms),
            ("--ttft-target-ms", self.ttft_target_ms),
        ] {
            if v.is_some_and(|x| !x.is_finite() || x <= 0.0) {
                return Err(err(format!("{n} must be a positive number")));
            }
        }
        if self.itl_target_ms.is_none() && self.ttft_target_ms.is_none() {
            return Ok(None);
        }
        Ok(Some(ws_runtime::batch::Slo {
            itl_s: self.itl_target_ms.unwrap_or(100.0) / 1e3,
            ttft_s: self.ttft_target_ms.unwrap_or(1000.0) / 1e3,
        }))
    }

    fn several(&self) -> bool {
        !self.also.is_empty()
            || !self.adapter_as.is_empty()
            || self.cascade.is_some()
            || self.workflow.is_some()
    }
}

/// Joins the machines that share their context, when asked to.
fn workgroup(
    a: &ServeArgs,
    provider: &WeightProvider,
) -> Result<Option<Arc<ws_runtime::workgroup::Group>>> {
    let (Some(listen), Some(key)) = (a.serving.kv_group, &a.serving.kv_group_key) else {
        return Ok(None);
    };
    if a.serving.several() {
        return Err(err("--kv-group works with one served model"));
    }
    if a.serving.kv_cache == 0 {
        return Err(err(
            "--kv-group shares the context --kv-cache keeps; give that a size",
        ));
    }
    if a.load.adapter.is_some() {
        return Err(err("--kv-group does not go with --adapter"));
    }
    // whatever changes the numbers in a block must be the same on every member
    let how = format!(
        "{} {:?} {:?} {:?}",
        provider.manifest().root_id()?,
        a.load.quantize,
        upgrade_format()?,
        FFN_DROP.get(),
    );
    let (secret, new) = ws_runtime::workgroup::key_file(key)?;
    if new {
        eprintln!(
            "note: made a new workgroup key in {}; the other members need the same file",
            key.display()
        );
    }
    let g = ws_runtime::workgroup::Group::start(ws_runtime::workgroup::GroupConfig {
        listen,
        peers: a.serving.kv_peer.clone(),
        key: secret,
        identity: ws_core::ObjectId::of(how.as_bytes()),
    })?;
    println!(
        "workgroup   sharing context at {} with {} others",
        g.local_addr(),
        a.serving.kv_peer.len()
    );
    Ok(Some(g))
}

pub async fn serve(
    store: &ws_store::ObjectStore,
    provider: &WeightProvider,
    reference: &str,
    a: ServeArgs,
) -> Result<()> {
    let kv = parse_kv(&a.kv)?;
    let slo = a.serving.slo()?;
    let listener = tokio::net::TcpListener::bind(&a.addr).await?;
    let addr = listener.local_addr()?;
    if ws_runtime::speech::is_speech(provider) {
        return serve_speech(store, provider, reference, a, listener).await;
    }
    if ws_runtime::loader::is_mamba(provider) || ws_runtime::encoder::is_encoder(provider) {
        return serve_other(store, provider, reference, a, listener).await;
    }
    let loaded = load(provider, &a.load).await?;
    let kv = kv.resolve(&loaded)?;
    let (model, tokenizer) = (loaded.model.clone(), loaded.tokenizer()?);
    let draft = build_draft(provider, &a, &loaded).await?;
    let group = workgroup(&a, provider)?;
    let vision = vision(provider, &a.load, loaded.cfg.dim).await?;
    if vision.is_some() {
        println!("pictures    accepted in chat messages, as data: URLs");
    }
    let cfg = ws_runtime::server::ServerConfig {
        group,
        vision,
        compact: a.serving.compact_context,
        draft,
        model_name: a.name.clone().unwrap_or_else(|| reference.to_string()),
        max_concurrent: a.max_concurrent,
        kv,
        api_key: a.api_key.clone(),
        speculative: a.speculative,
        lookahead: a.lookahead.clone(),
        kv_cache_bytes: a.serving.kv_cache,
        kv_cache_disk: (a.serving.kv_cache_disk > 0)
            .then(|| (store.root().join("kv"), a.serving.kv_cache_disk)),
        slo,
        ..Default::default()
    };
    if (cfg.kv_cache_bytes > 0 || cfg.slo.is_some()) && cfg.uses_speculation() {
        eprintln!(
            "note: --kv-cache and the latency targets belong to the batching engine; with speculative decoding they have no effect"
        );
    }
    if cfg.api_key.is_none() && !addr.ip().is_loopback() {
        eprintln!(
            "warning: listening on a non-loopback address without --api-key; anyone who can reach it can use the model"
        );
    }
    let listening = || {
        println!(
            "listening   http://{addr}  (POST /v1/chat/completions, /v1/completions, /v1/embeddings, and Ollama's /api/chat, /api/generate, /api/embed; GET /v1/models, /health, /metrics)"
        )
    };
    let name = cfg.model_name.clone();
    let server = ws_runtime::server::Server::new(model, tokenizer, cfg.clone());
    if !a.serving.several() {
        let watched = server.clone();
        let _mark = ws_store::activity::InferenceMark::while_busy(store.root(), move || {
            watched.in_flight() > 0
        });
        listening();
        ws_runtime::server::serve(listener, server, shutdown_signal()).await;
    } else {
        let first = provider.manifest().total_size();
        let fleet = fleet(store, provider, name, first, server, cfg, &a)?;
        let watched = fleet.clone();
        let _mark = ws_store::activity::InferenceMark::while_busy(store.root(), move || {
            watched.in_flight() > 0
        });
        fleet.prepare().await.map_err(err)?;
        listening();
        ws_runtime::fleet::serve(listener, fleet, shutdown_signal()).await;
    }
    println!("stopped");
    Ok(())
}

fn load_options(a: &LoadArgs) -> Result<LoadOptions> {
    let quantize = match a.quantize.as_deref() {
        None | Some("none") => None,
        Some(s) => Some(
            Format::parse(s).ok_or_else(|| err(format!("unknown quantization format '{s}'")))?,
        ),
    };
    Ok(LoadOptions {
        prepack: false,
        quantize,
        threads: a
            .threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        adapter: None,
    })
}

/// Serves a Whisper model.
async fn serve_speech(
    store: &ws_store::ObjectStore,
    provider: &WeightProvider,
    reference: &str,
    a: ServeArgs,
    listener: tokio::net::TcpListener,
) -> Result<()> {
    use ws_runtime::speech_server::{SpeechServer, SpeechServerConfig, serve};
    let addr = listener.local_addr()?;
    if a.api_key.is_none() && !addr.ip().is_loopback() {
        eprintln!(
            "warning: listening on a non-loopback address without --api-key; anyone who can reach it can use the model"
        );
    }
    let model = ws_runtime::speech::load_speech(provider, &load_options(&a.load)?)
        .await
        .map_err(err)?;
    let server = SpeechServer::new(
        Arc::new(model),
        SpeechServerConfig {
            model_name: a.name.clone().unwrap_or_else(|| reference.to_string()),
            api_key: a.api_key.clone(),
            ..Default::default()
        },
    );
    let watched = server.clone();
    let _mark = ws_store::activity::InferenceMark::while_busy(store.root(), move || {
        watched.in_flight() > 0
    });
    println!(
        "listening   http://{addr}  (POST /v1/audio/transcriptions, /v1/audio/translations; GET /v1/models, /health)"
    );
    serve(listener, server, shutdown_signal()).await;
    println!("stopped");
    Ok(())
}

/// Serves a recurrent model or a text encoder.
async fn serve_other(
    store: &ws_store::ObjectStore,
    provider: &WeightProvider,
    reference: &str,
    a: ServeArgs,
    listener: tokio::net::TcpListener,
) -> Result<()> {
    use ws_runtime::server::Server;
    if a.serving.several() {
        return Err(err(
            "--also, --adapter-as and --cascade need an attention model as the first one",
        ));
    }
    let cfg = ws_runtime::server::ServerConfig {
        model_name: a.name.clone().unwrap_or_else(|| reference.to_string()),
        max_concurrent: a.max_concurrent,
        api_key: a.api_key.clone(),
        ..Default::default()
    };
    let addr = listener.local_addr()?;
    if cfg.api_key.is_none() && !addr.ip().is_loopback() {
        eprintln!(
            "warning: listening on a non-loopback address without --api-key; anyone who can reach it can use the model"
        );
    }
    let (server, what) = if ws_runtime::loader::is_mamba(provider) {
        let m = Arc::new(mamba_load(provider, &a.load).await?);
        let t = Arc::new(hf_tokenizer(provider, a.load.tokenizer.as_ref()).await?);
        (
            Server::recurrent(m, t, cfg),
            "/v1/chat/completions, /v1/completions",
        )
    } else {
        let (m, t) = load_encoder(provider, &a.load).await?;
        (Server::encoder(m, t, cfg), "/v1/embeddings")
    };
    let watched = server.clone();
    let _mark = ws_store::activity::InferenceMark::while_busy(store.root(), move || {
        watched.in_flight() > 0
    });
    println!("listening   http://{addr}  (POST {what}; GET /v1/models, /health, /metrics)");
    ws_runtime::server::serve(listener, server, shutdown_signal()).await;
    println!("stopped");
    Ok(())
}

/// The set of models `serve` was asked for. The first is already loaded; the rest load on demand.
fn fleet(
    store: &ws_store::ObjectStore,
    provider: &WeightProvider,
    first: String,
    first_bytes: u64,
    server: Arc<ws_runtime::server::Server>,
    base_cfg: ws_runtime::server::ServerConfig,
    a: &ServeArgs,
) -> Result<Arc<ws_runtime::fleet::Fleet>> {
    use ws_runtime::fleet::{CascadeConfig, Fleet, FleetConfig, Spec};
    let scheme = detect_scheme(provider.manifest()).ok_or_else(|| err("unknown tensor names"))?;
    let base_root = provider.manifest().root_id()?;
    // the first model is loaded before the server listens; handing it over once keeps it from loading twice, and a
    // later reload goes through the store
    let ready = std::sync::Mutex::new(Some(server));
    let reload = {
        let (store, load, mut cfg) = (store.clone(), a.load.like(), base_cfg.clone());
        cfg.draft = base_cfg.draft.clone();
        move || (store.clone(), base_root, load.like(), cfg.clone())
    };
    let mut specs = vec![Spec {
        name: first.clone(),
        bytes: first_bytes,
        adapter: None,
        load: Arc::new(move |_| {
            if let Some(s) = ready.lock().unwrap_or_else(|p| p.into_inner()).take() {
                return Box::pin(async move { Ok(s) });
            }
            let (store, root, load, cfg) = reload();
            Box::pin(async move { open_server(&store, &root, &load, cfg).await })
        }),
    }];
    for (name, reference) in &a.serving.also {
        let root = store.resolve(reference)?;
        let bytes = store.load_envelope(&root)?.manifest.total_size();
        let mut cfg = base_cfg.clone();
        cfg.model_name = name.clone();
        cfg.draft = None; // a draft head belongs to the model it was trained for
        let (store, load) = (store.clone(), a.load.like());
        specs.push(Spec {
            name: name.clone(),
            bytes,
            adapter: None,
            load: Arc::new(move |_| {
                let (store, load, cfg) = (store.clone(), load.like(), cfg.clone());
                Box::pin(async move { open_server(&store, &root, &load, cfg).await })
            }),
        });
    }
    for (name, reference) in &a.serving.adapter_as {
        let root = store.resolve(reference)?;
        let bytes = store.load_envelope(&root)?.manifest.total_size();
        let (store, n) = (store.clone(), name.clone());
        specs.push(Spec {
            name: name.clone(),
            bytes,
            adapter: Some((
                first.clone(),
                ws_workflow::adapters::Adapter {
                    id: name.clone(),
                    base: base_root,
                    rank: 1,
                    target_modules: Default::default(),
                    bytes,
                },
            )),
            load: Arc::new(move |base| {
                let (store, n) = (store.clone(), n.clone());
                Box::pin(async move {
                    let base = base.ok_or("the base model is not loaded")?;
                    let p = WeightProvider::open_local(&store, &root, Default::default())
                        .map_err(|e| e.to_string())?;
                    let ad = ws_runtime::loader::load_adapter(&p)
                        .await
                        .map_err(|e| e.to_string())?;
                    base.variant(&n, |m| ws_runtime::loader::adapt(m, scheme, &ad))
                        .map_err(|e| e.to_string())
                })
            }),
        });
    }
    let cascade = match &a.serving.cascade {
        None => None,
        Some(c) => {
            let (small, large) = c
                .split_once(',')
                .ok_or_else(|| err("--cascade takes SMALL,LARGE"))?;
            Some(CascadeConfig {
                name: "auto".into(),
                small: small.trim().into(),
                large: large.trim().into(),
                threshold: a.serving.cascade_threshold,
                target_quality: 0.95,
                check_every: a.serving.cascade_check,
            })
        }
    };
    let memory = a.serving.model_memory.unwrap_or_else(|| {
        // what is free now, plus the first model, which is already in memory
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|t| ws_infer::hardware::parse_meminfo(&t))
            .map_or(u64::MAX, |(_, free)| free / 10 * 8 + first_bytes)
    });
    println!(
        "models      {} (within {:.1} GiB, loaded on demand){}",
        specs
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        memory as f64 / (1u64 << 30) as f64,
        if cascade.is_some() {
            ", and the cascade 'auto'"
        } else {
            ""
        }
    );
    let workflow = match &a.serving.workflow {
        None => None,
        Some(f) => {
            let w = ws_workflow::graph::Workflow::parse(&std::fs::read_to_string(f)?)
                .map_err(|e| err(format!("{}: {e}", f.display())))?;
            // as the fleet assumes before it has measured: a disk of 1 GB/s
            let wait = w.waiting(memory, |m| {
                let b = specs.iter().find(|s| s.name == m).map_or(0, |s| s.bytes);
                (b, b as f64 / 1e9)
            });
            println!(
                "workflow    {} steps; about {:.1} s of loading in a first run, {:.1} s with the next model prepared",
                w.steps.len(),
                wait.on_demand,
                wait.prepared
            );
            Some(w)
        }
    };
    Fleet::new(
        specs,
        FleetConfig {
            memory,
            api_key: a.api_key.clone(),
            prewarm: !a.serving.no_prewarm,
            cascade,
            workflow,
            ..Default::default()
        },
    )
    .map_err(err)
}

async fn open_server(
    store: &ws_store::ObjectStore,
    root: &ws_core::ObjectId,
    load_args: &LoadArgs,
    cfg: ws_runtime::server::ServerConfig,
) -> std::result::Result<Arc<ws_runtime::server::Server>, String> {
    let p =
        WeightProvider::open_local(store, root, Default::default()).map_err(|e| e.to_string())?;
    let loaded = load(&p, load_args).await.map_err(|e| e.to_string())?;
    let tok = loaded.tokenizer().map_err(|e| e.to_string())?;
    Ok(ws_runtime::server::Server::new(
        loaded.model.clone(),
        tok,
        cfg,
    ))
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
    /// What answers: an attention model with its cache, or a recurrent one with its state.
    enum Brain {
        Attention(Box<Engine>),
        Recurrent {
            model: Arc<ws_runtime::mamba::MambaModel>,
            session: ws_runtime::mamba::Session,
            /// Prompt tokens, reused ones, generated ones.
            stats: [usize; 3],
        },
    }
    let kv = parse_kv(&a.kv)?;
    let (mut brain, tok) = if ws_runtime::loader::is_mamba(provider) {
        let model = Arc::new(mamba_load(provider, &a.load).await?);
        let brain = Brain::Recurrent {
            session: ws_runtime::mamba::Session::new(&model),
            model,
            stats: [0; 3],
        };
        let tok = hf_tokenizer(provider, a.load.tokenizer.as_ref()).await?;
        (brain, Arc::new(tok))
    } else {
        let loaded = load(provider, &a.load).await?;
        let kv = kv.resolve(&loaded)?;
        let engine = Engine::new(loaded.model.clone(), kv);
        (Brain::Attention(Box::new(engine)), loaded.tokenizer()?)
    };
    let template = ChatTemplate::detect(&tok);
    eprintln!("chat        {template:?} format; /reset starts over, /exit (or end of input) quits");
    tokio::task::spawn_blocking(move || -> Result<()> {
        use std::io::{BufRead, Write};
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
            let mut show = |t| {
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
                };
            let reply = match &mut brain {
                Brain::Attention(e) => {
                    e.generate_streaming(&prompt, &params, &mut sampler, &mut show)
                }
                Brain::Recurrent {
                    model,
                    session,
                    stats,
                } => session
                    .generate(
                        model,
                        &prompt,
                        params.max_new,
                        &params.stop,
                        &mut sampler,
                        &mut show,
                    )
                    .map(|(out, reused)| {
                        stats[0] += prompt.len();
                        stats[1] += reused;
                        stats[2] += out.len();
                        out
                    }),
            }
            .map_err(err)?;
            println!();
            let text: Vec<u32> = reply
                .into_iter()
                .filter(|t| !params.stop.contains(t))
                .collect();
            history.push(("assistant".into(), tok.decode(&text)));
        }
        let [prompt, reused, generated] = match &brain {
            Brain::Attention(e) => [
                e.stats.prompt_tokens,
                e.stats.reused_prefix,
                e.stats.generated,
            ],
            Brain::Recurrent { stats, .. } => *stats,
        };
        eprintln!(
            "---\n{prompt} prompt tokens ({reused} reused from earlier turns), {generated} generated"
        );
        Ok(())
    })
    .await
    .map_err(err)?
}

pub struct CheckArgs {
    pub tokens: Vec<u32>,
    /// Pictures that take the place of the model's image tokens, in order.
    pub images: Vec<PathBuf>,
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
        let mut tokens = tokens;
        let mut pictures = Vec::new();
        if !a.images.is_empty() {
            let (v, rows) = look(provider, &a.load, &model, &a.images).await?;
            let mut next = rows.iter();
            tokens = tokens
                .iter()
                .flat_map(|t| match (*t == v.cfg.image_token).then(|| next.next()) {
                    Some(Some(r)) => r.tokens().collect(),
                    _ => vec![*t],
                })
                .collect();
            pictures = rows;
        }
        tokio::task::spawn_blocking(move || {
            let _pictures = pictures;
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
