//! The matched benchmark matrix (Review §18, §38, §58, §80; Roadmap Part X).
//!
//! Arms, per engine X that is installed:
//!
//! | arm | what it measures |
//! |---|---|
//! | `X/standalone` | X reading the user's own file: the baseline every other arm is judged against |
//! | `X/ws-export` | X fed by WeightSwarm after a verified materialisation (cost reported separately) |
//! | `X/ws-mount` | X fed by WeightSwarm through the FUSE view, unmodified, bytes verified on demand |
//! | `X/ws-optimized` | X plus the acceleration WeightSwarm's planner chose for this machine (if any) |
//!
//! and for WeightSwarm's own engine: `weightswarm/baseline` (every optimisation off), `weightswarm/default`,
//! `weightswarm/planned` (the planner's choice) and, with `ablation`, one arm per single feature (§18.4).
//!
//! Every arm runs the same workloads with the same prompts, greedy sampling and thread count; arms are
//! interleaved in a seeded random order per repetition so drift hits all of them; results are compared
//! with paired bootstrap intervals and a practical-significance margin (ws-telemetry), and outputs are
//! compared with the reference arm for quality.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use ws_telemetry::stats::{Rng, compare_paired, quantile_sorted, summarize};

use crate::client::{self, Request, Response};
use crate::engine::{self, EngineSpec, Format};
use crate::procs::{Managed, free_port};
use crate::provision::{self, Provision, Provisioned, WsCtx};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelSpec {
    pub name: String,
    /// A GGUF file, for GGUF engines.
    pub file: Option<PathBuf>,
    /// A Hugging Face style directory, for safetensors engines.
    pub dir: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Short prompt, many tokens: decode throughput and inter-token latency.
    Decode,
    /// Long prompt, one token: prefill throughput (every prompt starts with a unique nonce so no prefix cache can answer).
    Prefill,
    /// The same long prompt twice: the second TTFT shows what prefix reuse saves.
    PrefixReuse,
    /// `concurrency` simultaneous requests: aggregate throughput and tail latency.
    Concurrent,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Workload {
    pub id: String,
    pub kind: Kind,
    /// Words of filler in the long prompts (about 1.3 tokens per word).
    pub prompt_words: usize,
    pub max_new: u32,
    pub concurrency: u32,
}

pub fn default_workloads(concurrency: u32) -> Vec<Workload> {
    vec![
        Workload {
            id: "decode".into(),
            kind: Kind::Decode,
            prompt_words: 0,
            max_new: 64,
            concurrency: 1,
        },
        Workload {
            id: "prefill".into(),
            kind: Kind::Prefill,
            prompt_words: 380,
            max_new: 2,
            concurrency: 1,
        },
        Workload {
            id: "prefix-reuse".into(),
            kind: Kind::PrefixReuse,
            prompt_words: 380,
            max_new: 2,
            concurrency: 1,
        },
        Workload {
            id: "concurrent".into(),
            kind: Kind::Concurrent,
            prompt_words: 0,
            max_new: 32,
            concurrency,
        },
    ]
}

/// What a native-engine arm switches on, as `weightswarm serve` flags.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeVariant {
    pub id: String,
    pub flags: Vec<String>,
}

pub fn native_variants(ablation: bool, planned: Vec<String>) -> Vec<NativeVariant> {
    let v = |id: &str, f: &[&str]| NativeVariant {
        id: id.into(),
        flags: f.iter().map(|s| s.to_string()).collect(),
    };
    let mut out = vec![
        v("baseline", &["--float-act"]),
        v("default", &[]),
        NativeVariant {
            id: "planned".into(),
            flags: planned,
        },
    ];
    if ablation {
        out.push(v("abl-ngram-spec", &["--float-act", "--speculative", "4"]));
        out.push(v("abl-lookahead", &["--float-act", "--lookahead"]));
        out.push(v("abl-kv-q8", &["--float-act", "--kv", "q8_0"]));
        out.push(v("abl-int8-act", &["--int8-act"]));
    }
    out
}

/// Turns `weightswarm plan --json` into the `serve` flags the planner's choice corresponds to. Returns the
/// flags and a one-line description of what the planner chose (recorded in the report).
pub fn planned_flags(plan: &serde_json::Value) -> (Vec<String>, String) {
    let c = &plan["chosen"];
    let method = c["speculation"].as_str().unwrap_or("");
    let gamma = c["gamma"].as_u64().unwrap_or(0);
    let m = method.to_ascii_lowercase();
    let flags: Vec<String> = if m.contains("lookahead") {
        vec!["--lookahead".into()]
    } else if (m.contains("ngram") || m.contains("lookup") || m.contains("n-gram")) && gamma > 0 {
        vec!["--speculative".into(), gamma.to_string()]
    } else {
        vec![]
    };
    let desc = format!(
        "variant {}, backend {}, placement {}, speculation {} (gamma {})",
        c["variant"].as_str().unwrap_or("?"),
        c["backend"].as_str().unwrap_or("?"),
        c["placement"].as_str().unwrap_or("?"),
        if method.is_empty() { "none" } else { method },
        gamma
    );
    (flags, desc)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Arm {
    pub id: String,
    pub engine: String,
    pub provision: Provision,
    /// Adds the engine's `optimized_argv` (external engines) or the variant's flags (native).
    pub optimized: bool,
    pub native_flags: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub model: ModelSpec,
    pub ws_bin: String,
    pub home: PathBuf,
    pub engines: Vec<EngineSpec>,
    pub arms: Vec<Arm>,
    pub workloads: Vec<Workload>,
    pub reps: usize,
    pub threads: usize,
    pub ctx: usize,
    pub seed: u64,
    pub out_dir: PathBuf,
    /// Drop the OS page cache before each launch (needs root); recorded in the report either way.
    pub drop_caches: bool,
    pub readahead_mib: u64,
    /// Explicit reference arm for the global comparison; default is the first `*/standalone` arm.
    pub reference: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Sample {
    pub rep: usize,
    pub arm: String,
    pub workload: String,
    pub metrics: BTreeMap<String, f64>,
    pub ok: bool,
    pub error: String,
    /// The decode workload's text, for the quality comparison.
    pub text: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Launch {
    pub rep: usize,
    pub arm: String,
    pub ok: bool,
    pub error: String,
    pub argv: Vec<String>,
    pub engine_version: String,
    pub metrics: BTreeMap<String, f64>,
    pub notes: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Skipped {
    pub arm: String,
    pub reason: String,
}

/// Which direction is better for a metric.
pub fn higher_is_better(metric: &str) -> bool {
    metric.ends_with("_tps") || metric.ends_with("tokens_per_s")
}

const FILLER: &str = "The quick brown fox jumps over the lazy dog near the old stone bridge while the river runs quietly below. ";
pub const DECODE_PROMPT: &str = "The capital of France is";

pub fn long_prompt(words: usize, nonce: Option<u64>) -> String {
    let per = FILLER.split_whitespace().count();
    let mut s = String::new();
    if let Some(n) = nonce {
        // a unique first token run defeats any prefix cache, so the prompt costs real prefill work
        s.push_str(&format!("[run {n:016x}] "));
    }
    for _ in 0..words.div_ceil(per) {
        s.push_str(FILLER);
    }
    s
}

fn percentile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    quantile_sorted(v, q)
}

/// Per-request metrics shared by every workload.
fn response_metrics(r: &Response, m: &mut BTreeMap<String, f64>) {
    m.insert("ttft_s".into(), r.ttft_s);
    m.insert("e2e_s".into(), r.total_s);
    m.insert("completion_tokens".into(), r.completion_tokens as f64);
    if let Some(p) = r.prompt_tokens {
        m.insert("prompt_tokens".into(), p as f64);
    }
    if let Some(t) = r.prefill_tps() {
        m.insert("prefill_tps".into(), t);
    }
    if let Some(t) = r.decode_tps() {
        m.insert("decode_tps".into(), t);
    }
    if !r.itl_s.is_empty() {
        let mut g = r.itl_s.clone();
        m.insert("itl_p50_ms".into(), percentile(&mut g, 0.5) * 1e3);
        m.insert("itl_p95_ms".into(), percentile(&mut g, 0.95) * 1e3);
        m.insert("itl_p99_ms".into(), percentile(&mut g, 0.99) * 1e3);
    }
}

struct Runner<'a> {
    cfg: &'a Config,
    port: u16,
    spec: &'a EngineSpec,
    served: String,
    nonce: u64,
}

impl Runner<'_> {
    fn request(&mut self, prompt: String, max_new: u32, extra: bool) -> Request {
        let mut extra_map = serde_json::Map::new();
        if extra {
            extra_map = self.spec.request_extra.clone();
        }
        Request {
            base_url: format!("http://127.0.0.1:{}", self.port),
            api: self.spec.api,
            model: self.served.clone(),
            prompt,
            max_tokens: max_new,
            seed: self.cfg.seed,
            api_key: None,
            extra: extra_map,
            timeout: Duration::from_secs(900),
        }
    }

    fn fresh(&mut self) -> u64 {
        self.nonce = self
            .nonce
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.nonce
    }

    fn workload(&mut self, w: &Workload) -> Result<(BTreeMap<String, f64>, String), String> {
        let mut m = BTreeMap::new();
        match w.kind {
            Kind::Decode => {
                let r = client::run(&self.request(DECODE_PROMPT.into(), w.max_new, true))?;
                response_metrics(&r, &mut m);
                Ok((m, r.text))
            }
            Kind::Prefill => {
                let n = self.fresh();
                let r = client::run(&self.request(
                    long_prompt(w.prompt_words, Some(n)),
                    w.max_new,
                    true,
                ))?;
                response_metrics(&r, &mut m);
                Ok((m, String::new()))
            }
            Kind::PrefixReuse => {
                // the engine's own prefix/prompt cache is allowed to work here: that is the thing measured
                let n = self.fresh();
                let prompt = long_prompt(w.prompt_words, Some(n));
                let first = client::run(&self.request(prompt.clone(), w.max_new, false))?;
                let second = client::run(&self.request(prompt, w.max_new, false))?;
                m.insert("first_ttft_s".into(), first.ttft_s);
                m.insert("second_ttft_s".into(), second.ttft_s);
                m.insert("reuse_gain".into(), first.ttft_s / second.ttft_s.max(1e-9));
                Ok((m, String::new()))
            }
            Kind::Concurrent => {
                let n = w.concurrency.max(1) as usize;
                let t0 = Instant::now();
                let reqs: Vec<Request> = (0..n)
                    .map(|_| self.request(DECODE_PROMPT.into(), w.max_new, true))
                    .collect();
                let results: Vec<Result<Response, String>> = std::thread::scope(|s| {
                    let hs: Vec<_> = reqs
                        .iter()
                        .map(|r| s.spawn(move || client::run(r)))
                        .collect();
                    hs.into_iter()
                        .map(|h| {
                            h.join()
                                .unwrap_or_else(|_| Err("request thread panicked".into()))
                        })
                        .collect()
                });
                let wall = t0.elapsed().as_secs_f64();
                let mut ok = Vec::new();
                for r in results {
                    ok.push(r?);
                }
                let total: u64 = ok.iter().map(|r| r.completion_tokens).sum();
                let mut lat: Vec<f64> = ok.iter().map(|r| r.total_s).collect();
                let mut ttft: Vec<f64> = ok.iter().map(|r| r.ttft_s).collect();
                m.insert("agg_tps".into(), total as f64 / wall);
                m.insert("lat_p50_s".into(), percentile(&mut lat, 0.5));
                m.insert("lat_p95_s".into(), percentile(&mut lat, 0.95));
                m.insert("ttft_p95_s".into(), percentile(&mut ttft, 0.95));
                m.insert("completion_tokens".into(), total as f64);
                // every concurrent greedy request must produce the same text: batching must not change results
                let same = ok.iter().all(|r| r.text == ok[0].text);
                m.insert("outputs_identical".into(), if same { 1.0 } else { 0.0 });
                Ok((m, ok[0].text.clone()))
            }
        }
    }
}

fn model_ref(cfg: &Config) -> String {
    format!("{}@bench", cfg.model.name)
}

/// One launch of one arm for one repetition. Returns the launch record and the workload samples.
pub fn run_arm_once(
    cfg: &Config,
    arm: &Arm,
    rep: usize,
    work: &Path,
    ws_ref: &str,
) -> (Launch, Vec<Sample>) {
    let mut launch = Launch {
        rep,
        arm: arm.id.clone(),
        ..Default::default()
    };
    let mut samples = Vec::new();
    let Some(spec) = cfg.engines.iter().find(|e| e.name == arm.engine) else {
        launch.error = format!("no engine named {}", arm.engine);
        return (launch, samples);
    };
    let tag = format!("{}-{rep}", arm.id.replace('/', "_"));
    if cfg.drop_caches {
        launch.notes.push(format!(
            "page cache dropped: {}",
            provision::drop_page_cache()
        ));
    }
    // 1. get the model to the engine
    let entry: String = match (&spec.format, &cfg.model.file, &cfg.model.dir) {
        (Format::Gguf, Some(f), _) => f
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        _ => String::new(),
    };
    let src_path = match (&spec.format, &cfg.model.file, &cfg.model.dir) {
        (Format::Gguf, Some(f), _) => f.clone(),
        (Format::HfDir, _, Some(d)) => d.clone(),
        (Format::Gguf, None, _) => {
            launch.error = format!("{} needs a GGUF file and the model has none", spec.name);
            return (launch, samples);
        }
        (Format::HfDir, _, None) => {
            launch.error = format!(
                "{} needs a Hugging Face directory and the model has none",
                spec.name
            );
            return (launch, samples);
        }
    };
    let ctx = WsCtx {
        bin: &cfg.ws_bin,
        home: &cfg.home,
        reference: ws_ref,
        work,
        entry: &entry,
        tag: &tag,
    };
    let prov: Provisioned = if spec.native {
        Provisioned::direct(src_path.clone())
    } else {
        let p = match arm.provision {
            Provision::Direct => Ok(Provisioned::direct(src_path.clone())),
            Provision::Export => provision::export(&ctx),
            Provision::Mount => provision::mount(&ctx, cfg.readahead_mib),
        };
        match p {
            Ok(p) => p,
            Err(e) => {
                launch.error = e;
                return (launch, samples);
            }
        }
    };
    launch.notes.extend(prov.notes.iter().cloned());
    launch.metrics.insert("prepare_s".into(), prov.prepare_s);

    // 2. launch
    let port = free_port();
    let parallel = cfg
        .workloads
        .iter()
        .map(|w| w.concurrency)
        .max()
        .unwrap_or(1)
        .max(1);
    let served = cfg.model.name.clone();
    let mut vars: BTreeMap<&str, String> = BTreeMap::new();
    let model_path = prov.path.display().to_string();
    vars.insert("model", model_path.clone());
    vars.insert("model_dir", model_path);
    vars.insert("port", port.to_string());
    vars.insert("host", "127.0.0.1".into());
    vars.insert("threads", cfg.threads.to_string());
    vars.insert("ctx", cfg.ctx.to_string());
    vars.insert("ctx_total", (cfg.ctx * parallel as usize).to_string());
    vars.insert("parallel", parallel.to_string());
    vars.insert("served_name", served.clone());
    vars.insert("ws", cfg.ws_bin.clone());
    vars.insert("ws_ref", ws_ref.to_string());
    vars.insert("home", cfg.home.display().to_string());
    let mut argv = engine::expand(&spec.argv, &vars);
    if spec.native {
        argv.extend(arm.native_flags.iter().cloned());
    } else if arm.optimized {
        argv.extend(engine::expand(&spec.optimized_argv, &vars));
    }
    launch.argv = argv.clone();
    launch.engine_version = engine::version_of(spec, &vars);
    let mut proc = match Managed::spawn(&argv, &spec.env, &work.join(format!("{tag}.log"))) {
        Ok(p) => p,
        Err(e) => {
            launch.error = format!("cannot start {}: {e}", argv[0]);
            prov.release();
            return (launch, samples);
        }
    };
    let url = format!("http://127.0.0.1:{port}{}", spec.ready_path);
    let ready = proc.wait_ready(Duration::from_secs(spec.ready_timeout_s), || {
        client::healthy(&url)
    });
    let ready_s = match ready {
        Ok(d) => d.as_secs_f64(),
        Err(e) => {
            launch.error = e;
            proc.stop();
            prov.release();
            return (launch, samples);
        }
    };
    launch.metrics.insert("ready_s".into(), ready_s);

    // 3. the first request after launch: this is what a user waits for when they start the engine (cold TTFT)
    let mut runner = Runner {
        cfg,
        port,
        spec,
        served,
        nonce: cfg.seed ^ (rep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
    };
    let cold = client::run(&runner.request(DECODE_PROMPT.into(), 8, true));
    match cold {
        Ok(r) => {
            launch.metrics.insert("cold_ttft_s".into(), r.ttft_s);
            // what a user waits for from "give me this model" to the first token: materialise/mount + start + first token
            launch.metrics.insert(
                "cold_start_total_s".into(),
                prov.prepare_s + ready_s + r.ttft_s,
            );
        }
        Err(e) => {
            launch.error = format!("first request failed: {e}");
            proc.stop();
            prov.release();
            return (launch, samples);
        }
    }
    // one more unrecorded request settles allocators and caches that the first one filled
    let _ = client::run(&runner.request(DECODE_PROMPT.into(), 8, true));

    let energy = ws_infer::energy::EnergyMeter::system();
    for w in &cfg.workloads {
        let mut s = Sample {
            rep,
            arm: arm.id.clone(),
            workload: w.id.clone(),
            ..Default::default()
        };
        let before = energy.read();
        match runner.workload(w) {
            Ok((m, text)) => {
                s.metrics = m;
                // the whole CPU package, so compare arms, not absolute values; GPUs are not included
                if let (true, Some(a), Some(b)) = (energy.available(), &before, energy.read()) {
                    s.metrics
                        .insert("cpu_package_joules".into(), energy.joules_between(a, &b));
                }
                s.text = text;
                s.ok = true;
            }
            Err(e) => s.error = e,
        }
        samples.push(s);
    }
    let usage = proc.stop();
    launch.metrics.insert(
        "peak_rss_mb".into(),
        usage.peak_rss_bytes as f64 / 1048576.0,
    );
    launch.metrics.insert("cpu_s".into(), usage.cpu_s);
    prov.release();
    launch.ok = true;
    (launch, samples)
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Results {
    pub config: Option<Config>,
    pub launches: Vec<Launch>,
    pub samples: Vec<Sample>,
    pub skipped: Vec<Skipped>,
    pub started_unix: u64,
    pub page_cache_dropped: bool,
}

/// Decides which arms can run on this machine and records why the others cannot.
pub fn filter_runnable(cfg: &Config) -> (Vec<Arm>, Vec<Skipped>) {
    let mut ok = Vec::new();
    let mut skipped = Vec::new();
    for a in &cfg.arms {
        let Some(e) = cfg.engines.iter().find(|e| e.name == a.engine) else {
            skipped.push(Skipped {
                arm: a.id.clone(),
                reason: format!("unknown engine {}", a.engine),
            });
            continue;
        };
        let miss = engine::missing_requirements(e, &cfg.ws_bin);
        if !miss.is_empty() {
            skipped.push(Skipped {
                arm: a.id.clone(),
                reason: format!("not installed: {}", miss.join(", ")),
            });
            continue;
        }
        let have_model = match e.format {
            Format::Gguf => cfg.model.file.is_some(),
            Format::HfDir => cfg.model.dir.is_some(),
        };
        if !have_model {
            skipped.push(Skipped {
                arm: a.id.clone(),
                reason: format!("{} needs {:?} and none was given", e.name, e.format),
            });
            continue;
        }
        if a.provision == Provision::Mount && !std::path::Path::new("/dev/fuse").exists() {
            skipped.push(Skipped {
                arm: a.id.clone(),
                reason: "FUSE unavailable (/dev/fuse missing)".into(),
            });
            continue;
        }
        if a.optimized && !e.native && e.optimized_argv.is_empty() {
            skipped.push(Skipped {
                arm: a.id.clone(),
                reason: "this engine has no native acceleration flags configured".into(),
            });
            continue;
        }
        ok.push(a.clone());
    }
    (ok, skipped)
}

/// Runs the whole matrix. `progress` receives one line per launch.
pub fn run(cfg: &Config, mut progress: impl FnMut(&str)) -> Result<Results, String> {
    std::fs::create_dir_all(&cfg.out_dir).map_err(|e| e.to_string())?;
    let work = cfg.out_dir.join("work");
    std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    let (arms, skipped) = filter_runnable(cfg);
    if arms.is_empty() {
        return Err(format!(
            "no arm can run on this machine: {}",
            skipped
                .iter()
                .map(|s| format!("{} ({})", s.arm, s.reason))
                .collect::<Vec<_>>()
                .join("; ")
        ));
    }
    // register the model with WeightSwarm once; the import is setup, not a measured step
    let path = cfg
        .model
        .file
        .as_ref()
        .or(cfg.model.dir.as_ref())
        .ok_or("the model has neither a file nor a directory")?;
    provision::ensure_imported(&cfg.ws_bin, &cfg.home, path, &cfg.model.name, "bench")?;
    let ws_ref = model_ref(cfg);
    let mut res = Results {
        config: Some(cfg.clone()),
        skipped,
        started_unix: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        page_cache_dropped: cfg.drop_caches && provision::drop_page_cache(),
        ..Default::default()
    };
    let mut rng = Rng::new(cfg.seed);
    for rep in 0..cfg.reps {
        let mut order: Vec<usize> = (0..arms.len()).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
        for i in order {
            let arm = &arms[i];
            progress(&format!("rep {}/{}  {}", rep + 1, cfg.reps, arm.id));
            let (l, s) = run_arm_once(cfg, arm, rep, &work, &ws_ref);
            if !l.ok {
                progress(&format!(
                    "  failed: {}",
                    l.error.lines().next().unwrap_or("")
                ));
            }
            res.launches.push(l);
            res.samples.extend(s);
        }
    }
    Ok(res)
}

/// Default arms for the engines that are installed: standalone / ws-export / ws-mount / ws-optimized per external
/// engine, plus the native variants.
pub fn default_arms(
    engines: &[EngineSpec],
    native: &[NativeVariant],
    include_mount: bool,
) -> Vec<Arm> {
    let mut arms = Vec::new();
    for e in engines {
        if e.native {
            for v in native {
                arms.push(Arm {
                    id: format!("{}/{}", e.name, v.id),
                    engine: e.name.clone(),
                    provision: Provision::Direct,
                    optimized: v.id == "planned",
                    native_flags: v.flags.clone(),
                });
            }
            continue;
        }
        arms.push(Arm {
            id: format!("{}/standalone", e.name),
            engine: e.name.clone(),
            provision: Provision::Direct,
            optimized: false,
            native_flags: vec![],
        });
        arms.push(Arm {
            id: format!("{}/ws-export", e.name),
            engine: e.name.clone(),
            provision: Provision::Export,
            optimized: false,
            native_flags: vec![],
        });
        if include_mount {
            arms.push(Arm {
                id: format!("{}/ws-mount", e.name),
                engine: e.name.clone(),
                provision: Provision::Mount,
                optimized: false,
                native_flags: vec![],
            });
        }
        if !e.optimized_argv.is_empty() {
            arms.push(Arm {
                id: format!("{}/ws-optimized", e.name),
                engine: e.name.clone(),
                provision: Provision::Direct,
                optimized: true,
                native_flags: vec![],
            });
        }
    }
    arms
}

// ─────────────────────────────── analysis ───────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Row {
    pub arm: String,
    pub workload: String,
    pub metric: String,
    pub n: usize,
    pub median: f64,
    pub p25: f64,
    pub p75: f64,
    pub min: f64,
    pub max: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Versus {
    pub arm: String,
    pub reference: String,
    pub workload: String,
    pub metric: String,
    /// Speedup of `arm` over `reference` (> 1 is better, whichever direction the metric runs).
    pub speedup: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    /// Whole interval beyond 1 by the practical margin, in either direction.
    pub significant: bool,
    pub pairs: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Quality {
    pub arm: String,
    pub reference: String,
    pub identical: bool,
    pub common_prefix_chars: usize,
    pub chars: usize,
    /// Output of the same arm differed between repetitions (a determinism failure).
    pub unstable_across_reps: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Analysis {
    pub rows: Vec<Row>,
    pub versus_engine: Vec<Versus>,
    pub versus_global: Vec<Versus>,
    pub quality: Vec<Quality>,
}

fn series(res: &Results, arm: &str, wl: &str, metric: &str) -> BTreeMap<usize, f64> {
    if wl == "launch" {
        return res
            .launches
            .iter()
            .filter(|l| l.ok && l.arm == arm)
            .filter_map(|l| Some((l.rep, *l.metrics.get(metric)?)))
            .collect();
    }
    res.samples
        .iter()
        .filter(|s| s.ok && s.arm == arm && s.workload == wl)
        .filter_map(|s| Some((s.rep, *s.metrics.get(metric)?)))
        .filter(|(_, v)| v.is_finite())
        .collect()
}

fn versus(
    res: &Results,
    arm: &str,
    reference: &str,
    wl: &str,
    metric: &str,
    seed: u64,
) -> Option<Versus> {
    let a = series(res, arm, wl, metric);
    let r = series(res, reference, wl, metric);
    let reps: Vec<usize> = a.keys().filter(|k| r.contains_key(*k)).copied().collect();
    if reps.is_empty() {
        return None;
    }
    let base: Vec<f64> = reps.iter().map(|k| r[k]).collect();
    let cand: Vec<f64> = reps.iter().map(|k| a[k]).collect();
    let c = compare_paired(&base, &cand, seed)?;
    // candidate / baseline: for latencies, an improvement is a ratio below 1
    let (speedup, lo, hi) = if higher_is_better(metric) {
        (c.ratio, c.ci_low, c.ci_high)
    } else {
        (1.0 / c.ratio, 1.0 / c.ci_high, 1.0 / c.ci_low)
    };
    Some(Versus {
        arm: arm.into(),
        reference: reference.into(),
        workload: wl.into(),
        metric: metric.into(),
        speedup,
        ci_low: lo,
        ci_high: hi,
        significant: c.significant,
        pairs: c.pairs,
    })
}

/// The metric each workload is judged on in comparisons.
pub fn headline(wl: &str) -> &'static [&'static str] {
    match wl {
        "decode" => &["decode_tps", "ttft_s"],
        "prefill" => &["prefill_tps"],
        "prefix-reuse" => &["second_ttft_s"],
        "concurrent" => &["agg_tps", "lat_p95_s"],
        "launch" => &["cold_start_total_s", "ready_s", "peak_rss_mb"],
        _ => &[],
    }
}

pub fn analyze(res: &Results) -> Analysis {
    let mut a = Analysis::default();
    let mut arms: Vec<String> = res.launches.iter().map(|l| l.arm.clone()).collect();
    arms.sort();
    arms.dedup();
    let mut wls: Vec<String> = res.samples.iter().map(|s| s.workload.clone()).collect();
    wls.sort();
    wls.dedup();
    wls.push("launch".into());
    for arm in &arms {
        for wl in &wls {
            let mut names: Vec<String> = if wl == "launch" {
                res.launches
                    .iter()
                    .filter(|l| &l.arm == arm)
                    .flat_map(|l| l.metrics.keys().cloned())
                    .collect()
            } else {
                res.samples
                    .iter()
                    .filter(|s| &s.arm == arm && &s.workload == wl)
                    .flat_map(|s| s.metrics.keys().cloned())
                    .collect()
            };
            names.sort();
            names.dedup();
            for metric in names {
                let v: Vec<f64> = series(res, arm, wl, &metric).values().copied().collect();
                if v.is_empty() {
                    continue;
                }
                let s = summarize(&v);
                a.rows.push({
                    let mut sorted = v.clone();
                    sorted.sort_by(|a, b| a.total_cmp(b));
                    Row {
                        arm: arm.clone(),
                        workload: wl.clone(),
                        metric,
                        n: s.n,
                        median: s.p50,
                        p25: quantile_sorted(&sorted, 0.25),
                        p75: quantile_sorted(&sorted, 0.75),
                        min: s.min,
                        max: s.max,
                    }
                });
            }
        }
    }
    let seed = res.config.as_ref().map_or(1, |c| c.seed);
    let global = res
        .config
        .as_ref()
        .and_then(|c| c.reference.clone())
        .or_else(|| arms.iter().find(|a| a.ends_with("/standalone")).cloned());
    for arm in &arms {
        let engine_ref = arm.split('/').next().map(|e| format!("{e}/standalone"));
        for wl in &wls {
            for metric in headline(wl) {
                if let Some(r) = engine_ref
                    .as_ref()
                    .filter(|r| *r != arm && arms.contains(r))
                {
                    a.versus_engine
                        .extend(versus(res, arm, r, wl, metric, seed));
                }
                if let Some(g) = global.as_ref().filter(|g| *g != arm) {
                    a.versus_global
                        .extend(versus(res, arm, g, wl, metric, seed));
                }
            }
        }
    }
    // quality: compare the decode text of rep 0 of each arm with the reference arm's, and check run-to-run stability
    let text = |arm: &str, rep: usize| {
        res.samples
            .iter()
            .find(|s| s.ok && s.arm == arm && s.workload == "decode" && s.rep == rep)
            .map(|s| s.text.clone())
    };
    if let Some(g) = &global
        && let Some(rt) = text(g, 0)
    {
        for arm in &arms {
            if let Some(t) = text(arm, 0) {
                let prefix = t
                    .chars()
                    .zip(rt.chars())
                    .take_while(|(x, y)| x == y)
                    .count();
                let unstable = res
                    .samples
                    .iter()
                    .filter(|s| s.ok && &s.arm == arm && s.workload == "decode")
                    .any(|s| s.text != t);
                a.quality.push(Quality {
                    arm: arm.clone(),
                    reference: g.clone(),
                    identical: t == rt,
                    common_prefix_chars: prefix,
                    chars: rt.chars().count(),
                    unstable_across_reps: unstable,
                });
            }
        }
    }
    a
}

/// Convenience for tests and tooling: a result set built by hand.
pub fn sample(rep: usize, arm: &str, wl: &str, kv: &[(&str, f64)], text: &str) -> Sample {
    Sample {
        rep,
        arm: arm.into(),
        workload: wl.into(),
        metrics: kv.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        ok: true,
        error: String::new(),
        text: text.into(),
    }
}

pub fn launch_record(rep: usize, arm: &str, kv: &[(&str, f64)]) -> Launch {
    Launch {
        rep,
        arm: arm.into(),
        ok: true,
        metrics: kv.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_prompts_have_the_requested_size_and_a_unique_head() {
        let p = long_prompt(100, None);
        assert!(p.split_whitespace().count() >= 100 && p.split_whitespace().count() < 120);
        let a = long_prompt(50, Some(1));
        let b = long_prompt(50, Some(2));
        assert_ne!(a, b);
        assert!(a.starts_with("[run 0000000000000001] The quick"));
        assert_eq!(
            a[a.find(']').unwrap()..],
            b[b.find(']').unwrap()..],
            "only the head differs"
        );
    }

    #[test]
    fn plan_json_maps_to_serve_flags() {
        let p = |spec: serde_json::Value, g: u64| serde_json::json!({"chosen": {"variant": "v", "backend": "generic", "placement": "CpuRam", "speculation": spec, "gamma": g}});
        assert_eq!(
            planned_flags(&p(serde_json::json!("ngram"), 4)).0,
            ["--speculative", "4"]
        );
        assert_eq!(
            planned_flags(&p(serde_json::json!("prompt-lookup"), 3)).0,
            ["--speculative", "3"]
        );
        assert_eq!(
            planned_flags(&p(serde_json::json!("lookahead"), 0)).0,
            ["--lookahead"]
        );
        let (f, d) = planned_flags(&p(serde_json::Value::Null, 0));
        assert!(f.is_empty() && d.contains("speculation none"));
        assert!(
            planned_flags(&p(serde_json::json!("ngram"), 0))
                .0
                .is_empty()
        );
    }

    #[test]
    fn metric_direction_is_by_name() {
        assert!(higher_is_better("decode_tps") && higher_is_better("agg_tps"));
        assert!(!higher_is_better("ttft_s") && !higher_is_better("peak_rss_mb"));
    }

    #[test]
    fn default_arms_cover_every_provisioning_path_and_the_native_variants() {
        let mut engines = vec![
            engine::find_preset("llama.cpp").unwrap(),
            engine::find_preset("weightswarm").unwrap(),
            engine::find_preset("sglang").unwrap(),
        ];
        let arms = default_arms(
            &engines,
            &native_variants(true, vec!["--speculative".into(), "4".into()]),
            true,
        );
        let ids: Vec<&str> = arms.iter().map(|a| a.id.as_str()).collect();
        for want in [
            "llama.cpp/standalone",
            "llama.cpp/ws-export",
            "llama.cpp/ws-mount",
            "llama.cpp/ws-optimized",
            "weightswarm/baseline",
            "weightswarm/default",
            "weightswarm/planned",
            "weightswarm/abl-kv-q8",
            "sglang/standalone",
        ] {
            assert!(ids.contains(&want), "missing {want}: {ids:?}");
        }
        assert!(
            !ids.contains(&"sglang/ws-optimized"),
            "no acceleration flags configured for sglang"
        );
        let planned = arms.iter().find(|a| a.id == "weightswarm/planned").unwrap();
        assert_eq!(planned.native_flags, ["--speculative", "4"]);
        engines.clear();
        assert!(default_arms(&engines, &[], true).is_empty());
    }

    fn cfg_with(engines: Vec<EngineSpec>, arms: Vec<Arm>, file: bool) -> Config {
        Config {
            model: ModelSpec {
                name: "m".into(),
                file: file.then(|| PathBuf::from("/m.gguf")),
                dir: None,
            },
            ws_bin: "/no/ws".into(),
            home: PathBuf::from("/h"),
            engines,
            arms,
            workloads: default_workloads(2),
            reps: 1,
            threads: 1,
            ctx: 512,
            seed: 1,
            out_dir: PathBuf::from("/o"),
            drop_caches: false,
            readahead_mib: 0,
            reference: None,
        }
    }

    #[test]
    fn arms_that_cannot_run_are_skipped_with_a_reason_instead_of_failing_the_run() {
        let mut ghost = engine::find_preset("llama.cpp").unwrap();
        ghost.name = "ghost".into();
        ghost.requires = vec!["no-such-binary-xyz".into()];
        let hf = engine::find_preset("sglang").unwrap();
        let mut sh = engine::find_preset("llama.cpp").unwrap();
        sh.name = "present".into();
        sh.requires = vec!["sh".into()];
        sh.optimized_argv.clear();
        let mk = |id: &str, e: &str, opt: bool| Arm {
            id: id.into(),
            engine: e.into(),
            provision: Provision::Direct,
            optimized: opt,
            native_flags: vec![],
        };
        let cfg = cfg_with(
            vec![ghost, hf, sh],
            vec![
                mk("ghost/standalone", "ghost", false),
                mk("sglang/standalone", "sglang", false),
                mk("present/standalone", "present", false),
                mk("present/ws-optimized", "present", true),
                mk("x/y", "unknown", false),
            ],
            true,
        );
        let (ok, skipped) = filter_runnable(&cfg);
        assert_eq!(
            ok.iter().map(|a| a.id.as_str()).collect::<Vec<_>>(),
            ["present/standalone"]
        );
        let why: BTreeMap<_, _> = skipped
            .iter()
            .map(|s| (s.arm.as_str(), s.reason.as_str()))
            .collect();
        assert!(why["ghost/standalone"].contains("not installed"));
        assert!(
            why["sglang/standalone"].contains("not installed")
                || why["sglang/standalone"].contains("needs")
        );
        assert!(why["present/ws-optimized"].contains("no native acceleration"));
        assert!(why["x/y"].contains("unknown engine"));
    }

    #[test]
    fn analysis_computes_paired_speedups_in_the_right_direction_and_flags_quality() {
        let mut res = Results {
            config: Some(cfg_with(vec![], vec![], true)),
            ..Default::default()
        };
        for rep in 0..6 {
            let j = 1.0 + 0.01 * rep as f64;
            for (arm, dec, ttft, text) in [
                ("e/standalone", 10.0 * j, 1.0 * j, "Paris is"),
                ("e/ws-mount", 10.2 * j, 1.0 * j, "Paris is"),
                ("w/default", 20.0 * j, 0.5 * j, "Paris was"),
            ] {
                res.samples.push(sample(
                    rep,
                    arm,
                    "decode",
                    &[("decode_tps", dec), ("ttft_s", ttft)],
                    text,
                ));
                res.launches.push(launch_record(
                    rep,
                    arm,
                    &[("cold_start_total_s", 2.0 * ttft), ("peak_rss_mb", 300.0)],
                ));
            }
        }
        let a = analyze(&res);
        let v = |arm: &str, metric: &str| {
            a.versus_global
                .iter()
                .find(|v| v.arm == arm && v.metric == metric && v.workload == "decode")
                .unwrap()
        };
        // throughput doubled, latency halved: both are a 2x speedup
        assert!(
            (v("w/default", "decode_tps").speedup - 2.0).abs() < 1e-6
                && v("w/default", "decode_tps").significant
        );
        assert!((v("w/default", "ttft_s").speedup - 2.0).abs() < 1e-6);
        assert!((v("e/ws-mount", "decode_tps").speedup - 1.02).abs() < 1e-6);
        // the mount arm is compared with its own engine's standalone arm as well
        assert!(
            a.versus_engine
                .iter()
                .any(|v| v.arm == "e/ws-mount" && v.reference == "e/standalone")
        );
        assert!(
            a.versus_engine
                .iter()
                .all(|v| v.arm.split('/').next() == v.reference.split('/').next())
        );
        // identical output vs different output
        let q = |arm: &str| a.quality.iter().find(|q| q.arm == arm).unwrap();
        assert!(q("e/ws-mount").identical && !q("w/default").identical);
        assert_eq!(q("w/default").common_prefix_chars, "Paris ".len());
        assert!(!q("w/default").unstable_across_reps);
        let row = a
            .rows
            .iter()
            .find(|r| r.arm == "e/standalone" && r.metric == "decode_tps")
            .unwrap();
        assert_eq!(row.n, 6);
        assert!(
            a.rows
                .iter()
                .any(|r| r.workload == "launch" && r.metric == "peak_rss_mb")
        );
    }

    #[test]
    fn unstable_output_across_repetitions_is_detected() {
        let mut res = Results {
            config: Some(cfg_with(vec![], vec![], true)),
            ..Default::default()
        };
        for (rep, t) in ["abc", "abd"].iter().enumerate() {
            res.samples.push(sample(
                rep,
                "e/standalone",
                "decode",
                &[("decode_tps", 1.0)],
                t,
            ));
            res.launches.push(launch_record(rep, "e/standalone", &[]));
        }
        assert!(analyze(&res).quality[0].unstable_across_reps);
    }
}
