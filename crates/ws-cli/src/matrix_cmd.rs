//! `weightswarm matrix`: the same model through every engine, with and without WeightSwarm, on this machine.

use std::path::PathBuf;

use clap::Args;
use ws_bench::engine::{self, EngineSpec};
use ws_bench::matrix::{self, Arm, Config, ModelSpec};
use ws_bench::{hw, report};
use ws_core::{Error, Result};

#[derive(Args, Debug)]
pub struct MatrixArgs {
    /// A GGUF model file (used by llama.cpp and the native engine).
    #[arg(long)]
    pub gguf: Option<PathBuf>,
    /// A Hugging Face style model directory (used by vLLM, SGLang, MLX-LM, TGI, TensorRT-LLM, ExLlamaV2).
    #[arg(long)]
    pub hf_dir: Option<PathBuf>,
    /// Name the model is registered under (default: the file or directory name).
    #[arg(long)]
    pub name: Option<String>,
    /// Engines to include, comma separated (default: every preset that is installed). `--list-engines` shows them.
    #[arg(long, value_delimiter = ',')]
    pub engines: Vec<String>,
    /// JSON file with extra or replacement engine specs (an array of EngineSpec objects).
    #[arg(long)]
    pub engine_file: Option<PathBuf>,
    /// Print the engine presets and whether each is installed here, then exit.
    #[arg(long)]
    pub list_engines: bool,
    /// Repetitions of every arm (each is a fresh engine process). 5 is the minimum for useful intervals.
    #[arg(long, default_value_t = 5)]
    pub reps: usize,
    /// Threads given to every engine (default: all logical CPUs).
    #[arg(long)]
    pub threads: Option<usize>,
    #[arg(long, default_value_t = 4)]
    pub concurrency: u32,
    #[arg(long, default_value_t = 2048)]
    pub context: usize,
    #[arg(long, default_value_t = 20260101)]
    pub seed: u64,
    /// Where results, logs and the report bundle go.
    #[arg(long, default_value = "weightswarm-matrix")]
    pub out: PathBuf,
    /// Also run one native arm per single optimisation (the ablation, Review §18.4).
    #[arg(long)]
    pub ablation: bool,
    /// Skip the FUSE-mount arms (for machines without FUSE).
    #[arg(long)]
    pub no_mount: bool,
    /// Drop the OS page cache before every launch (needs root); otherwise runs are warm-file and the report says so.
    #[arg(long)]
    pub drop_caches: bool,
    #[arg(long, default_value_t = 32)]
    pub readahead_mib: u64,
    /// The arm everything is compared against (default: the first `<engine>/standalone`).
    #[arg(long)]
    pub reference: Option<String>,
    /// Run only arms whose id contains one of these substrings.
    #[arg(long, value_delimiter = ',')]
    pub only: Vec<String>,
    /// Print the arms and workloads that would run, then exit.
    #[arg(long)]
    pub dry_run: bool,
}

fn load_engines(a: &MatrixArgs) -> Result<Vec<EngineSpec>> {
    let mut all = engine::presets();
    if let Some(f) = &a.engine_file {
        let extra: Vec<EngineSpec> = serde_json::from_slice(&std::fs::read(f)?)
            .map_err(|e| Error::Store(format!("{}: {e}", f.display())))?;
        for e in extra {
            all.retain(|p| p.name != e.name);
            all.push(e);
        }
    }
    Ok(all)
}

pub fn run(a: MatrixArgs, home: Option<PathBuf>) -> Result<()> {
    let ws_bin = std::env::current_exe()?.display().to_string();
    let all = load_engines(&a)?;
    if a.list_engines {
        for e in &all {
            let miss = engine::missing_requirements(e, &ws_bin);
            println!(
                "{:<20} {:<9} {}  [{}]",
                e.name,
                format!("{:?}", e.format),
                if miss.is_empty() {
                    "installed".to_string()
                } else {
                    format!("missing: {}", miss.join(", "))
                },
                e.verified
            );
        }
        return Ok(());
    }
    let Some(primary) = a.gguf.as_ref().or(a.hf_dir.as_ref()) else {
        return Err(Error::Store("give --gguf FILE and/or --hf-dir DIR".into()));
    };
    for p in [&a.gguf, &a.hf_dir].into_iter().flatten() {
        if !p.exists() {
            return Err(Error::Store(format!("{} does not exist", p.display())));
        }
    }
    let name = a.name.clone().unwrap_or_else(|| {
        primary
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".into())
    });
    let name: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '-'
            }
        })
        .collect();

    let engines: Vec<EngineSpec> =
        if a.engines.is_empty() {
            all.into_iter()
                .filter(|e| e.native || engine::missing_requirements(e, &ws_bin).is_empty())
                .collect()
        } else {
            let mut v = Vec::new();
            for n in &a.engines {
                v.push(all.iter().find(|e| &e.name == n).cloned().ok_or_else(|| {
                    Error::Store(format!("no engine named {n}; try --list-engines"))
                })?);
            }
            if !v.iter().any(|e| e.native) {
                // the native engine is always part of the comparison
                if let Some(n) = all.iter().find(|e| e.native) {
                    v.push(n.clone());
                }
            }
            v
        };
    std::fs::create_dir_all(&a.out)?;
    let out = std::fs::canonicalize(&a.out)?;
    let ws_home = home.unwrap_or_else(|| out.join("wshome"));
    std::fs::create_dir_all(&ws_home)?;
    let threads = a
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));

    // import once, ask the planner what it would choose for this machine and workload
    let model_path = a
        .gguf
        .clone()
        .unwrap_or_else(|| a.hf_dir.clone().unwrap_or_default());
    let reference =
        ws_bench::provision::ensure_imported(&ws_bin, &ws_home, &model_path, &name, "bench")
            .map_err(Error::Store)?;
    let plan = std::process::Command::new(&ws_bin)
        .arg("--home")
        .arg(&ws_home)
        .args([
            "plan",
            &reference,
            "--json",
            "--concurrency",
            &a.concurrency.to_string(),
            "--profile",
            "balanced",
        ])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| serde_json::from_slice::<serde_json::Value>(&o.stdout).ok());
    let (planned, plan_desc) = plan.as_ref().map_or(
        (vec![], "planner unavailable for this model".to_string()),
        matrix::planned_flags,
    );
    println!("planner: {plan_desc}");

    let variants = matrix::native_variants(a.ablation, planned);
    let mut arms: Vec<Arm> = matrix::default_arms(&engines, &variants, !a.no_mount);
    if !a.only.is_empty() {
        arms.retain(|x| a.only.iter().any(|o| x.id.contains(o.as_str())));
    }
    let cfg = Config {
        model: ModelSpec {
            name: name.clone(),
            file: a
                .gguf
                .clone()
                .map(|p| std::fs::canonicalize(&p).unwrap_or(p)),
            dir: a
                .hf_dir
                .clone()
                .map(|p| std::fs::canonicalize(&p).unwrap_or(p)),
        },
        ws_bin: ws_bin.clone(),
        home: ws_home,
        engines,
        arms,
        workloads: matrix::default_workloads(a.concurrency),
        reps: a.reps.max(1),
        threads,
        ctx: a.context,
        seed: a.seed,
        out_dir: out.clone(),
        drop_caches: a.drop_caches,
        readahead_mib: a.readahead_mib,
        reference: a.reference.clone(),
    };
    let (runnable, skipped) = matrix::filter_runnable(&cfg);
    println!("arms that will run ({}):", runnable.len());
    for r in &runnable {
        println!("  {}", r.id);
    }
    for s in &skipped {
        println!("  skipped {}: {}", s.arm, s.reason);
    }
    if a.dry_run {
        return Ok(());
    }
    let res = matrix::run(&cfg, |l| println!("{l}")).map_err(Error::Store)?;
    // what was measured here is what `plan` on this store should believe
    let store = ws_store::ObjectStore::open(&cfg.home)?;
    let root = store.resolve(&reference)?;
    match crate::plan_cmd::spec_from_store(&store, &root, Default::default(), &[]) {
        Ok(spec) => {
            let mut p =
                ws_telemetry::ProfileStore::open(&crate::plan_cmd::profiles_path(&cfg.home))?;
            let n =
                crate::plan_cmd::record_matrix(&res, &spec, &ws_infer::hardware::probe(), &mut p)?;
            println!("recorded {n} decode measurements for `plan`");
        }
        Err(e) => println!("not recorded for `plan`: {e}"),
    }
    let fp = hw::collect(
        &ws_bin,
        &[
            ("llama-server", &["--version"]),
            ("nvidia-smi", &["--version"]),
            ("python3", &["--version"]),
        ],
    );
    let w = report::write_all(&res, Some(&fp), &out).map_err(Error::Store)?;
    println!(
        "\nresults:  {}\nreport:   {}\nbundle (redacted, safe to send back): {}",
        w.json.display(),
        w.markdown.display(),
        w.bundle.display()
    );
    let failed = res.launches.iter().filter(|l| !l.ok).count();
    if failed > 0 {
        println!("{failed} launch(es) failed; see the report and bundle/logs");
    }
    Ok(())
}

#[derive(Args, Debug)]
pub struct RedactArgs {
    /// Files to redact. Each result is written next to the input as `<name>.redacted` (or to stdout with `--stdout`).
    #[arg(required = true)]
    pub files: Vec<PathBuf>,
    #[arg(long)]
    pub stdout: bool,
}

fn hostname() -> Option<String> {
    std::fs::read_to_string("/etc/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() > 2)
        .or_else(|| std::env::var("HOSTNAME").ok().filter(|s| s.len() > 2))
}

/// Applies the same redaction the report bundle uses, plus this machine's host name.
pub fn redact_text(text: &str) -> String {
    let home = std::env::var("HOME").ok();
    let user = std::env::var("USER").ok();
    let mut out = ws_bench::redact::redact(text, home.as_deref(), user.as_deref());
    if let Some(h) = hostname() {
        out = out.replace(&h, "<host>");
    }
    out
}

pub fn redact_files(a: RedactArgs) -> Result<()> {
    for f in &a.files {
        let text = String::from_utf8_lossy(&std::fs::read(f)?).into_owned();
        let clean = redact_text(&text);
        if a.stdout {
            print!("{clean}");
        } else {
            let mut name = f.file_name().map(|n| n.to_os_string()).unwrap_or_default();
            name.push(".redacted");
            let dest = f.with_file_name(name);
            std::fs::write(&dest, clean)?;
            println!("{}", dest.display());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redact_text_removes_tokens_and_addresses() {
        let r = redact_text("key hf_AbCdEfGhIjKlMnOpQrStUv from 10.9.8.7 ok");
        assert!(!r.contains("AbCdEf") && !r.contains("10.9.8.7") && r.ends_with("ok"));
    }
}
