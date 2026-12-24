//! Engine descriptions: how to launch an inference engine as an OpenAI-compatible server around a model,
//! how to detect it, and which engine-specific request fields keep a benchmark honest.
//!
//! Presets cover the engines the Review's baseline matrix names (§58.1). Every preset is only a starting
//! point: a user can pass their own JSON spec (`--engine-file`) to change flags or add an engine, and a
//! preset that could not be run on the machine that built this tool says so in `verified`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::client::Api;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    /// A single GGUF file.
    Gguf,
    /// A Hugging Face style directory (safetensors + config + tokenizer).
    HfDir,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EngineSpec {
    pub name: String,
    /// Launch command. Placeholders: `{model}` `{model_dir}` `{port}` `{host}` `{threads}` `{ctx}` `{ctx_total}` (ctx x parallel, for engines that split it over slots) `{parallel}` `{served_name}` `{ws}` `{ws_ref}` `{home}`.
    pub argv: Vec<String>,
    /// Extra arguments appended for the "optimized" arm (engine-native acceleration that WeightSwarm's planner selected).
    #[serde(default)]
    pub optimized_argv: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Path polled for readiness (2xx means ready).
    pub ready_path: String,
    pub api: Api,
    pub format: Format,
    /// Merged into every request body (e.g. disable server-side prompt caching so prefill is real work).
    #[serde(default)]
    pub request_extra: serde_json::Map<String, serde_json::Value>,
    /// Executables that must exist (any python module is checked with `python3 -c import X`, written `py:module`).
    #[serde(default)]
    pub requires: Vec<String>,
    /// Command whose first output line is recorded as the engine version.
    #[serde(default)]
    pub version_cmd: Vec<String>,
    /// Seconds allowed from launch to ready (large models and first-time compilation take minutes).
    #[serde(default = "default_ready")]
    pub ready_timeout_s: u64,
    /// Where this preset was exercised by the project, or why it was not.
    #[serde(default)]
    pub verified: String,
    /// True when the engine is its own WeightSwarm server (the native arm).
    #[serde(default)]
    pub native: bool,
}

fn default_ready() -> u64 {
    300
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

/// Substitutes `{key}` placeholders. Unknown placeholders are left alone so a typo is visible in the launch log.
pub fn expand(argv: &[String], vars: &BTreeMap<&str, String>) -> Vec<String> {
    argv.iter()
        .map(|a| {
            let mut out = a.clone();
            for (k, v) in vars {
                out = out.replace(&format!("{{{k}}}"), v);
            }
            out
        })
        .collect()
}

fn nocache() -> serde_json::Map<String, serde_json::Value> {
    let mut m = serde_json::Map::new();
    m.insert("cache_prompt".into(), serde_json::json!(false));
    m
}

pub fn presets() -> Vec<EngineSpec> {
    let base =
        |name: &str, argv: &[&str], ready: &str, format: Format, requires: &[&str]| EngineSpec {
            name: name.into(),
            argv: s(argv),
            optimized_argv: vec![],
            env: BTreeMap::new(),
            ready_path: ready.into(),
            api: Api::Completions,
            format,
            request_extra: Default::default(),
            requires: s(requires),
            version_cmd: vec![],
            ready_timeout_s: default_ready(),
            verified:
                "preset only: not executed by the project (no such engine on its build machine)"
                    .into(),
            native: false,
        };
    let mut v = Vec::new();

    let mut ws = base(
        "weightswarm",
        &[
            "{ws}",
            "--home",
            "{home}",
            "serve",
            "{ws_ref}",
            "--addr",
            "{host}:{port}",
            "--threads",
            "{threads}",
            "--ctx",
            "{ctx}",
            "--max-concurrent",
            "{parallel}",
            "--name",
            "{served_name}",
        ],
        "/health",
        Format::Gguf,
        &[],
    );
    ws.native = true;
    ws.version_cmd = s(&["{ws}", "--version"]);
    ws.verified = "exercised on the project's build machine (CPU)".into();
    v.push(ws);

    let mut l = base(
        "llama.cpp",
        &[
            "llama-server",
            "-m",
            "{model}",
            "--host",
            "{host}",
            "--port",
            "{port}",
            "-t",
            "{threads}",
            "-tb",
            "{threads}",
            "-c",
            "{ctx_total}",
            "-np",
            "{parallel}",
            "--no-webui",
        ],
        "/health",
        Format::Gguf,
        &["llama-server"],
    );
    l.request_extra = nocache();
    l.version_cmd = s(&["llama-server", "--version"]);
    // n-gram lookup speculation is llama.cpp's engine-native form of what WeightSwarm's planner calls `ngram`
    l.optimized_argv = s(&["--spec-type", "ngram-simple", "--spec-draft-n-max", "4"]);
    l.verified = "exercised on the project's build machine (CPU build from source)".into();
    v.push(l);

    let mut vl = base(
        "vllm",
        &[
            "vllm",
            "serve",
            "{model_dir}",
            "--host",
            "{host}",
            "--port",
            "{port}",
            "--max-model-len",
            "{ctx}",
            "--served-model-name",
            "{served_name}",
            "--no-enable-prefix-caching",
        ],
        "/health",
        Format::HfDir,
        &["vllm"],
    );
    vl.version_cmd = s(&["vllm", "--version"]);
    vl.optimized_argv = s(&[
        "--speculative-config",
        "{\"method\":\"ngram\",\"num_speculative_tokens\":4,\"prompt_lookup_max\":4}",
    ]);
    vl.ready_timeout_s = 900;
    v.push(vl);

    let mut sg = base(
        "sglang",
        &[
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            "{model_dir}",
            "--host",
            "{host}",
            "--port",
            "{port}",
            "--context-length",
            "{ctx}",
            "--served-model-name",
            "{served_name}",
            "--disable-radix-cache",
        ],
        "/health",
        Format::HfDir,
        &["py:sglang"],
    );
    sg.ready_timeout_s = 900;
    v.push(sg);

    let mut mlx = base(
        "mlx-lm",
        &[
            "python3",
            "-m",
            "mlx_lm.server",
            "--model",
            "{model_dir}",
            "--host",
            "{host}",
            "--port",
            "{port}",
        ],
        "/v1/models",
        Format::HfDir,
        &["py:mlx_lm"],
    );
    mlx.api = Api::Chat;
    v.push(mlx);

    let mut tgi = base(
        "tgi",
        &[
            "text-generation-launcher",
            "--model-id",
            "{model_dir}",
            "--hostname",
            "{host}",
            "--port",
            "{port}",
            "--max-total-tokens",
            "{ctx}",
        ],
        "/health",
        Format::HfDir,
        &["text-generation-launcher"],
    );
    tgi.api = Api::Chat;
    v.push(tgi);

    let mut trt = base(
        "tensorrt-llm",
        &[
            "trtllm-serve",
            "{model_dir}",
            "--host",
            "{host}",
            "--port",
            "{port}",
        ],
        "/health",
        Format::HfDir,
        &["trtllm-serve"],
    );
    trt.api = Api::Chat;
    trt.ready_timeout_s = 1800;
    v.push(trt);

    let mut ex = base(
        "exllamav2-tabbyapi",
        &[
            "python3",
            "main.py",
            "--host",
            "{host}",
            "--port",
            "{port}",
            "--model-dir",
            "{model_dir}",
        ],
        "/health",
        Format::HfDir,
        &["py:exllamav2"],
    );
    ex.api = Api::Chat;
    v.push(ex);

    v
}

pub fn find_preset(name: &str) -> Option<EngineSpec> {
    presets().into_iter().find(|p| p.name == name)
}

/// Whether the engine's requirements are present on this machine. Returns the missing ones.
pub fn missing_requirements(e: &EngineSpec, ws_bin: &str) -> Vec<String> {
    let mut miss = Vec::new();
    for r in &e.requires {
        let ok = if let Some(m) = r.strip_prefix("py:") {
            std::process::Command::new("python3")
                .args(["-c", &format!("import {m}")])
                .stderr(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        } else {
            which(r).is_some() || r == ws_bin
        };
        if !ok {
            miss.push(r.clone());
        }
    }
    miss
}

pub fn which(exe: &str) -> Option<PathBuf> {
    if exe.contains('/') {
        let p = PathBuf::from(exe);
        return p.is_file().then_some(p);
    }
    std::env::var_os("PATH")?
        .to_string_lossy()
        .split(':')
        .map(|d| PathBuf::from(d).join(exe))
        .find(|p| p.is_file())
}

/// First line of the version command's output, or `unknown`.
pub fn version_of(e: &EngineSpec, vars: &BTreeMap<&str, String>) -> String {
    if e.version_cmd.is_empty() {
        return "unknown".into();
    }
    let cmd = expand(&e.version_cmd, vars);
    std::process::Command::new(&cmd[0])
        .args(&cmd[1..])
        .output()
        .ok()
        .and_then(|o| {
            let t = String::from_utf8_lossy(&[o.stdout, o.stderr].concat()).to_string();
            t.lines()
                .find(|l| !l.trim().is_empty())
                .map(|l| l.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_fills_known_placeholders_and_keeps_unknown_ones_visible() {
        let vars: BTreeMap<&str, String> = [
            ("model", "/m/x.gguf".to_string()),
            ("port", "8123".to_string()),
        ]
        .into();
        let out = expand(
            &s(&["srv", "-m", "{model}", "--port", "{port}", "{typo}"]),
            &vars,
        );
        assert_eq!(
            out,
            s(&["srv", "-m", "/m/x.gguf", "--port", "8123", "{typo}"])
        );
    }

    #[test]
    fn presets_are_well_formed_and_cover_the_baseline_engines() {
        let p = presets();
        let names: Vec<&str> = p.iter().map(|e| e.name.as_str()).collect();
        for want in [
            "weightswarm",
            "llama.cpp",
            "vllm",
            "sglang",
            "mlx-lm",
            "tgi",
            "tensorrt-llm",
            "exllamav2-tabbyapi",
        ] {
            assert!(names.contains(&want), "missing preset {want}");
        }
        for e in &p {
            assert!(
                !e.argv.is_empty() && e.ready_path.starts_with('/'),
                "{}",
                e.name
            );
            // every preset must say where the model goes
            assert!(
                e.argv
                    .iter()
                    .any(|a| a.contains("{model") || a.contains("{ws_ref}")),
                "{} never names its model",
                e.name
            );
            assert!(
                e.argv
                    .iter()
                    .any(|a| a.contains("{port}") || a.contains("{host}")),
                "{}",
                e.name
            );
            assert!(!e.verified.is_empty());
        }
        // engines with a server-side prompt cache must have it turned off, or prefill numbers would be fiction
        let l = find_preset("llama.cpp").unwrap();
        assert_eq!(l.request_extra["cache_prompt"], false);
        assert!(
            find_preset("vllm")
                .unwrap()
                .argv
                .contains(&"--no-enable-prefix-caching".to_string())
        );
        assert!(
            find_preset("sglang")
                .unwrap()
                .argv
                .contains(&"--disable-radix-cache".to_string())
        );
        assert!(find_preset("nope").is_none());
    }

    #[test]
    fn requirements_report_what_is_missing() {
        let mut e = find_preset("llama.cpp").unwrap();
        e.requires = s(&[
            "definitely-not-an-executable-xyz",
            "sh",
            "py:no_such_module_xyz",
        ]);
        assert_eq!(
            missing_requirements(&e, "ws"),
            s(&["definitely-not-an-executable-xyz", "py:no_such_module_xyz"])
        );
    }

    #[test]
    fn specs_round_trip_through_json_so_users_can_supply_their_own() {
        let e = find_preset("vllm").unwrap();
        let back: EngineSpec = serde_json::from_str(&serde_json::to_string(&e).unwrap()).unwrap();
        assert_eq!(back.argv, e.argv);
        let minimal = r#"{"name":"x","argv":["x","{model}"],"ready_path":"/health","api":"chat","format":"gguf"}"#;
        let m: EngineSpec = serde_json::from_str(minimal).unwrap();
        assert_eq!(m.ready_timeout_s, 300);
    }
}
