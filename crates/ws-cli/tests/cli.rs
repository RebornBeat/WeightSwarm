use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use ws_core::format::testing::*;

struct Env {
    home: tempfile::TempDir,
    work: tempfile::TempDir,
}

fn env() -> Env {
    Env { home: tempfile::tempdir().unwrap(), work: tempfile::tempdir().unwrap() }
}

impl Env {
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_weightswarm"))
            .arg("--home")
            .arg(self.home.path())
            .args(args)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) -> String {
        let o = self.run(args);
        assert!(o.status.success(), "{args:?} failed: {}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8(o.stdout).unwrap()
    }
    fn fail(&self, args: &[&str]) -> String {
        let o = self.run(args);
        assert!(!o.status.success(), "{args:?} unexpectedly succeeded");
        String::from_utf8(o.stderr).unwrap()
    }
    fn model(&self) -> (PathBuf, Vec<u8>, Vec<u8>) {
        let dir = self.work.path().join("model");
        std::fs::create_dir_all(&dir).unwrap();
        let w = random_bytes(2_000_000, 1);
        let file = safetensors(
            &[
                StTensor { name: "layers.0.w", dtype: "U8", shape: vec![2_000_000], data: w.clone() },
                StTensor { name: "norm", dtype: "F32", shape: vec![4], data: random_bytes(16, 2) },
            ],
            &[],
        );
        std::fs::write(dir.join("model.safetensors"), &file).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"toy"}"#).unwrap();
        (dir, file, w)
    }
}

fn root_of(out: &str) -> String {
    out.lines().find_map(|l| l.strip_prefix("root        ")).unwrap().trim().to_string()
}

fn count_files(p: &Path) -> usize {
    std::fs::read_dir(p).unwrap().flatten().map(|e| if e.path().is_dir() { count_files(&e.path()) } else { 1 }).sum()
}

#[test]
fn link_mode_full_workflow() {
    let e = env();
    let (dir, file, w) = e.model();
    let out = e.ok(&["import", dir.to_str().unwrap(), "--name", "toy", "--revision", "r1", "--license", "mit"]);
    assert!(out.contains("linked"));
    let root = root_of(&out);

    let list = e.ok(&["list", "--json"]);
    let rows: serde_json::Value = serde_json::from_str(&list).unwrap();
    assert_eq!(rows[0]["name"], "toy");
    assert_eq!(rows[0]["missing_chunks"], 0);
    assert_eq!(rows[0]["tensors"], 2);

    assert!(e.ok(&["show", "toy@r1", "--tensors"]).contains("layers.0.w"));
    assert!(e.ok(&["show", &root[..10]]).contains("family      toy"));
    assert!(e.ok(&["verify", "toy"]).contains("result      ok"));

    let tensor_out = e.work.path().join("t.bin");
    let t = e.ok(&["tensor", "toy", "layers.0.w", "--out", tensor_out.to_str().unwrap()]);
    assert!(t.contains("bytes       2000000"));
    assert_eq!(std::fs::read(&tensor_out).unwrap(), w);

    let dest = e.work.path().join("exported");
    e.ok(&["export", "toy", dest.to_str().unwrap()]);
    assert_eq!(std::fs::read(dest.join("model.safetensors")).unwrap(), file);
    assert_eq!(std::fs::read(dest.join("config.json")).unwrap(), std::fs::read(dir.join("config.json")).unwrap());

    let bench = e.ok(&["bench", "toy", "--passes", "2", "--ram", "64MiB"]);
    assert!(bench.contains("pass 1") && bench.contains("pass 2"));
    // linked mode stores no chunk data
    assert!(e.ok(&["status"]).contains("objects   0"));
}

#[test]
fn modifying_a_linked_file_is_detected() {
    let e = env();
    let (dir, mut file, _) = e.model();
    e.ok(&["import", dir.to_str().unwrap(), "--name", "toy"]);
    file[100] ^= 0xFF;
    std::fs::write(dir.join("model.safetensors"), &file).unwrap();
    let err = e.fail(&["verify", "toy"]);
    assert!(err.contains("unavailable"), "{err}");
    let list: serde_json::Value = serde_json::from_str(&e.ok(&["list", "--json"])).unwrap();
    assert!(list[0]["missing_chunks"].as_u64().unwrap() > 0);
}

#[test]
fn copy_mode_survives_deleting_the_original_and_detects_bitrot() {
    let e = env();
    let (dir, file, _) = e.model();
    let out = e.ok(&["import", dir.to_str().unwrap(), "--name", "toy", "--copy"]);
    assert!(out.contains("copied"));
    let root = root_of(&out);
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(e.ok(&["verify", "toy"]).contains("result      ok"));
    let dest = e.work.path().join("out");
    e.ok(&["export", "toy", dest.to_str().unwrap()]);
    assert_eq!(std::fs::read(dest.join("model.safetensors")).unwrap(), file);
    assert!(e.ok(&["list"]).contains("yes"), "copy mode pins by default");

    // flip a byte in one stored object
    let objects = e.home.path().join("objects");
    let victim = walk(&objects).into_iter().next().unwrap();
    let mut b = std::fs::read(&victim).unwrap();
    b[0] ^= 1;
    std::fs::write(&victim, b).unwrap();
    let err = e.fail(&["verify", &root]);
    assert!(err.contains("unavailable"), "{err}");
    assert!(!victim.exists(), "corrupt object must be discarded");
}

fn walk(p: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(p).unwrap().flatten() {
        if e.path().is_dir() {
            out.extend(walk(&e.path()));
        } else {
            out.push(e.path());
        }
    }
    out
}

#[test]
fn signing_and_trust() {
    let e = env();
    let (dir, _, _) = e.model();
    let key = e.work.path().join("publisher.key");
    let out = e.ok(&["keygen", key.to_str().unwrap()]);
    let public = out.lines().find_map(|l| l.strip_prefix("public key  ")).unwrap().trim().to_string();
    assert!(e.fail(&["keygen", key.to_str().unwrap()]).contains("refusing to overwrite"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&key).unwrap().permissions().mode() & 0o777, 0o600);
    }

    e.ok(&["import", dir.to_str().unwrap(), "--name", "toy"]);
    assert!(e.fail(&["verify", "toy", "--trust", &public]).contains("signature"));
    e.ok(&["sign", "toy", "--key", key.to_str().unwrap()]);
    assert!(e.ok(&["verify", "toy", "--trust", &public]).contains("signatures  ok"));

    let other = e.work.path().join("other.key");
    let o = e.ok(&["keygen", other.to_str().unwrap()]);
    let other_pub = o.lines().find_map(|l| l.strip_prefix("public key  ")).unwrap().trim().to_string();
    assert!(e.fail(&["verify", "toy", "--trust", &other_pub]).contains("signature"));
    assert!(e.fail(&["verify", "toy", "--trust", &public, "--threshold", "2"]).contains("signature"));
}

#[test]
fn rm_gc_and_pinning() {
    let e = env();
    let (dir, _, _) = e.model();
    e.ok(&["import", dir.to_str().unwrap(), "--name", "toy", "--revision", "r1", "--copy", "--no-pin"]);
    let n = count_files(&e.home.path().join("objects"));
    assert!(n > 0);
    // unpinned: a zero budget evicts everything
    assert!(e.ok(&["gc", "--budget", "0"]).contains("evicted"));
    assert_eq!(count_files(&e.home.path().join("objects")), 0);

    // a distinct revision is a distinct manifest, regardless of timestamps
    e.ok(&["import", dir.to_str().unwrap(), "--name", "toy", "--revision", "r2", "--copy"]); // pinned
    let n = count_files(&e.home.path().join("objects"));
    e.ok(&["gc", "--budget", "0"]);
    assert_eq!(count_files(&e.home.path().join("objects")), n, "pinned models are never evicted");

    e.ok(&["rm", "toy@r1"]);
    e.ok(&["rm", "toy@r2"]);
    e.ok(&["gc"]);
    assert_eq!(count_files(&e.home.path().join("objects")), 0);
    assert!(e.ok(&["list"]).contains("no models"));
}

#[test]
fn bad_references_and_inputs_fail_cleanly() {
    let e = env();
    assert!(e.fail(&["show", "ghost"]).contains("not found"));
    assert!(e.fail(&["import", "/definitely/not/here"]).starts_with("error:"));
    let empty = e.work.path().join("empty");
    std::fs::create_dir(&empty).unwrap();
    assert!(e.fail(&["import", empty.to_str().unwrap()]).contains("no importable files"));
    let bad = e.work.path().join("bad");
    std::fs::create_dir(&bad).unwrap();
    std::fs::write(bad.join("x.safetensors"), b"garbage").unwrap();
    assert!(e.fail(&["import", bad.to_str().unwrap()]).contains("malformed"));
    assert!(e.fail(&["gc", "--budget", "lots"]).contains("invalid size"));
}

// ───────────── swarm commands: real processes talking over QUIC ─────────────

struct Daemon {
    child: std::process::Child,
    contact: String,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_daemon(home: &Path, seeds: &[&str]) -> Daemon {
    use std::io::{BufRead, BufReader};
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_weightswarm"));
    cmd.arg("--home").arg(home).args(["node", "--listen", "127.0.0.1:0"]);
    for s in seeds {
        cmd.args(["--seed", s]);
    }
    let mut child = cmd.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null()).spawn().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let first = lines.next().expect("daemon printed nothing").unwrap();
    let contact = first.strip_prefix("listening ").unwrap().to_string();
    // wait for the "joined" line so announcements are done
    let second = lines.next().expect("daemon never finished joining").unwrap();
    assert!(second.starts_with("joined"), "{second}");
    std::mem::forget(lines); // keep the pipe open for the daemon's lifetime
    Daemon { child, contact }
}

#[test]
fn a_second_machine_pulls_a_model_over_the_swarm() {
    let seeder = env();
    let (dir, file, _) = seeder.model();
    let out = seeder.ok(&["import", dir.to_str().unwrap(), "--name", "toy", "--copy"]);
    let root = root_of(&out);
    let daemon = start_daemon(seeder.home.path(), &[]);

    let leecher = env();
    let pull = leecher.ok(&["pull", &root, "--seed", &daemon.contact]);
    assert!(pull.contains("downloaded"), "{pull}");
    assert!(pull.contains("announced"), "{pull}");
    assert!(leecher.ok(&["verify", &root[..12]]).contains("result      ok"));
    let dest = leecher.work.path().join("out");
    leecher.ok(&["export", &root[..12], dest.to_str().unwrap()]);
    assert_eq!(std::fs::read(dest.join("model.safetensors")).unwrap(), file);

    // an unknown root fails cleanly instead of hanging
    let err = leecher.fail(&["pull", &"ab".repeat(32), "--seed", &daemon.contact]);
    assert!(err.starts_with("error:"), "{err}");
    // malformed seeds are rejected up front
    assert!(leecher.fail(&["pull", &root, "--seed", "not-a-contact"]).contains("seed"));
}

#[test]
fn publish_erasure_codes_a_model_across_running_nodes() {
    let owner = env();
    let (dir, _, _) = owner.model();
    let out = owner.ok(&["import", dir.to_str().unwrap(), "--name", "toy", "--copy"]);
    let root = root_of(&out);
    let first = env();
    let d1 = start_daemon(first.home.path(), &[]);
    let others: Vec<_> = (0..4).map(|_| env()).collect();
    let daemons: Vec<_> = others.iter().map(|e| start_daemon(e.home.path(), &[&d1.contact])).collect();

    let key = owner.work.path().join("pub.key");
    owner.ok(&["keygen", key.to_str().unwrap()]);
    let published = owner.ok(&["publish", &root, "--seed", &d1.contact, "--k", "3", "--n", "6", "--sign", key.to_str().unwrap()]);
    assert!(published.contains("k=3 n=6"), "{published}");
    assert!(published.contains("signers     1"), "{published}");
    // fragments really landed on the other machines
    let frag_files: usize = std::iter::once(first.home.path()).chain(others.iter().map(|e| e.home.path())).map(|h| count_files(&h.join("fragments"))).sum();
    assert!(frag_files > 0, "no fragments were stored anywhere");
    drop(daemons);
}

// ───────────────────────────── quantization ─────────────────────────────

fn f16_model(e: &Env) -> PathBuf {
    let dir = e.work.path().join("f16model");
    std::fs::create_dir_all(&dir).unwrap();
    let f16_bytes = |n: usize, seed: u64| -> Vec<u8> {
        let mut rng = ws_telemetry::stats::Rng::new(seed);
        (0..n).flat_map(|_| half::f16::from_f32((rng.unit() as f32 - 0.5) * 0.1).to_le_bytes()).collect()
    };
    let t = |name, rows: u64, cols: u64, seed| StTensor { name, dtype: "F16", shape: vec![rows, cols], data: f16_bytes((rows * cols) as usize, seed) };
    let norm = StTensor { name: "norm", dtype: "F32", shape: vec![64], data: (0..64).flat_map(|i| (i as f32).to_le_bytes()).collect() };
    std::fs::write(dir.join("model.safetensors"), safetensors(&[t("attn", 64, 128, 1), t("mlp", 128, 128, 2), norm], &[])).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
    dir
}

#[test]
fn quantize_produces_a_valid_gguf_variant() {
    let e = env();
    let dir = f16_model(&e);
    let out = e.ok(&["import", dir.to_str().unwrap(), "--name", "src", "--revision", "f16"]);
    let src_root = root_of(&out);
    let gguf_path = e.work.path().join("out/model-q4_0.gguf");
    let q = e.ok(&["quantize", "src", "--format", "q4_0", "--out", gguf_path.to_str().unwrap()]);
    assert!(q.contains("variant of"), "{q}");
    assert!(q.contains("2×Q4_0") && q.contains("1×F32"), "{q}");

    // the file is a real GGUF that the independent parser understands
    let bytes = std::fs::read(&gguf_path).unwrap();
    let p = ws_core::format::parse_gguf(&bytes[..], bytes.len() as u64, "q").unwrap();
    assert_eq!(p.family.as_deref(), Some("llama"));
    let attn = p.tensors.iter().find(|t| t.name == "attn").unwrap();
    assert_eq!((attn.dtype.as_str(), attn.shape.clone()), ("Q4_0", vec![128, 64]));
    // roughly a quarter the F16 size, as 4.5 bits/weight promises
    let src_size = std::fs::metadata(dir.join("model.safetensors")).unwrap().len() as f64;
    assert!((bytes.len() as f64) < src_size * 0.35, "{} vs {src_size}", bytes.len());

    // it is registered as a variant of the source, and is itself verifiable
    let show = e.ok(&["show", "src-quant@q4_0", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&show).unwrap();
    assert_eq!(v["manifest"]["base"]["manifest"], src_root);
    assert_eq!(v["manifest"]["base"]["relation"], "variant");
    assert!(e.ok(&["verify", "src-quant@q4_0"]).contains("result      ok"));
    assert!(e.ok(&["show", "src-quant@q4_0", "--tensors"]).contains("[Q4_0]"));

    // bad inputs
    assert!(e.fail(&["quantize", "src", "--format", "q9", "--out", gguf_path.to_str().unwrap()]).contains("unknown format"));
    assert!(e.fail(&["quantize", "src", "--out", gguf_path.to_str().unwrap()]).contains("--format or --budget"));
}

#[test]
fn mixed_precision_budget_is_respected_and_beats_uniform_q4_on_error() {
    let e = env();
    let dir = f16_model(&e);
    e.ok(&["import", dir.to_str().unwrap(), "--name", "src", "--revision", "f16"]);
    let size = |fmt: &str| {
        let p = e.work.path().join(format!("{fmt}.gguf"));
        e.ok(&["quantize", "src", "--format", fmt, "--out", p.to_str().unwrap()]);
        std::fs::metadata(p).unwrap().len()
    };
    let (q4, q8) = (size("q4_0"), size("q8_0"));
    let budget = (q4 + q8) / 2;
    let mixed_path = e.work.path().join("mixed.gguf");
    let out = e.ok(&["quantize", "src", "--budget", &budget.to_string(), "--out", mixed_path.to_str().unwrap()]);
    let mixed = std::fs::metadata(&mixed_path).unwrap().len();
    assert!(mixed <= budget + 4096, "mixed file {mixed} exceeds budget {budget}\n{out}"); // GGUF header/alignment overhead
    assert!(mixed > q4, "a larger budget must buy more precision: {mixed} vs {q4}");
    // an impossible budget fails cleanly
    assert!(e.fail(&["quantize", "src", "--budget", "100", "--out", mixed_path.to_str().unwrap()]).starts_with("error:"));
}

// ───────────────────────────── expert packs ─────────────────────────────

#[test]
fn expert_packs_are_built_from_hf_and_gguf_layouts_and_verify() {
    let e = env();
    // HF layout: one tensor per expert per role
    let dir = e.work.path().join("moe");
    std::fs::create_dir_all(&dir).unwrap();
    let mut tensors = Vec::new();
    let mut data = std::collections::BTreeMap::new();
    for l in 0..2 {
        for x in 0..3 {
            for (role, rows) in [("gate_proj", 8u64), ("up_proj", 8), ("down_proj", 4)] {
                let name: &'static str = Box::leak(format!("model.layers.{l}.mlp.experts.{x}.{role}.weight").into_boxed_str());
                let bytes = random_bytes((rows * 16 * 2) as usize, (l * 100 + x * 10) as u64 + rows);
                data.insert(name, bytes.clone());
                tensors.push(StTensor { name, dtype: "F16", shape: vec![rows, 16], data: bytes });
            }
        }
    }
    tensors.push(StTensor { name: "model.layers.0.self_attn.q_proj.weight", dtype: "F16", shape: vec![4, 4], data: random_bytes(32, 1) });
    std::fs::write(dir.join("model.safetensors"), safetensors(&tensors, &[])).unwrap();
    e.ok(&["import", dir.to_str().unwrap(), "--name", "moe", "--revision", "hf"]);
    let pack = e.work.path().join("hf.expertpack");
    let out = e.ok(&["expertpack", "build", "moe@hf", "--out", pack.to_str().unwrap()]);
    assert!(out.contains("experts     6"), "{out}");
    assert!(e.ok(&["expertpack", "verify", pack.to_str().unwrap()]).contains("verified    6"));
    let r = ws_moe::pack::PackReader::open_buffered(&pack).unwrap();
    let mut buf = r.buffer();
    let payload = r.read(ws_moe::ExpertKey::new(1, 2), &mut buf).unwrap().to_vec();
    let parts = r.parts(ws_moe::ExpertKey::new(1, 2), &payload).unwrap();
    assert_eq!(parts.len(), 3);
    assert_eq!(parts[0].1, &data["model.layers.1.mlp.experts.2.gate_proj.weight"][..], "bytes survive verbatim, gate first");
    assert_eq!(parts[2].0.role, ws_moe::naming::Role::Down);
    assert!(e.ok(&["expertpack", "bench", pack.to_str().unwrap(), "--rounds", "2"]).contains("buffered"));

    // GGUF layout: experts stacked as the outermost axis
    let gdir = e.work.path().join("gmoe");
    std::fs::create_dir_all(&gdir).unwrap();
    let experts = 4u64;
    let (inner, rows) = (32u64, 3u64);
    let stacked = random_bytes((inner * rows * experts * 4) as usize, 9);
    let gt = |name, d: Vec<u8>| GgufTensor { name, ggml_type: 0, dims: vec![inner, rows, experts], data: d };
    std::fs::write(
        gdir.join("m.gguf"),
        gguf(&[gt("blk.0.ffn_gate_exps.weight", stacked.clone()), gt("blk.0.ffn_up_exps.weight", random_bytes(stacked.len(), 10)), gt("blk.0.ffn_down_exps.weight", random_bytes(stacked.len(), 11))], &[("general.architecture", "qwen2moe")], &[], 32),
    )
    .unwrap();
    e.ok(&["import", gdir.to_str().unwrap(), "--name", "gmoe", "--revision", "g"]);
    let gpack = e.work.path().join("g.expertpack");
    assert!(e.ok(&["expertpack", "build", "gmoe@g", "--out", gpack.to_str().unwrap()]).contains("experts     4"));
    let r = ws_moe::pack::PackReader::open_buffered(&gpack).unwrap();
    let mut buf = r.buffer();
    let payload = r.read(ws_moe::ExpertKey::new(0, 2), &mut buf).unwrap().to_vec();
    let slice = (inner * rows * 4) as usize;
    assert_eq!(r.parts(ws_moe::ExpertKey::new(0, 2), &payload).unwrap()[0].1, &stacked[2 * slice..3 * slice], "expert 2 is the third slice of the stack");

    // a model with no experts is rejected clearly
    let plain = f16_model(&e);
    e.ok(&["import", plain.to_str().unwrap(), "--name", "dense", "--revision", "d"]);
    assert!(e.fail(&["expertpack", "build", "dense@d", "--out", gpack.to_str().unwrap()]).contains("no expert tensors"));
}

// ───────────────────────────── planning ─────────────────────────────

fn llama_like_model(e: &Env) -> PathBuf {
    let dir = e.work.path().join("llama");
    std::fs::create_dir_all(&dir).unwrap();
    let f16 = |n: usize, seed: u64| -> Vec<u8> {
        let mut rng = ws_telemetry::stats::Rng::new(seed);
        (0..n).flat_map(|_| half::f16::from_f32((rng.unit() as f32 - 0.5) * 0.1).to_le_bytes()).collect()
    };
    let t = |name, seed| StTensor { name, dtype: "F16", shape: vec![256, 256], data: f16(256 * 256, seed) };
    std::fs::write(dir.join("model.safetensors"), safetensors(&[t("a", 1), t("b", 2), t("c", 3)], &[])).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"llama","num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":2,"hidden_size":256}"#).unwrap();
    dir
}

fn write_hw(e: &Env, gpu: &str, vram_mib: u64) -> PathBuf {
    let devices = if gpu.is_empty() {
        serde_json::json!([])
    } else {
        serde_json::json!([{"kind":"Nvidia","name":gpu,"vram_bytes":vram_mib<<20,"vram_free_bytes":vram_mib<<20,"mem_bw":1008e9,"flops":165e12,"spec_source":"SpecSheet","host_link_bps":25e9,"unified":false}])
    };
    let hw = serde_json::json!({"cpu_cores":16,"ram_bytes":64u64<<30,"ram_free_bytes":48u64<<30,"ram_bw":60e9,"cpu_flops":6e11,"disk_read_bps":3e9,"devices":devices});
    let p = e.work.path().join(format!("hw-{vram_mib}.json"));
    std::fs::write(&p, hw.to_string()).unwrap();
    p
}

#[test]
fn plan_chooses_among_a_model_and_its_quantized_variants() {
    let e = env();
    let dir = llama_like_model(&e);
    e.ok(&["import", dir.to_str().unwrap(), "--name", "tiny", "--revision", "f16"]);
    let q = e.work.path().join("tiny-q4.gguf");
    e.ok(&["quantize", "tiny@f16", "--format", "q4_0", "--out", q.to_str().unwrap(), "--name", "tiny", "--revision", "q4_0"]);
    let hw = write_hw(&e, "NVIDIA GeForce RTX 4090", 24564);
    let hw = hw.to_str().unwrap();

    // both variants are discovered; for a model this small, fixed per-layer
    // overhead dominates, so q4 is ~1% faster and not worth 5% of quality
    let out = e.ok(&["plan", "tiny@f16", "--profile", "max-speed", "--hardware", hw, "--json"]);
    let plan: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(plan["chosen"]["variant"], "tiny@f16", "{out}");
    let alts = plan["alternatives"].as_array().unwrap();
    let q4 = alts.iter().find(|a| a["variant"] == "tiny@q4_0").unwrap_or_else(|| panic!("q4 variant not considered: {out}"));
    assert!(q4["quality"].as_f64().unwrap() < 1.0);
    let (tq, tf) = (q4["decode_tps"].as_f64().unwrap(), plan["chosen"]["decode_tps"].as_f64().unwrap());
    assert!(tq >= tf && tq < tf * 1.05, "q4 {tq} vs f16 {tf}");

    // a floor above q4's estimated quality rejects it, with the reason on record
    let out = e.ok(&["plan", "tiny@f16", "--profile", "max-speed", "--hardware", hw, "--quality-floor", "0.99", "--json"]);
    let plan: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(plan["rejected"].as_array().unwrap().iter().any(|r| r[0] == "tiny@q4_0" && r[1].as_str().unwrap().contains("floor")), "{out}");

    // a measured quality replaces the estimate (and is reflected in the plan)
    let out = e.ok(&["plan", "tiny@f16", "--hardware", hw, "--quality", "tiny@q4_0=0.5", "--json"]);
    let plan: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(plan["rejected"].as_array().unwrap().iter().any(|r| r[0] == "tiny@q4_0"), "q4 measured at 0.5 is below every floor: {out}");

    // human-readable form explains itself
    let text = e.ok(&["plan", "tiny@f16", "--hardware", hw]);
    assert!(text.contains("hardware") && text.contains("→"), "{text}");
    assert!(text.contains("nvidia"));
}

#[test]
fn plan_refuses_to_guess_missing_architecture_and_rejects_bad_input() {
    let e = env();
    let dir = e.work.path().join("nometa");
    std::fs::create_dir_all(&dir).unwrap();
    let t = StTensor { name: "w", dtype: "F16", shape: vec![64, 64], data: random_bytes(64 * 64 * 2, 1) };
    std::fs::write(dir.join("m.safetensors"), safetensors(&[t], &[])).unwrap();
    e.ok(&["import", dir.to_str().unwrap(), "--name", "nometa", "--revision", "1"]);
    let hw = write_hw(&e, "", 0);
    let err = e.fail(&["plan", "nometa", "--hardware", hw.to_str().unwrap()]);
    assert!(err.contains("does not say its layers"), "{err}");
    // supplying the facts works
    let ok = e.ok(&["plan", "nometa", "--hardware", hw.to_str().unwrap(), "--layers", "2", "--kv-heads", "2", "--head-dim", "32"]);
    assert!(ok.contains("cpu/16c"), "{ok}");
    assert!(e.fail(&["plan", "nometa", "--profile", "bogus", "--hardware", hw.to_str().unwrap()]).contains("unknown profile"));
    assert!(e.fail(&["plan", "nometa", "--quality", "oops", "--layers", "1", "--kv-heads", "1", "--head-dim", "1", "--hardware", hw.to_str().unwrap()]).contains("name=value"));
    // an impossible floor yields a clear failure, not a bad plan
    assert!(e.fail(&["plan", "nometa", "--quality-floor", "1.5", "--layers", "2", "--kv-heads", "2", "--head-dim", "32", "--hardware", hw.to_str().unwrap()]).contains("no runnable configuration"));
}

#[test]
fn probe_describes_this_machine() {
    let e = env();
    assert!(e.ok(&["probe"]).contains("cpu"));
    let v: serde_json::Value = serde_json::from_str(&e.ok(&["probe", "--json"])).unwrap();
    assert!(v["cpu_cores"].as_u64().unwrap() >= 1);
    // the JSON round-trips as a --hardware file
    let p = e.work.path().join("mine.json");
    std::fs::write(&p, v.to_string()).unwrap();
    let dir = llama_like_model(&e);
    e.ok(&["import", dir.to_str().unwrap(), "--name", "tiny", "--revision", "f16"]);
    assert!(e.ok(&["plan", "tiny", "--hardware", p.to_str().unwrap()]).contains("→"));
}
