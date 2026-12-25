use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use ws_core::format::testing::*;

struct Env {
    home: tempfile::TempDir,
    work: tempfile::TempDir,
}

fn env() -> Env {
    Env {
        home: tempfile::tempdir().unwrap(),
        work: tempfile::tempdir().unwrap(),
    }
}

impl Env {
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_weightswarm"))
            .env("WEIGHTSWARM_NO_BT", "1")
            .env("WEIGHTSWARM_SEEDS", "none")
            .arg("--home")
            .arg(self.home.path())
            .args(args)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) -> String {
        let o = self.run(args);
        assert!(
            o.status.success(),
            "{args:?} failed: {}",
            String::from_utf8_lossy(&o.stderr)
        );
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
                StTensor {
                    name: "layers.0.w",
                    dtype: "U8",
                    shape: vec![2_000_000],
                    data: w.clone(),
                },
                StTensor {
                    name: "norm",
                    dtype: "F32",
                    shape: vec![4],
                    data: random_bytes(16, 2),
                },
            ],
            &[],
        );
        std::fs::write(dir.join("model.safetensors"), &file).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"toy"}"#).unwrap();
        (dir, file, w)
    }
}

fn root_of(out: &str) -> String {
    out.lines()
        .find_map(|l| l.strip_prefix("root        "))
        .unwrap()
        .trim()
        .to_string()
}

fn count_files(p: &Path) -> usize {
    std::fs::read_dir(p)
        .unwrap()
        .flatten()
        .map(|e| {
            if e.path().is_dir() {
                count_files(&e.path())
            } else {
                1
            }
        })
        .sum()
}

#[test]
fn link_mode_full_workflow() {
    let e = env();
    let (dir, file, w) = e.model();
    let out = e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "toy",
        "--revision",
        "r1",
        "--license",
        "mit",
    ]);
    assert!(out.contains("linked"));
    let root = root_of(&out);

    let list = e.ok(&["list", "--json"]);
    let rows: serde_json::Value = serde_json::from_str(&list).unwrap();
    assert_eq!(rows[0]["name"], "toy");
    assert_eq!(rows[0]["missing_chunks"], 0);
    assert_eq!(rows[0]["tensors"], 2);

    assert!(
        e.ok(&["show", "toy@r1", "--tensors"])
            .contains("layers.0.w")
    );
    assert!(e.ok(&["show", &root[..10]]).contains("family      toy"));
    assert!(e.ok(&["verify", "toy"]).contains("result      ok"));

    let tensor_out = e.work.path().join("t.bin");
    let t = e.ok(&[
        "tensor",
        "toy",
        "layers.0.w",
        "--out",
        tensor_out.to_str().unwrap(),
    ]);
    assert!(t.contains("bytes       2000000"));
    assert_eq!(std::fs::read(&tensor_out).unwrap(), w);

    let dest = e.work.path().join("exported");
    e.ok(&["export", "toy", dest.to_str().unwrap()]);
    assert_eq!(std::fs::read(dest.join("model.safetensors")).unwrap(), file);
    assert_eq!(
        std::fs::read(dest.join("config.json")).unwrap(),
        std::fs::read(dir.join("config.json")).unwrap()
    );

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
    let public = out
        .lines()
        .find_map(|l| l.strip_prefix("public key  "))
        .unwrap()
        .trim()
        .to_string();
    assert!(
        e.fail(&["keygen", key.to_str().unwrap()])
            .contains("refusing to overwrite")
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&key).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    e.ok(&["import", dir.to_str().unwrap(), "--name", "toy"]);
    assert!(
        e.fail(&["verify", "toy", "--trust", &public])
            .contains("signature")
    );
    e.ok(&["sign", "toy", "--key", key.to_str().unwrap()]);
    assert!(
        e.ok(&["verify", "toy", "--trust", &public])
            .contains("signatures  ok")
    );

    let other = e.work.path().join("other.key");
    let o = e.ok(&["keygen", other.to_str().unwrap()]);
    let other_pub = o
        .lines()
        .find_map(|l| l.strip_prefix("public key  "))
        .unwrap()
        .trim()
        .to_string();
    assert!(
        e.fail(&["verify", "toy", "--trust", &other_pub])
            .contains("signature")
    );
    assert!(
        e.fail(&["verify", "toy", "--trust", &public, "--threshold", "2"])
            .contains("signature")
    );
}

#[test]
fn rm_gc_and_pinning() {
    let e = env();
    let (dir, _, _) = e.model();
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "toy",
        "--revision",
        "r1",
        "--copy",
        "--no-pin",
    ]);
    let n = count_files(&e.home.path().join("objects"));
    assert!(n > 0);
    // unpinned: a zero budget evicts everything
    assert!(e.ok(&["gc", "--budget", "0"]).contains("evicted"));
    assert_eq!(count_files(&e.home.path().join("objects")), 0);

    // the same files under another revision: one package, two names
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "toy",
        "--revision",
        "r2",
        "--copy",
    ]); // pinned
    let n = count_files(&e.home.path().join("objects"));
    e.ok(&["gc", "--budget", "0"]);
    assert_eq!(
        count_files(&e.home.path().join("objects")),
        n,
        "pinned models are never evicted"
    );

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
    assert!(
        e.fail(&["import", "/definitely/not/here"])
            .starts_with("error:")
    );
    let empty = e.work.path().join("empty");
    std::fs::create_dir(&empty).unwrap();
    assert!(
        e.fail(&["import", empty.to_str().unwrap()])
            .contains("no importable files")
    );
    let bad = e.work.path().join("bad");
    std::fs::create_dir(&bad).unwrap();
    std::fs::write(bad.join("x.safetensors"), b"garbage").unwrap();
    assert!(
        e.fail(&["import", bad.to_str().unwrap()])
            .contains("malformed")
    );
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
    cmd.env("WEIGHTSWARM_NO_BT", "1")
        .env("WEIGHTSWARM_SEEDS", "none");
    cmd.arg("--home")
        .arg(home)
        .args(["node", "--listen", "127.0.0.1:0"]);
    for s in seeds {
        cmd.args(["--seed", s]);
    }
    let mut child = cmd
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let first = lines.next().expect("daemon printed nothing").unwrap();
    let contact = first.strip_prefix("listening ").unwrap().to_string();
    // wait for the "joined" line so announcements are done
    let second = lines
        .next()
        .expect("daemon never finished joining")
        .unwrap();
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
    assert!(
        leecher
            .ok(&["verify", &root[..12]])
            .contains("result      ok")
    );
    let dest = leecher.work.path().join("out");
    leecher.ok(&["export", &root[..12], dest.to_str().unwrap()]);
    assert_eq!(std::fs::read(dest.join("model.safetensors")).unwrap(), file);

    // an unknown root fails cleanly instead of hanging
    let err = leecher.fail(&["pull", &"ab".repeat(32), "--seed", &daemon.contact]);
    assert!(err.starts_with("error:"), "{err}");
    // malformed seeds are rejected up front
    assert!(
        leecher
            .fail(&["pull", &root, "--seed", "not-a-contact"])
            .contains("seed")
    );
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
    let daemons: Vec<_> = others
        .iter()
        .map(|e| start_daemon(e.home.path(), &[&d1.contact]))
        .collect();

    let key = owner.work.path().join("pub.key");
    owner.ok(&["keygen", key.to_str().unwrap()]);
    let published = owner.ok(&[
        "publish",
        &root,
        "--seed",
        &d1.contact,
        "--k",
        "3",
        "--n",
        "6",
        "--i-have-the-rights",
        "--sign",
        key.to_str().unwrap(),
    ]);
    assert!(published.contains("k=3 n=6"), "{published}");
    assert!(published.contains("signers     1"), "{published}");
    // fragments really landed on the other machines
    let frag_files: usize = std::iter::once(first.home.path())
        .chain(others.iter().map(|e| e.home.path()))
        .map(|h| count_files(&h.join("fragments")))
        .sum();
    assert!(frag_files > 0, "no fragments were stored anywhere");
    drop(daemons);
}

// ───────────────────────────── quantization ─────────────────────────────

fn f16_model(e: &Env) -> PathBuf {
    let dir = e.work.path().join("f16model");
    std::fs::create_dir_all(&dir).unwrap();
    let f16_bytes = |n: usize, seed: u64| -> Vec<u8> {
        let mut rng = ws_telemetry::stats::Rng::new(seed);
        (0..n)
            .flat_map(|_| half::f16::from_f32((rng.unit() as f32 - 0.5) * 0.1).to_le_bytes())
            .collect()
    };
    let t = |name, rows: u64, cols: u64, seed| StTensor {
        name,
        dtype: "F16",
        shape: vec![rows, cols],
        data: f16_bytes((rows * cols) as usize, seed),
    };
    let norm = StTensor {
        name: "norm",
        dtype: "F32",
        shape: vec![64],
        data: (0..64).flat_map(|i| (i as f32).to_le_bytes()).collect(),
    };
    std::fs::write(
        dir.join("model.safetensors"),
        safetensors(&[t("attn", 64, 128, 1), t("mlp", 128, 128, 2), norm], &[]),
    )
    .unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
    dir
}

#[test]
fn quantize_produces_a_valid_gguf_variant() {
    let e = env();
    let dir = f16_model(&e);
    let out = e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "src",
        "--revision",
        "f16",
    ]);
    let src_root = root_of(&out);
    let gguf_path = e.work.path().join("out/model-q4_0.gguf");
    let q = e.ok(&[
        "quantize",
        "src",
        "--format",
        "q4_0",
        "--out",
        gguf_path.to_str().unwrap(),
    ]);
    assert!(q.contains("variant of"), "{q}");
    assert!(q.contains("2×Q4_0") && q.contains("1×F32"), "{q}");

    // the file is a real GGUF that the independent parser understands
    let bytes = std::fs::read(&gguf_path).unwrap();
    let p = ws_core::format::parse_gguf(&bytes[..], bytes.len() as u64, "q").unwrap();
    assert_eq!(p.family.as_deref(), Some("llama"));
    let attn = p.tensors.iter().find(|t| t.name == "attn").unwrap();
    assert_eq!(
        (attn.dtype.as_str(), attn.shape.clone()),
        ("Q4_0", vec![64, 128])
    );
    // roughly a quarter the F16 size, as 4.5 bits/weight promises
    let src_size = std::fs::metadata(dir.join("model.safetensors"))
        .unwrap()
        .len() as f64;
    assert!(
        (bytes.len() as f64) < src_size * 0.35,
        "{} vs {src_size}",
        bytes.len()
    );

    // it is registered as a variant of the source, and is itself verifiable
    let show = e.ok(&["show", "src-quant@q4_0", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&show).unwrap();
    assert_eq!(v["manifest"]["base"]["manifest"], src_root);
    assert_eq!(v["manifest"]["base"]["relation"], "variant");
    assert!(
        e.ok(&["verify", "src-quant@q4_0"])
            .contains("result      ok")
    );
    assert!(
        e.ok(&["show", "src-quant@q4_0", "--tensors"])
            .contains("[Q4_0]")
    );

    // bad inputs
    assert!(
        e.fail(&[
            "quantize",
            "src",
            "--format",
            "q9",
            "--out",
            gguf_path.to_str().unwrap()
        ])
        .contains("unknown format")
    );
    assert!(
        e.fail(&["quantize", "src", "--out", gguf_path.to_str().unwrap()])
            .contains("--format or --budget")
    );
}

#[test]
fn mixed_precision_budget_is_respected_and_beats_uniform_q4_on_error() {
    let e = env();
    let dir = f16_model(&e);
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "src",
        "--revision",
        "f16",
    ]);
    let size = |fmt: &str| {
        let p = e.work.path().join(format!("{fmt}.gguf"));
        e.ok(&[
            "quantize",
            "src",
            "--format",
            fmt,
            "--out",
            p.to_str().unwrap(),
        ]);
        std::fs::metadata(p).unwrap().len()
    };
    let (q4, q8) = (size("q4_0"), size("q8_0"));
    let budget = (q4 + q8) / 2;
    let mixed_path = e.work.path().join("mixed.gguf");
    let out = e.ok(&[
        "quantize",
        "src",
        "--budget",
        &budget.to_string(),
        "--out",
        mixed_path.to_str().unwrap(),
    ]);
    let mixed = std::fs::metadata(&mixed_path).unwrap().len();
    assert!(
        mixed <= budget + 4096,
        "mixed file {mixed} exceeds budget {budget}\n{out}"
    ); // GGUF header/alignment overhead
    assert!(
        mixed > q4,
        "a larger budget must buy more precision: {mixed} vs {q4}"
    );
    // an impossible budget fails cleanly
    assert!(
        e.fail(&[
            "quantize",
            "src",
            "--budget",
            "100",
            "--out",
            mixed_path.to_str().unwrap()
        ])
        .starts_with("error:")
    );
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
                let name: &'static str = Box::leak(
                    format!("model.layers.{l}.mlp.experts.{x}.{role}.weight").into_boxed_str(),
                );
                let bytes =
                    random_bytes((rows * 16 * 2) as usize, (l * 100 + x * 10) as u64 + rows);
                data.insert(name, bytes.clone());
                tensors.push(StTensor {
                    name,
                    dtype: "F16",
                    shape: vec![rows, 16],
                    data: bytes,
                });
            }
        }
    }
    tensors.push(StTensor {
        name: "model.layers.0.self_attn.q_proj.weight",
        dtype: "F16",
        shape: vec![4, 4],
        data: random_bytes(32, 1),
    });
    std::fs::write(dir.join("model.safetensors"), safetensors(&tensors, &[])).unwrap();
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "moe",
        "--revision",
        "hf",
    ]);
    let pack = e.work.path().join("hf.expertpack");
    let out = e.ok(&[
        "expertpack",
        "build",
        "moe@hf",
        "--out",
        pack.to_str().unwrap(),
    ]);
    assert!(out.contains("experts     6"), "{out}");
    assert!(
        e.ok(&["expertpack", "verify", pack.to_str().unwrap()])
            .contains("verified    6")
    );
    let r = ws_moe::pack::PackReader::open_buffered(&pack).unwrap();
    let mut buf = r.buffer();
    let payload = r
        .read(ws_moe::ExpertKey::new(1, 2), &mut buf)
        .unwrap()
        .to_vec();
    let parts = r.parts(ws_moe::ExpertKey::new(1, 2), &payload).unwrap();
    assert_eq!(parts.len(), 3);
    assert_eq!(
        parts[0].1,
        &data["model.layers.1.mlp.experts.2.gate_proj.weight"][..],
        "bytes survive verbatim, gate first"
    );
    assert_eq!(parts[2].0.role, ws_moe::naming::Role::Down);
    assert!(
        e.ok(&[
            "expertpack",
            "bench",
            pack.to_str().unwrap(),
            "--rounds",
            "2"
        ])
        .contains("buffered")
    );

    // GGUF layout: experts stacked as the outermost axis
    let gdir = e.work.path().join("gmoe");
    std::fs::create_dir_all(&gdir).unwrap();
    let experts = 4u64;
    let (inner, rows) = (32u64, 3u64);
    let stacked = random_bytes((inner * rows * experts * 4) as usize, 9);
    let gt = |name, d: Vec<u8>| GgufTensor {
        name,
        ggml_type: 0,
        dims: vec![inner, rows, experts],
        data: d,
    };
    std::fs::write(
        gdir.join("m.gguf"),
        gguf(
            &[
                gt("blk.0.ffn_gate_exps.weight", stacked.clone()),
                gt("blk.0.ffn_up_exps.weight", random_bytes(stacked.len(), 10)),
                gt(
                    "blk.0.ffn_down_exps.weight",
                    random_bytes(stacked.len(), 11),
                ),
            ],
            &[("general.architecture", "qwen2moe")],
            &[],
            32,
        ),
    )
    .unwrap();
    e.ok(&[
        "import",
        gdir.to_str().unwrap(),
        "--name",
        "gmoe",
        "--revision",
        "g",
    ]);
    let gpack = e.work.path().join("g.expertpack");
    assert!(
        e.ok(&[
            "expertpack",
            "build",
            "gmoe@g",
            "--out",
            gpack.to_str().unwrap()
        ])
        .contains("experts     4")
    );
    let r = ws_moe::pack::PackReader::open_buffered(&gpack).unwrap();
    let mut buf = r.buffer();
    let payload = r
        .read(ws_moe::ExpertKey::new(0, 2), &mut buf)
        .unwrap()
        .to_vec();
    let slice = (inner * rows * 4) as usize;
    assert_eq!(
        r.parts(ws_moe::ExpertKey::new(0, 2), &payload).unwrap()[0].1,
        &stacked[2 * slice..3 * slice],
        "expert 2 is the third slice of the stack"
    );

    // a model with no experts is rejected clearly
    let plain = f16_model(&e);
    e.ok(&[
        "import",
        plain.to_str().unwrap(),
        "--name",
        "dense",
        "--revision",
        "d",
    ]);
    assert!(
        e.fail(&[
            "expertpack",
            "build",
            "dense@d",
            "--out",
            gpack.to_str().unwrap()
        ])
        .contains("no expert tensors")
    );
}

// ───────────────────────────── planning ─────────────────────────────

fn llama_like_model(e: &Env) -> PathBuf {
    let dir = e.work.path().join("llama");
    std::fs::create_dir_all(&dir).unwrap();
    let f16 = |n: usize, seed: u64| -> Vec<u8> {
        let mut rng = ws_telemetry::stats::Rng::new(seed);
        (0..n)
            .flat_map(|_| half::f16::from_f32((rng.unit() as f32 - 0.5) * 0.1).to_le_bytes())
            .collect()
    };
    let t = |name, seed| StTensor {
        name,
        dtype: "F16",
        shape: vec![256, 256],
        data: f16(256 * 256, seed),
    };
    std::fs::write(
        dir.join("model.safetensors"),
        safetensors(&[t("a", 1), t("b", 2), t("c", 3)], &[]),
    )
    .unwrap();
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
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "tiny",
        "--revision",
        "f16",
    ]);
    let q = e.work.path().join("tiny-q4.gguf");
    e.ok(&[
        "quantize",
        "tiny@f16",
        "--format",
        "q4_0",
        "--out",
        q.to_str().unwrap(),
        "--name",
        "tiny",
        "--revision",
        "q4_0",
    ]);
    let hw = write_hw(&e, "NVIDIA GeForce RTX 4090", 24564);
    let hw = hw.to_str().unwrap();

    // both variants are discovered; for a model this small, fixed per-layer
    // overhead dominates, so q4 is ~1% faster and not worth 5% of quality
    let out = e.ok(&[
        "plan",
        "tiny@f16",
        "--profile",
        "max-speed",
        "--hardware",
        hw,
        "--json",
    ]);
    let plan: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(plan["chosen"]["variant"], "tiny@f16", "{out}");
    let alts = plan["alternatives"].as_array().unwrap();
    let q4 = alts
        .iter()
        .find(|a| a["variant"] == "tiny@q4_0")
        .unwrap_or_else(|| panic!("q4 variant not considered: {out}"));
    assert!(q4["quality"].as_f64().unwrap() < 1.0);
    let (tq, tf) = (
        q4["decode_tps"].as_f64().unwrap(),
        plan["chosen"]["decode_tps"].as_f64().unwrap(),
    );
    assert!(tq >= tf && tq < tf * 1.05, "q4 {tq} vs f16 {tf}");

    // a floor above q4's estimated quality rejects it, with the reason on record
    let out = e.ok(&[
        "plan",
        "tiny@f16",
        "--profile",
        "max-speed",
        "--hardware",
        hw,
        "--quality-floor",
        "0.99",
        "--json",
    ]);
    let plan: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(
        plan["rejected"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r[0] == "tiny@q4_0" && r[1].as_str().unwrap().contains("floor")),
        "{out}"
    );

    // a measured quality replaces the estimate (and is reflected in the plan)
    let out = e.ok(&[
        "plan",
        "tiny@f16",
        "--hardware",
        hw,
        "--quality",
        "tiny@q4_0=0.5",
        "--json",
    ]);
    let plan: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(
        plan["rejected"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r[0] == "tiny@q4_0"),
        "q4 measured at 0.5 is below every floor: {out}"
    );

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
    let t = StTensor {
        name: "w",
        dtype: "F16",
        shape: vec![64, 64],
        data: random_bytes(64 * 64 * 2, 1),
    };
    std::fs::write(dir.join("m.safetensors"), safetensors(&[t], &[])).unwrap();
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "nometa",
        "--revision",
        "1",
    ]);
    let hw = write_hw(&e, "", 0);
    let err = e.fail(&["plan", "nometa", "--hardware", hw.to_str().unwrap()]);
    assert!(err.contains("does not say its layers"), "{err}");
    // supplying the facts works
    let ok = e.ok(&[
        "plan",
        "nometa",
        "--hardware",
        hw.to_str().unwrap(),
        "--layers",
        "2",
        "--kv-heads",
        "2",
        "--head-dim",
        "32",
    ]);
    assert!(ok.contains("cpu/16c"), "{ok}");
    assert!(
        e.fail(&[
            "plan",
            "nometa",
            "--profile",
            "bogus",
            "--hardware",
            hw.to_str().unwrap()
        ])
        .contains("unknown profile")
    );
    assert!(
        e.fail(&[
            "plan",
            "nometa",
            "--quality",
            "oops",
            "--layers",
            "1",
            "--kv-heads",
            "1",
            "--head-dim",
            "1",
            "--hardware",
            hw.to_str().unwrap()
        ])
        .contains("name=value")
    );
    // an impossible floor yields a clear failure, not a bad plan
    assert!(
        e.fail(&[
            "plan",
            "nometa",
            "--quality-floor",
            "1.5",
            "--layers",
            "2",
            "--kv-heads",
            "2",
            "--head-dim",
            "32",
            "--hardware",
            hw.to_str().unwrap()
        ])
        .contains("no runnable configuration")
    );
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
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "tiny",
        "--revision",
        "f16",
    ]);
    assert!(
        e.ok(&["plan", "tiny", "--hardware", p.to_str().unwrap()])
            .contains("→")
    );
}

// ───────────────────────────── foundry & capsules ─────────────────────────────

#[test]
fn the_lever_registry_reports_honest_coverage() {
    let e = env();
    let all = e.ok(&["levers"]);
    assert!(all.contains("of 120)"), "{}", all.lines().next().unwrap());
    let implemented = e.ok(&["levers", "--filter", "implemented"]);
    assert!(implemented.contains("ws-moe::pack") && implemented.contains("ws-quant::alloc"));
    assert!(
        !implemented.contains("○"),
        "no planned lever may appear under 'implemented'"
    );
    let planned = e.ok(&["levers", "--filter", "planned"]);
    assert!(
        !planned.contains("●"),
        "nothing implemented appears under 'planned' (and with every lever now at least partial, the list may be empty)"
    );
    let v: serde_json::Value = serde_json::from_str(&e.ok(&["levers", "--json"])).unwrap();
    let c = &v["coverage"];
    let total: u64 = ["implemented", "partial", "planned", "out_of_scope"]
        .iter()
        .map(|k| c[k].as_u64().unwrap())
        .sum();
    assert_eq!(total, 120);
    assert_eq!(v["levers"].as_array().unwrap().len(), 120);
    assert!(
        e.fail(&["levers", "--filter", "nonsense"])
            .contains("unknown filter")
    );
}

fn moe_model(e: &Env) -> PathBuf {
    let dir = e.work.path().join("moe-foundry");
    std::fs::create_dir_all(&dir).unwrap();
    let mut tensors = Vec::new();
    for x in 0..4 {
        for role in ["gate_proj", "up_proj", "down_proj"] {
            let name: &'static str =
                Box::leak(format!("model.layers.0.mlp.experts.{x}.{role}.weight").into_boxed_str());
            tensors.push(StTensor {
                name,
                dtype: "F16",
                shape: vec![32, 32],
                data: random_bytes(32 * 32 * 2, x as u64),
            });
        }
    }
    for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        let name: &'static str =
            Box::leak(format!("model.layers.0.self_attn.{p}.weight").into_boxed_str());
        tensors.push(StTensor {
            name,
            dtype: "F16",
            shape: vec![32, 32],
            data: random_bytes(32 * 32 * 2, 9),
        });
    }
    std::fs::write(dir.join("model.safetensors"), safetensors(&tensors, &[])).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"mixtral","num_hidden_layers":1,"num_attention_heads":8,"num_key_value_heads":2,"num_local_experts":4,"num_experts_per_tok":2}"#).unwrap();
    dir
}

#[test]
fn foundry_analyze_and_per_model_lever_applicability() {
    let e = env();
    let moe = moe_model(&e);
    e.ok(&[
        "import",
        moe.to_str().unwrap(),
        "--name",
        "moe",
        "--revision",
        "1",
    ]);
    let dense = e.work.path().join("dense-foundry");
    std::fs::create_dir_all(&dense).unwrap();
    let mut dt = Vec::new();
    for p in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ] {
        let name: &'static str = Box::leak(format!("model.layers.0.{p}.weight").into_boxed_str());
        dt.push(StTensor {
            name,
            dtype: "F16",
            shape: vec![32, 32],
            data: random_bytes(32 * 32 * 2, 5),
        });
    }
    std::fs::write(dense.join("model.safetensors"), safetensors(&dt, &[])).unwrap();
    std::fs::write(dense.join("config.json"), r#"{"model_type":"llama","num_hidden_layers":1,"num_attention_heads":8,"num_key_value_heads":8}"#).unwrap();
    e.ok(&[
        "import",
        dense.to_str().unwrap(),
        "--name",
        "dense",
        "--revision",
        "1",
    ]);

    let a = e.ok(&["foundry", "analyze", "moe"]);
    assert!(
        a.contains("Moe") && a.contains("4 experts") && a.contains("Gqa"),
        "{a}"
    );
    let d = e.ok(&["foundry", "analyze", "dense"]);
    assert!(
        d.contains("Dense")
            && !d
                .lines()
                .any(|l| l.starts_with("ffn") && l.contains("experts")),
        "{d}"
    );

    let for_moe = e.ok(&["levers", "--for", "moe"]);
    let for_dense = e.ok(&["levers", "--for", "dense"]);
    assert!(
        for_moe.contains("Complete contiguous (layer, expert) ExecutionPack"),
        "MoE levers apply to the MoE model"
    );
    assert!(
        !for_dense.contains("Complete contiguous (layer, expert) ExecutionPack"),
        "…and not to a dense one"
    );
    assert!(for_dense.contains("apply to this model on this machine"));
}

#[test]
fn foundry_tune_reports_honestly_and_capsules_flow_end_to_end() {
    let e = env();
    let dir = f16_model(&e);
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "m",
        "--revision",
        "1",
    ]);
    let key = e.work.path().join("pub.key");
    let out = e.ok(&["keygen", key.to_str().unwrap()]);
    let public = out
        .lines()
        .find_map(|l| l.strip_prefix("public key  "))
        .unwrap()
        .trim()
        .to_string();

    let t = e.ok(&[
        "foundry", "tune", "m", "--format", "q4_0", "--rounds", "4", "--rows", "256", "--cols",
        "256",
    ]);
    assert!(t.contains("baseline") && t.contains("result"), "{t}");
    // a tuned win (or the honest absence of one) never publishes without a key
    assert!(!t.contains("registered"));

    // author a recipe by hand, sign it, publish it, select it, revoke it
    let model_root = {
        let list: serde_json::Value = serde_json::from_str(&e.ok(&["list", "--json"])).unwrap();
        list[0]["root"].as_str().unwrap().to_string()
    };
    let recipe = serde_json::json!({
        "schema": 1, "model": model_root, "blueprint": "00".repeat(32), "family": "gqa", "model_core": "cpu-q4_0", "target": "decode",
        "weight_repr": "Q4_0", "config": {"kernel": {"threads": 4, "rows_per_task": 32}},
        "compat": {"hardware": [], "min_ram_bytes": 0, "min_vram_bytes": 0, "min_cores": 1, "os": [], "runtimes": []},
        "evidence": {"workload": "w", "hardware_label": "cpu/1c", "metrics": {}, "speedup": {"ratio": 1.8, "ci_low": 1.6, "ci_high": 2.0, "significant": true, "pairs": 12}, "quality": 0.97, "samples": 12},
        "created_unix": 5, "tool": "test", "fallback": null
    });
    let recipe_path = e.work.path().join("recipe.json");
    std::fs::write(&recipe_path, recipe.to_string()).unwrap();
    let signed_path = e.work.path().join("signed.json");
    e.ok(&[
        "capsule",
        "sign",
        recipe_path.to_str().unwrap(),
        "--key",
        key.to_str().unwrap(),
        "--out",
        signed_path.to_str().unwrap(),
    ]);

    let wrong = Keypair_hex();
    assert!(
        e.fail(&[
            "capsule",
            "publish",
            signed_path.to_str().unwrap(),
            "--trust",
            &wrong
        ])
        .contains("signature")
    );
    let reg = e.ok(&[
        "capsule",
        "publish",
        signed_path.to_str().unwrap(),
        "--trust",
        &public,
    ]);
    let id = reg.trim().strip_prefix("registered  ").unwrap().to_string();
    assert!(e.ok(&["capsule", "list"]).contains(&id[..12]));
    assert!(
        e.ok(&["capsule", "show", &id[..10]])
            .contains("\"weight_repr\": \"Q4_0\"")
    );

    let hw = write_hw(&e, "", 0);
    let hw = hw.to_str().unwrap();
    let sel = e.ok(&[
        "capsule",
        "select",
        "m",
        "--trust",
        &public,
        "--hardware",
        hw,
    ]);
    assert!(sel.contains(&id) && sel.contains("\"threads\":4"), "{sel}");
    // an untrusted selector sees nothing usable
    assert!(
        e.ok(&[
            "capsule",
            "select",
            "m",
            "--trust",
            &wrong,
            "--hardware",
            hw
        ])
        .contains("none usable")
    );

    e.ok(&["capsule", "revoke", &id[..10], "--reason", "regression"]);
    assert!(e.ok(&["capsule", "list"]).contains("REVOKED: regression"));
    assert!(
        e.ok(&[
            "capsule",
            "select",
            "m",
            "--trust",
            &public,
            "--hardware",
            hw
        ])
        .contains("none usable")
    );

    // a recipe smuggling a command is refused at signing time
    let mut evil = recipe.clone();
    evil["config"] = serde_json::json!({"command": "rm -rf /"});
    let evil_path = e.work.path().join("evil.json");
    std::fs::write(&evil_path, evil.to_string()).unwrap();
    assert!(
        e.fail(&[
            "capsule",
            "sign",
            evil_path.to_str().unwrap(),
            "--key",
            key.to_str().unwrap(),
            "--out",
            signed_path.to_str().unwrap()
        ])
        .contains("executable-looking")
    );
}

#[allow(non_snake_case)]
fn Keypair_hex() -> String {
    ws_core::Keypair::generate().public().to_hex()
}

// ───────────────────────────── deltas ─────────────────────────────

fn finetune_pair(e: &Env) -> (PathBuf, PathBuf) {
    let make = |dir: &Path, eps: f32| {
        std::fs::create_dir_all(dir).unwrap();
        let mut rng = ws_telemetry::stats::Rng::new(42);
        let mut t = |name: &'static str, rows: u64, cols: u64| {
            let data: Vec<u8> = (0..rows * cols)
                .flat_map(|_| {
                    let w = (rng.unit() as f32 - 0.5) * 0.1;
                    // the fine-tune nudges each weight by up to ±eps (relative)
                    let nudge = 1.0 + (rng.unit() as f32 - 0.5) * 2.0 * eps; // always drawn, so both models share one random stream
                    half::f16::from_f32(w * nudge).to_le_bytes()
                })
                .collect();
            StTensor {
                name,
                dtype: "F16",
                shape: vec![rows, cols],
                data,
            }
        };
        // the same random stream is consumed identically so only the nudge differs
        let a = t("model.layers.0.self_attn.q_proj.weight", 128, 128);
        let b = t("model.layers.0.mlp.up_proj.weight", 256, 128);
        std::fs::write(
            dir.join("model.safetensors"),
            safetensors(&[a, b], &[("format", "pt")]),
        )
        .unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
    };
    let (base, ft) = (
        e.work.path().join("delta-base"),
        e.work.path().join("delta-ft"),
    );
    make(&base, 0.0);
    make(&ft, 0.0015);
    (base, ft)
}

#[test]
fn a_fine_tune_ships_as_a_small_delta_and_rebuilds_bit_for_bit() {
    let e = env();
    let (base, ft) = finetune_pair(&e);
    e.ok(&[
        "import",
        base.to_str().unwrap(),
        "--name",
        "base",
        "--revision",
        "1",
    ]);
    let out = e.ok(&[
        "import",
        ft.to_str().unwrap(),
        "--name",
        "ft",
        "--revision",
        "1",
    ]);
    let ft_root = root_of(&out);

    let delta = e.work.path().join("ft.wsdp");
    let created = e.ok(&[
        "delta",
        "create",
        "base",
        "ft",
        "--out",
        delta.to_str().unwrap(),
    ]);
    assert!(created.contains("2 as deltas"), "{created}");
    let target_size = std::fs::metadata(ft.join("model.safetensors"))
        .unwrap()
        .len()
        + std::fs::metadata(ft.join("config.json")).unwrap().len();
    let delta_size = std::fs::metadata(&delta).unwrap().len();
    assert!(
        delta_size < target_size * 7 / 10,
        "delta {delta_size} B vs target {target_size} B"
    );

    let rebuilt = e.work.path().join("rebuilt");
    e.ok(&[
        "delta",
        "apply",
        "base",
        delta.to_str().unwrap(),
        "--out",
        rebuilt.to_str().unwrap(),
    ]);
    for f in ["model.safetensors", "config.json"] {
        assert_eq!(
            std::fs::read(rebuilt.join(f)).unwrap(),
            std::fs::read(ft.join(f)).unwrap(),
            "{f} must be bit-identical"
        );
    }

    // registering links the rebuilt files and verifies against the original manifest
    let reg = e.ok(&[
        "delta",
        "apply",
        "base",
        delta.to_str().unwrap(),
        "--out",
        rebuilt.to_str().unwrap(),
        "--register",
    ]);
    assert!(reg.contains(&ft_root), "{reg}");
    assert!(e.ok(&["verify", &ft_root[..12]]).contains("result      ok"));
}

#[test]
fn corrupt_or_foreign_deltas_are_rejected() {
    let e = env();
    let (base, ft) = finetune_pair(&e);
    e.ok(&[
        "import",
        base.to_str().unwrap(),
        "--name",
        "base",
        "--revision",
        "1",
    ]);
    e.ok(&[
        "import",
        ft.to_str().unwrap(),
        "--name",
        "ft",
        "--revision",
        "1",
    ]);
    let delta = e.work.path().join("ft.wsdp");
    e.ok(&[
        "delta",
        "create",
        "base",
        "ft",
        "--out",
        delta.to_str().unwrap(),
    ]);
    let out = e.work.path().join("out");

    // flip a byte in the blob area: the end-to-end hash must catch it
    let mut bytes = std::fs::read(&delta).unwrap();
    let n = bytes.len();
    bytes[n - 100] ^= 0xFF;
    let bad = e.work.path().join("bad.wsdp");
    std::fs::write(&bad, &bytes).unwrap();
    assert!(
        !e.run(&[
            "delta",
            "apply",
            "base",
            bad.to_str().unwrap(),
            "--out",
            out.to_str().unwrap()
        ])
        .status
        .success()
    );
    // not a delta at all
    let junk = e.work.path().join("junk");
    std::fs::write(&junk, b"hello").unwrap();
    assert!(
        e.fail(&[
            "delta",
            "apply",
            "base",
            junk.to_str().unwrap(),
            "--out",
            out.to_str().unwrap()
        ])
        .contains("not a WeightSwarm delta")
    );
    // applied to the wrong base the result cannot match the manifest
    e.ok(&[
        "import",
        e.work
            .path()
            .join("model")
            .to_str()
            .map(|_| f16_model(&e))
            .unwrap()
            .to_str()
            .unwrap(),
        "--name",
        "other",
        "--revision",
        "1",
    ]);
    assert!(
        !e.run(&[
            "delta",
            "apply",
            "other",
            delta.to_str().unwrap(),
            "--out",
            out.to_str().unwrap()
        ])
        .status
        .success()
    );
}

#[test]
fn run_generates_text_from_a_stored_llama_model() {
    use ws_runtime::loader::Scheme;
    use ws_runtime::testing::{random_tensors, tiny_config};
    let e = env();
    let corpus = "the quick brown fox jumps over the lazy dog. the dog barks; the fox runs away. "
        .repeat(10);
    let tok = ws_runtime::Tokenizer::train(&corpus, 180, &["<|endoftext|>"]).unwrap();
    let cfg = ws_runtime::Config {
        vocab: tok.vocab_size(),
        ..tiny_config()
    };
    let set = random_tensors(&cfg, 5, Scheme::Hf);
    let dir = e.work.path().join("llama");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), set.safetensors("F32")).unwrap();
    std::fs::write(dir.join("tokenizer.json"), tok.to_hf_json()).unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"vocab_size":{},"hidden_size":{},"num_hidden_layers":{},"num_attention_heads":{},"num_key_value_heads":{},"intermediate_size":{},"max_position_embeddings":256}}"#,
            cfg.vocab, cfg.dim, cfg.layers, cfg.heads, cfg.kv_heads, cfg.ffn
        ),
    )
    .unwrap();
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "tiny",
        "--revision",
        "r1",
    ]);

    let args = [
        "run",
        "tiny",
        "--prompt",
        "the quick brown fox",
        "--max-new",
        "16",
        "--temperature",
        "0",
    ];
    let plain = e.ok(&args);
    assert!(plain.contains("loaded"), "{plain}");
    assert!(
        plain.contains("the quick brown fox"),
        "the prompt is echoed before the continuation"
    );
    // deterministic: same command, same text
    let body = |s: &str| {
        s.lines()
            .filter(|l| !l.starts_with("loaded"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(body(&e.ok(&args)), body(&plain));
    // speculative decoding must not change greedy output
    let mut spec_args = args.to_vec();
    spec_args.extend(["--speculative", "4"]);
    let last_line = |s: &str| s.lines().last().unwrap().to_string();
    assert_eq!(last_line(&e.ok(&spec_args)), last_line(&plain));
    // quantized KV and weights run (numbers differ, but it must work)
    let mut q = args.to_vec();
    q.extend(["--quantize", "q8_0", "--kv", "q8_0"]);
    assert!(e.ok(&q).contains("the quick brown fox"));
    // streaming layers on demand within a small budget gives the identical text
    let mut streamed = args.to_vec();
    streamed.extend(["--stream-budget", "100KiB", "--prefetch", "2"]);
    let out = e.ok(&streamed);
    assert!(out.contains("streaming"), "{out}");
    let text = |s: &str| {
        s.lines()
            .filter(|l| !l.starts_with("loaded") && !l.starts_with("streaming"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(text(&out), text(&plain));
    // FP8 KV caches run, as does serving at one precision while upgrading the layers to another
    for kv in ["fp8", "fp8_e5m2"] {
        let mut f = args.to_vec();
        f.extend(["--kv", kv]);
        assert!(e.ok(&f).contains("the quick brown fox"), "--kv {kv}");
    }
    let mut up = args.to_vec();
    up.extend(["--quantize", "q4_0", "--upgrade-precision", "q8_0"]);
    let out = e.ok(&up);
    assert!(
        out.contains("precision") && out.contains("the quick brown fox"),
        "{out}"
    );
    // draft heads: trained on the model's own text, then used; the text must not change
    let heads = e.work.path().join("heads.bin");
    let trained = e.ok(&[
        "train-heads",
        "tiny",
        "--out",
        heads.to_str().unwrap(),
        "--num-heads",
        "2",
        "--samples",
        "10",
        "--length",
        "20",
        "--epochs",
        "2",
    ]);
    assert!(
        trained.contains("trained 2 heads") && heads.exists(),
        "{trained}"
    );
    let mut med = args.to_vec();
    med.extend(["--medusa", heads.to_str().unwrap(), "--medusa-gamma", "2"]);
    assert_eq!(last_line(&e.ok(&med)), last_line(&plain));
    std::fs::write(&heads, b"not a heads file").unwrap();
    assert!(e.fail(&med).contains("heads"));
    assert!(
        e.fail(&[
            "run",
            "tiny",
            "--prompt",
            "x",
            "--upgrade-precision",
            "q9_9"
        ])
        .contains("upgrade-precision")
    );
    // useful errors
    assert!(
        e.fail(&["run", "tiny", "--prompt", "x", "--kv", "bogus"])
            .contains("--kv")
    );
    assert!(
        e.fail(&["run", "tiny", "--prompt", "x", "--quantize", "q9_9"])
            .contains("unknown quantization")
    );
}

#[test]
fn serve_answers_openai_style_requests_for_a_stored_model() {
    use std::io::{BufRead, BufReader, Read, Write};
    use ws_runtime::loader::Scheme;
    use ws_runtime::testing::{random_tensors, tiny_config};
    let e = env();
    let corpus = "the quick brown fox jumps over the lazy dog. ".repeat(12);
    let tok = ws_runtime::Tokenizer::train(&corpus, 180, &["<|endoftext|>"]).unwrap();
    let cfg = ws_runtime::Config {
        vocab: tok.vocab_size(),
        ..tiny_config()
    };
    let dir = e.work.path().join("llama-serve");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("model.safetensors"),
        random_tensors(&cfg, 6, Scheme::Hf).safetensors("F32"),
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer.json"), tok.to_hf_json()).unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!(r#"{{"vocab_size":{},"hidden_size":{},"num_hidden_layers":{},"num_attention_heads":{},"num_key_value_heads":{},"intermediate_size":{}}}"#, cfg.vocab, cfg.dim, cfg.layers, cfg.heads, cfg.kv_heads, cfg.ffn),
    )
    .unwrap();
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "srv",
        "--revision",
        "r1",
    ]);

    let mut child = Command::new(env!("CARGO_BIN_EXE_weightswarm"))
        .env("WEIGHTSWARM_NO_BT", "1")
        .env("WEIGHTSWARM_SEEDS", "none")
        .arg("--home")
        .arg(e.home.path())
        .args([
            "serve",
            "srv",
            "--addr",
            "127.0.0.1:0",
            "--api-key",
            "k3y",
            "--name",
            "tiny-test",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let addr = loop {
        let l = lines.next().expect("server printed its address").unwrap();
        if let Some(rest) = l.strip_prefix("listening   http://") {
            break rest.split_whitespace().next().unwrap().to_string();
        }
    };
    let http = |req: String| -> String {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    };
    let body = r#"{"prompt":"the quick","max_tokens":6,"temperature":0}"#;
    let post = |auth: &str| {
        http(format!(
            "POST /v1/completions HTTP/1.1\r\nhost: x\r\n{auth}content-length: {}\r\n\r\n{body}",
            body.len()
        ))
    };
    assert!(post("").starts_with("HTTP/1.1 401"));
    let ok = post("authorization: Bearer k3y\r\n");
    assert!(ok.starts_with("HTTP/1.1 200"), "{ok}");
    assert!(
        ok.contains("\"model\":\"tiny-test\"") && ok.contains("text_completion"),
        "{ok}"
    );
    assert!(http("GET /health HTTP/1.1\r\nhost: x\r\n\r\n".into()).starts_with("HTTP/1.1 200"));
    child.kill().unwrap();
    child.wait().unwrap();
}

#[test]
fn serve_offers_several_models_and_a_cascade() {
    use std::io::{BufRead, BufReader, Read, Write};
    use ws_runtime::loader::Scheme;
    use ws_runtime::testing::{random_tensors, tiny_config};
    let e = env();
    let corpus = "the quick brown fox jumps over the lazy dog. ".repeat(12);
    let tok = ws_runtime::Tokenizer::train(&corpus, 180, &["<|endoftext|>"]).unwrap();
    let cfg = ws_runtime::Config {
        vocab: tok.vocab_size(),
        ..tiny_config()
    };
    for (name, seed) in [("one", 6), ("two", 7)] {
        let dir = e.work.path().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("model.safetensors"),
            random_tensors(&cfg, seed, Scheme::Hf).safetensors("F32"),
        )
        .unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok.to_hf_json()).unwrap();
        std::fs::write(
            dir.join("config.json"),
            format!(r#"{{"vocab_size":{},"hidden_size":{},"num_hidden_layers":{},"num_attention_heads":{},"num_key_value_heads":{},"intermediate_size":{}}}"#, cfg.vocab, cfg.dim, cfg.layers, cfg.heads, cfg.kv_heads, cfg.ffn),
        )
        .unwrap();
        e.ok(&[
            "import",
            dir.to_str().unwrap(),
            "--name",
            name,
            "--revision",
            "r1",
        ]);
    }
    assert!(
        e.fail(&[
            "serve",
            "one",
            "--addr",
            "127.0.0.1:0",
            "--also",
            "two",
            "--cascade",
            "one,zz"
        ])
        .contains("'zz', which is not served")
    );
    let mut child = Command::new(env!("CARGO_BIN_EXE_weightswarm"))
        .env("WEIGHTSWARM_NO_BT", "1")
        .env("WEIGHTSWARM_SEEDS", "none")
        .arg("--home")
        .arg(e.home.path())
        .args([
            "serve",
            "one",
            "--addr",
            "127.0.0.1:0",
            "--also",
            "second=two",
            "--cascade",
            "one,second",
            "--cascade-threshold",
            "1.1",
            "--kv-cache",
            "16MiB",
            "--itl-target-ms",
            "50",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let addr = loop {
        let l = lines.next().expect("server printed its address").unwrap();
        if let Some(rest) = l.strip_prefix("listening   http://") {
            break rest.split_whitespace().next().unwrap().to_string();
        }
    };
    // keep reading, or the server blocks once the pipe is full
    std::thread::spawn(move || lines.for_each(drop));
    let ask = |model: &str| -> String {
        let body =
            format!(r#"{{"model":"{model}","prompt":"the quick","max_tokens":6,"temperature":0}}"#);
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        write!(
            s,
            "POST /v1/completions HTTP/1.1\r\nhost: x\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    };
    let (one, two, auto) = (ask("one"), ask("second"), ask("auto"));
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(
        one.starts_with("HTTP/1.1 200") && one.contains("\"model\":\"one\""),
        "{one}"
    );
    assert!(
        two.starts_with("HTTP/1.1 200") && two.contains("\"model\":\"second\""),
        "{two}"
    );
    assert!(auto.contains("\"answered_by\":\"second\""), "{auto}");
}

#[test]
fn chat_answers_each_line_from_stdin_and_remembers_the_conversation() {
    use std::io::Write;
    use ws_runtime::loader::Scheme;
    use ws_runtime::testing::{random_tensors, tiny_config};
    let e = env();
    let corpus = "the quick brown fox jumps over the lazy dog. ".repeat(12);
    let tok =
        ws_runtime::Tokenizer::train(&corpus, 180, &["<start_of_turn>", "<end_of_turn>"]).unwrap();
    let cfg = ws_runtime::Config {
        vocab: tok.vocab_size(),
        ..tiny_config()
    };
    let dir = e.work.path().join("chatmodel");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("model.safetensors"),
        random_tensors(&cfg, 8, Scheme::Hf).safetensors("F32"),
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer.json"), tok.to_hf_json()).unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!(r#"{{"vocab_size":{},"hidden_size":{},"num_hidden_layers":{},"num_attention_heads":{},"num_key_value_heads":{},"intermediate_size":{}}}"#, cfg.vocab, cfg.dim, cfg.layers, cfg.heads, cfg.kv_heads, cfg.ffn),
    )
    .unwrap();
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "chatty",
        "--revision",
        "r1",
    ]);
    let mut child = Command::new(env!("CARGO_BIN_EXE_weightswarm"))
        .env("WEIGHTSWARM_NO_BT", "1")
        .env("WEIGHTSWARM_SEEDS", "none")
        .arg("--home")
        .arg(e.home.path())
        .args([
            "chat",
            "chatty",
            "--temperature",
            "0",
            "--max-new",
            "6",
            "--system",
            "be brief",
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"the quick\n\nthe lazy dog\n/reset\nthe fox\n/exit\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Gemma format") && stderr.contains("conversation cleared"),
        "{stderr}"
    );
    // three user lines → three replies, each on its own line after the loader's status lines
    let replies = stdout
        .lines()
        .filter(|l| {
            !l.starts_with("model ") && !l.starts_with("loaded") && !l.starts_with("streaming")
        })
        .count();
    assert_eq!(replies, 3, "{stdout}");
    assert!(
        stderr.contains("reused from earlier turns") && !stderr.contains("(0 reused"),
        "turn two must reuse turn one's cache: {stderr}"
    );
}

#[test]
fn check_compares_logits_with_a_reference_and_fails_on_mismatch() {
    use ws_runtime::loader::Scheme;
    use ws_runtime::testing::{random_tensors, tiny_config};
    let e = env();
    let cfg = tiny_config();
    let dir = e.work.path().join("checkmodel");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("model.safetensors"),
        random_tensors(&cfg, 12, Scheme::Hf).safetensors("F32"),
    )
    .unwrap();
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "chk",
        "--revision",
        "r1",
    ]);
    // the first run prints our top logits; feed those back as the "reference"
    let out = e.ok(&[
        "check", "chk", "--tokens", "1,2,3,4", "--heads", "4", "--top", "5",
    ]);
    let top: Vec<(u64, f64)> = out
        .lines()
        .filter(|l| l.starts_with("  "))
        .map(|l| {
            let mut it = l.split_whitespace();
            (
                it.next().unwrap().parse().unwrap(),
                it.next().unwrap().parse().unwrap(),
            )
        })
        .collect();
    assert_eq!(top.len(), 5);
    let good = e.work.path().join("good.json");
    std::fs::write(&good, serde_json::json!({"top": top}).to_string()).unwrap();
    let ok = e.ok(&[
        "check",
        "chk",
        "--tokens",
        "1,2,3,4",
        "--heads",
        "4",
        "--expect",
        good.to_str().unwrap(),
        "--tolerance",
        "0.001",
    ]);
    assert!(
        ok.contains("top-1 matches") && ok.trim_end().ends_with("ok"),
        "{ok}"
    );
    // a reference that disagrees fails the command
    let bad = e.work.path().join("bad.json");
    std::fs::write(
        &bad,
        serde_json::json!({"top": top.iter().map(|(t, l)| (*t, l + 1.0)).collect::<Vec<_>>()})
            .to_string(),
    )
    .unwrap();
    assert!(
        e.fail(&[
            "check",
            "chk",
            "--tokens",
            "1,2,3,4",
            "--heads",
            "4",
            "--expect",
            bad.to_str().unwrap()
        ])
        .contains("does not match")
    );
    assert!(
        e.fail(&["check", "chk", "--tokens", "9999", "--heads", "4"])
            .contains("vocabulary")
    );
}

#[test]
fn an_imported_lora_adapter_changes_the_model_it_is_applied_to() {
    use ws_runtime::loader::Scheme;
    use ws_runtime::testing::{random_tensors, tiny_config};
    let e = env();
    let cfg = tiny_config();
    let base = e.work.path().join("lora-base");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(
        base.join("model.safetensors"),
        random_tensors(&cfg, 14, Scheme::Hf).safetensors("F32"),
    )
    .unwrap();
    e.ok(&[
        "import",
        base.to_str().unwrap(),
        "--name",
        "lbase",
        "--revision",
        "r1",
    ]);
    let ad = e.work.path().join("lora-adapter");
    std::fs::create_dir_all(&ad).unwrap();
    let rank = 2usize;
    let vals = |n: usize, k: f32| -> Vec<u8> {
        (0..n)
            .flat_map(|i| (((i * 37 % 19) as f32 - 9.0) * 0.05 * k).to_le_bytes())
            .collect()
    };
    let tensors = [
        StTensor {
            name: "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
            dtype: "F32",
            shape: vec![rank as u64, cfg.dim as u64],
            data: vals(rank * cfg.dim, 1.0),
        },
        StTensor {
            name: "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
            dtype: "F32",
            shape: vec![cfg.q_dim() as u64, rank as u64],
            data: vals(cfg.q_dim() * rank, 2.0),
        },
    ];
    std::fs::write(
        ad.join("adapter_model.safetensors"),
        safetensors(&tensors, &[]),
    )
    .unwrap();
    std::fs::write(ad.join("adapter_config.json"), r#"{"r":2,"lora_alpha":16}"#).unwrap();
    e.ok(&[
        "import",
        ad.to_str().unwrap(),
        "--name",
        "lad",
        "--revision",
        "r1",
    ]);

    let logits = |extra: &[&str]| -> Vec<f64> {
        let mut a = vec![
            "check",
            "lbase",
            "--tokens",
            "1,2,3,4,5",
            "--heads",
            "4",
            "--top",
            "3",
        ];
        a.extend(extra);
        let out = e.ok(&a);
        out.lines()
            .filter(|l| l.starts_with("  "))
            .map(|l| l.split_whitespace().nth(1).unwrap().parse().unwrap())
            .collect()
    };
    let plain = logits(&[]);
    let adapted = logits(&["--adapter", "lad"]);
    assert_eq!(plain.len(), 3);
    assert!(
        plain
            .iter()
            .zip(&adapted)
            .any(|(a, b)| (a - b).abs() > 1e-4),
        "{plain:?} vs {adapted:?}"
    );
    assert!(
        e.fail(&[
            "check",
            "lbase",
            "--tokens",
            "1",
            "--heads",
            "4",
            "--adapter",
            "nonexistent"
        ])
        .contains("nonexistent")
    );
}

#[test]
fn a_model_imported_from_a_url_runs_without_a_local_copy() {
    use std::collections::HashMap;
    use ws_runtime::loader::Scheme;
    use ws_runtime::testing::{random_tensors, tiny_config};
    let corpus = "the quick brown fox jumps over the lazy dog. ".repeat(12);
    let tok = ws_runtime::Tokenizer::train(&corpus, 180, &["<|endoftext|>"]).unwrap();
    let cfg = ws_runtime::Config {
        vocab: tok.vocab_size(),
        ..tiny_config()
    };
    let config_json = format!(
        r#"{{"vocab_size":{},"hidden_size":{},"num_hidden_layers":{},"num_attention_heads":{},"num_key_value_heads":{},"intermediate_size":{}}}"#,
        cfg.vocab, cfg.dim, cfg.layers, cfg.heads, cfg.kv_heads, cfg.ffn
    );
    let files: HashMap<String, Vec<u8>> = HashMap::from([
        (
            "model.safetensors".to_string(),
            random_tensors(&cfg, 9, Scheme::Hf).safetensors("F32"),
        ),
        ("tokenizer.json".to_string(), tok.to_hf_json().into_bytes()),
        ("config.json".to_string(), config_json.clone().into_bytes()),
    ]);
    let origin = ws_store::web::testing::serve(files.clone(), None, None);

    // the same model imported locally is the reference
    let local = env();
    let dir = local.work.path().join("m");
    std::fs::create_dir_all(&dir).unwrap();
    for (n, b) in &files {
        std::fs::write(dir.join(n), b).unwrap();
    }
    let imp = local.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        "m",
        "--revision",
        "r1",
    ]);
    let local_files = imp
        .lines()
        .find(|l| l.starts_with("files "))
        .unwrap()
        .to_string();

    let web = env();
    let urls: Vec<String> = files
        .keys()
        .map(|n| format!("{n}=http://{}/{n}", origin.addr))
        .collect();
    let mut args = vec!["import-url"];
    args.extend(urls.iter().map(String::as_str));
    args.extend(["--name", "m", "--revision", "r1"]);
    let out = web.ok(&args);
    // timestamps and provenance differ, but the files (hence every chunk id) are the same
    assert_eq!(
        out.lines().find(|l| l.starts_with("files ")).unwrap(),
        local_files
    );
    assert!(out.contains("nothing stored but the manifest"), "{out}");
    let store_bytes: u64 = dir_bytes(web.home.path());
    assert!(
        store_bytes < 100_000,
        "no model bytes may be stored locally, found {store_bytes}"
    );

    let run = |e: &Env| {
        e.ok(&[
            "run",
            "m",
            "--prompt",
            "the quick",
            "--max-new",
            "8",
            "--temperature",
            "0",
        ])
    };
    let body = |s: String| {
        s.lines()
            .filter(|l| !l.starts_with("loaded") && !l.starts_with("model"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(
        body(run(&web)),
        body(run(&local)),
        "running from the web seed gives the local model's text"
    );
    let after = dir_bytes(web.home.path());
    assert!(
        after < 100_000,
        "and still nothing was cached on disk: {after}"
    );
}

fn dir_bytes(p: &Path) -> u64 {
    std::fs::read_dir(p)
        .map(|rd| {
            rd.flatten()
                .map(|e| {
                    if e.path().is_dir() {
                        dir_bytes(&e.path())
                    } else {
                        e.metadata().map(|m| m.len()).unwrap_or(0)
                    }
                })
                .sum()
        })
        .unwrap_or(0)
}

#[test]
fn doctor_reports_the_machine_and_the_stored_models() {
    let e = env();
    let (dir, _, _) = e.model();
    e.ok(&["import", dir.to_str().unwrap(), "--name", "docmodel"]);
    let out = e.ok(&["doctor"]);
    for needle in ["kernels", "threads", "memory", "disk", "store", "docmodel"] {
        assert!(
            out.contains(needle),
            "doctor output lacks '{needle}':\n{out}"
        );
    }
}

#[test]
fn logs_can_be_json_and_go_to_a_private_file_instead_of_standard_error() {
    let e = env();
    let log = e.work.path().join("ws.log");
    let o = e.run(&[
        "-vv",
        "--log-format",
        "json",
        "--log-file",
        log.to_str().unwrap(),
        "doctor",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(
        !String::from_utf8_lossy(&o.stderr).contains("logging initialised"),
        "nothing is logged to stderr when a file is given"
    );
    let text = std::fs::read_to_string(&log).unwrap();
    let first: serde_json::Value =
        serde_json::from_str(text.lines().next().expect("at least one record"))
            .expect("each line is a JSON object");
    assert_eq!(first["fields"]["message"], "logging initialised");
    assert_eq!(first["level"], "DEBUG");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&log).unwrap().permissions().mode() & 0o777,
            0o600,
            "the log file is private to its owner"
        );
    }
    // the same flags without a file: JSON on standard error
    let o = e.run(&["-vv", "--log-format", "json", "doctor"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.lines()
            .any(|l| serde_json::from_str::<serde_json::Value>(l)
                .is_ok_and(|v| v["fields"]["message"] == "logging initialised")),
        "{err}"
    );
    // a log file that cannot be opened is reported and the command still runs
    let o = e.run(&["--log-file", "/nonexistent-dir/x/ws.log", "doctor"]);
    assert!(o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("cannot open log file"));
}

#[test]
fn invitations_chain_from_a_root_key_and_strangers_are_refused() {
    let (root, member, guest) = (env(), env(), env());
    let key = root.work.path().join("root.key");
    let public = root.ok(&["keygen", key.to_str().unwrap()]);
    let public = public
        .split_whitespace()
        .find(|w| w.len() == 64)
        .expect("the public key")
        .to_string();
    let member_id = member.ok(&["invite", "id"]).trim().to_string();
    let guest_id = guest.ok(&["invite", "id"]).trim().to_string();
    let (c1, c2) = (
        member.work.path().join("m.cred"),
        guest.work.path().join("g.cred"),
    );
    root.ok(&[
        "invite",
        "create",
        &member_id,
        "--key",
        key.to_str().unwrap(),
        "-o",
        c1.to_str().unwrap(),
    ]);
    let out = member.ok(&[
        "invite",
        "create",
        &guest_id,
        "--credential",
        c1.to_str().unwrap(),
        "-o",
        c2.to_str().unwrap(),
    ]);
    assert!(out.contains("2 step(s)"), "{out}");
    let ok = guest.ok(&["invite", "check", c2.to_str().unwrap(), "--trust", &public]);
    assert!(ok.contains(&guest_id) && ok.contains("2 step(s)"), "{ok}");
    assert!(
        guest
            .fail(&[
                "invite",
                "check",
                c2.to_str().unwrap(),
                "--trust",
                &Keypair_hex()
            ])
            .contains("not trusted")
    );
    // a credential cannot be used by a node it was not issued to
    let e = guest.fail(&[
        "invite",
        "create",
        &member_id,
        "--credential",
        c1.to_str().unwrap(),
        "-o",
        "/dev/null",
    ]);
    assert!(e.contains("different node"), "{e}");
}

#[test]
fn curation_respects_budget_and_licences_and_needs_the_committee() {
    let e = env();
    let p = |n: &str| e.work.path().join(n).to_str().unwrap().to_string();
    let inputs = |d: u64| {
        format!(
            r#"{{"downloads_30d":{d},"derivatives":50,"like_growth":0.1,"on_leaderboards":true,"quant_share":0.5}}"#
        )
    };
    std::fs::write(
        p("cands.json"),
        format!(
            r#"[{{"name":"big","manifest":null,"size_bytes":1000000000,"license":"apache-2.0","inputs":{}}},
                {{"name":"closed","manifest":null,"size_bytes":10,"license":"proprietary","inputs":{}}},
                {{"name":"unsaid","manifest":null,"size_bytes":10,"inputs":{}}}]"#,
            inputs(50_000_000), inputs(90_000_000), inputs(90_000_000)
        ),
    )
    .unwrap();
    let out = e.ok(&[
        "curate",
        "select",
        &p("cands.json"),
        "--budget",
        "10GB",
        "-o",
        &p("list.json"),
    ]);
    assert!(
        out.contains("change big") && out.contains("closed") && out.contains("license"),
        "{out}"
    );
    let key = p("c.key");
    let public = e.ok(&["keygen", &key]);
    let public = public
        .split_whitespace()
        .find(|w| w.len() == 64)
        .unwrap()
        .to_string();
    assert!(
        e.fail(&["curate", "verify", &p("list.json"), "--trust", &public])
            .contains("signature")
    );
    e.ok(&["curate", "sign", &p("list.json"), "--key", &key]);
    assert!(
        e.ok(&["curate", "verify", &p("list.json"), "--trust", &public])
            .contains("1 models")
    );
    let edited = std::fs::read_to_string(p("list.json"))
        .unwrap()
        .replace("\"big\"", "\"bag\"");
    std::fs::write(p("list.json"), edited).unwrap();
    e.fail(&["curate", "verify", &p("list.json"), "--trust", &public]);
}

#[test]
fn a_removed_model_leaves_a_record_and_unlicensed_weights_are_not_published() {
    let e = env();
    let (f, ..) = e.model();
    let root = root_of(&e.ok(&["import", f.to_str().unwrap(), "--name", "toy", "--copy"]));
    let seed = format!("{}@127.0.0.1:9", "0".repeat(64));
    let err = e.fail(&["publish", &root, "--seed", &seed]);
    assert!(
        err.contains("licence") && err.contains("none given"),
        "{err}"
    );
    e.ok(&["rm", "toy"]);
    assert!(e.ok(&["list", "--removed"]).contains("toy@"));
    let err = e.fail(&["pull", &root, "--seed", &seed]);
    assert!(
        err.contains("was removed") && err.contains("--restore"),
        "{err}"
    );
    e.ok(&["import", f.to_str().unwrap(), "--name", "toy", "--copy"]);
    assert!(
        !e.ok(&["list", "--removed"]).contains("toy@"),
        "importing it again clears the record"
    );
}

/// Imports seeded weights as model `name`, revision 1.
fn runnable(e: &Env, name: &str, tensors: &ws_runtime::testing::TensorSet) {
    let dir = e.work.path().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), tensors.safetensors("F32")).unwrap();
    e.ok(&[
        "import",
        dir.to_str().unwrap(),
        "--name",
        name,
        "--revision",
        "1",
    ]);
}

#[test]
fn a_merged_lora_is_recovered_as_an_adapter_and_a_full_fine_tune_is_refused() {
    use ws_runtime::loader::Scheme;
    use ws_runtime::testing::{random_tensors, tiny_config};
    let e = env();
    let base = random_tensors(&tiny_config(), 12, Scheme::Hf);
    runnable(&e, "lbase", &base);
    let mut rng = ws_telemetry::stats::Rng::new(5);
    let mut tuned = random_tensors(&tiny_config(), 12, Scheme::Hf);
    for (name, shape, v) in &mut tuned.tensors {
        let rank = if name.ends_with("q_proj.weight") {
            2
        } else if name.ends_with("down_proj.weight") {
            3
        } else {
            continue;
        };
        let (rows, cols) = (shape[0] as usize, shape[1] as usize);
        for _ in 0..rank {
            let mut g = |n: usize| {
                (0..n)
                    .map(|_| rng.unit() as f32 - 0.5)
                    .collect::<Vec<f32>>()
            };
            let (b, a) = (g(rows), g(cols));
            for r in 0..rows {
                for c in 0..cols {
                    v[r * cols + c] += 0.3 * b[r] * a[c];
                }
            }
        }
    }
    runnable(&e, "ltuned", &tuned);
    let dir = e.work.path().join("adapter");
    let to = dir.to_str().unwrap();
    let out = e.ok(&[
        "delta",
        "lora",
        "lbase",
        "ltuned",
        "--out",
        to,
        "--tolerance",
        "0.001",
    ]);
    assert!(out.contains("ranks {2, 3}"), "{out}");
    e.ok(&["import", to, "--name", "ladapter", "--revision", "1"]);
    // base + adapter gives the fine-tune's logits
    let top = |args: &[&str]| -> Vec<(String, f64)> {
        let tail = ["--tokens", "1,2,3,4", "--heads", "4", "--top", "5"];
        e.ok(&[&["check"], args, &tail].concat())
            .lines()
            .filter(|l| l.starts_with("  "))
            .map(|l| {
                let (t, v) = l.trim().split_once(' ').unwrap();
                (t.to_string(), v.trim().parse().unwrap())
            })
            .collect()
    };
    let (want, got) = (top(&["ltuned"]), top(&["lbase", "--adapter", "ladapter"]));
    for (a, b) in want.iter().zip(&got) {
        assert!(a.0 == b.0 && (a.1 - b.1).abs() < 0.01, "{want:?}\n{got:?}");
    }
    assert_ne!(want, top(&["lbase"]));

    // noise everywhere is not low-rank
    for (_, _, v) in &mut tuned.tensors {
        v.iter_mut()
            .for_each(|x| *x += (rng.unit() as f32 - 0.5) * 0.1);
    }
    runnable(&e, "lnoise", &tuned);
    let no = e.fail(&["delta", "lora", "lbase", "lnoise", "--out", to]);
    assert!(no.contains("low-rank"), "{no}");
}

#[test]
fn compete_judges_variants_by_measurement_and_pruning_reports_its_damage() {
    use ws_runtime::loader::Scheme;
    use ws_runtime::testing::{random_tensors, tiny_config};
    let e = env();
    let mut cfg = tiny_config();
    (cfg.dim, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.ffn) = (128, 4, 2, 32, 256);
    runnable(&e, "cref", &random_tensors(&cfg, 3, Scheme::Hf));
    let out = e.ok(&[
        "compete",
        "cref",
        "cref=q8_0",
        "cref=q4_0",
        "--tokens",
        "1,2,3,4,5,6,7,8,9,10",
        "--heads",
        "4",
        "--max-kl",
        "10",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let f = |i: usize, k: &str| v["contenders"][i][k].as_f64().unwrap();
    assert_eq!(v["reference"]["kl"], 0.0);
    assert!(f(0, "kl") > 0.0 && f(0, "kl") < f(1, "kl"), "{out}");
    assert!(f(0, "bytes") > f(1, "bytes") && f(1, "decode_tok_s") > 0.0);
    assert!(v["winner"].is_string());
    let none = e.ok(&[
        "compete",
        "cref",
        "cref=q4_0",
        "--tokens",
        "1,2,3,4",
        "--heads",
        "4",
        "--max-kl",
        "0",
    ]);
    assert!(none.contains("none of them meets the limits"), "{none}");

    let gguf = e.work.path().join("p.gguf");
    let to = gguf.to_str().unwrap();
    let q = e.ok(&[
        "quantize",
        "cref",
        "--format",
        "q8_0",
        "--prune-2-4",
        "--out",
        to,
    ]);
    assert!(
        q.contains("matrices to 2:4") && q.contains("relative weight error"),
        "{q}"
    );
    assert!(e.ok(&["list"]).contains("q8_0-2of4"));
}

#[test]
fn a_quantized_artifact_runs_by_itself_and_can_be_quantized_again() {
    let e = env();
    let tok =
        ws_runtime::Tokenizer::train(&"the quick brown fox ".repeat(10), 180, &["<|endoftext|>"])
            .unwrap();
    let cfg = ws_runtime::Config {
        vocab: tok.vocab_size(),
        dim: 64,
        heads: 4,
        kv_heads: 2,
        head_dim: 16,
        ffn: 96,
        ..ws_runtime::testing::tiny_config()
    };
    let set = ws_runtime::testing::random_tensors(&cfg, 5, ws_runtime::loader::Scheme::Hf);
    let dir = e.work.path().join("m");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), set.safetensors("F32")).unwrap();
    std::fs::write(dir.join("tokenizer.json"), tok.to_hf_json()).unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type":"llama","vocab_size":{},"hidden_size":64,"num_hidden_layers":{},"num_attention_heads":4,"num_key_value_heads":2,"intermediate_size":96,"max_position_embeddings":256}}"#,
            cfg.vocab, cfg.layers
        ),
    )
    .unwrap();
    e.ok(&["import", dir.to_str().unwrap(), "--name", "src"]);
    let top = |m: &str| -> Vec<(u32, f32)> {
        let out = e.ok(&["check", m, "--tokens", "1,2,3,4", "--top", "3"]);
        out.lines()
            .filter_map(|l| {
                let mut w = l.split_whitespace();
                Some((w.next()?.parse().ok()?, w.next()?.parse().ok()?))
            })
            .collect()
    };
    let exact = top("src");
    assert_eq!(exact.len(), 3, "{exact:?}");
    let work = |f: &str| e.work.path().join(f).to_str().unwrap().to_string();
    e.ok(&[
        "quantize",
        "src",
        "--format",
        "f16",
        "--out",
        &work("a.gguf"),
        "--name",
        "a",
    ]);
    // a GGUF file is a source too, and what is quantized already stays as it is
    e.ok(&[
        "quantize",
        "a",
        "--format",
        "q8_0",
        "--out",
        &work("b.gguf"),
        "--name",
        "b",
    ]);
    let again = e.ok(&[
        "quantize",
        "b",
        "--format",
        "q4_0",
        "--out",
        &work("c.gguf"),
        "--name",
        "c",
    ]);
    assert!(again.contains("Q8_0") && !again.contains("Q4_0"), "{again}");
    for m in ["a", "b", "c"] {
        let got = top(m);
        assert_eq!(got.len(), 3, "{m}");
        for ((_, a), (_, b)) in exact.iter().zip(&got) {
            assert!(
                (a - b).abs() < 0.15 * a.abs().max(1.0),
                "{m}: {got:?} against {exact:?}"
            );
        }
    }
    // the tokenizer came along
    let run = e.ok(&[
        "run",
        "a",
        "--prompt",
        "the quick",
        "--max-new",
        "3",
        "--temperature",
        "0",
    ]);
    assert!(run.contains("the quick"), "{run}");
    // the quantized one is small enough and has the same tokens: it can draft for the original, and the text stays the same
    let last = |s: &str| {
        s.split("the quick")
            .last()
            .unwrap()
            .lines()
            .next()
            .unwrap()
            .to_string()
    };
    let args = [
        "run",
        "src",
        "--prompt",
        "the quick",
        "--max-new",
        "12",
        "--temperature",
        "0",
    ];
    let plain = e.ok(&args);
    let paired = e.ok(&[&args[..], &["--draft-model", "auto"]].concat());
    assert!(paired.contains("drafting    with b@q8_0"), "{paired}");
    assert_eq!(last(&paired), last(&plain));
    let alone = e.ok(&[
        "run",
        "b",
        "--prompt",
        "the quick",
        "--max-new",
        "2",
        "--draft-model",
        "auto",
    ]);
    assert!(alone.contains("no stored model is small enough"), "{alone}");
}

/// Two pairs of equal experts: storing one of each must change nothing but the size.
#[test]
fn merged_experts_answer_for_the_ones_left_out() {
    use ws_runtime::config::{Arch, Moe, MoeLayout};
    let e = env();
    let tiny = ws_runtime::testing::tiny_config();
    let cfg = ws_runtime::Config {
        arch: Arch {
            moe: Some(Moe {
                experts: 4,
                top_k: 2,
                norm_topk: true,
                expert_ff: 32,
                shared_ff: None,
                shared_gated: false,
                gate: Default::default(),
                scale: 1.0,
                layout: MoeLayout::Mixtral,
                layers: vec![true; tiny.layers],
                alias: Vec::new(),
            }),
            ..Arch::default()
        },
        ffn: 32,
        ..tiny
    };
    let mut set = ws_runtime::testing::random_tensors(&cfg, 9, ws_runtime::loader::Scheme::Hf);
    for (from, to) in [(0, 2), (1, 3)] {
        for i in 0..set.tensors.len() {
            let twin = set.tensors[i]
                .0
                .replace(&format!(".experts.{to}."), &format!(".experts.{from}."));
            if twin != set.tensors[i].0 {
                set.tensors[i].2 = set.get(&twin).to_vec();
            }
        }
    }
    let dir = e.work.path().join("m");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), set.safetensors("F32")).unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type":"mixtral","vocab_size":{},"hidden_size":64,"num_hidden_layers":{},"num_attention_heads":4,"num_key_value_heads":2,"intermediate_size":32,"num_local_experts":4,"num_experts_per_tok":2,"max_position_embeddings":256}}"#,
            cfg.vocab, cfg.layers
        ),
    )
    .unwrap();
    let root = root_of(&e.ok(&["import", dir.to_str().unwrap(), "--name", "src"]));
    let work = |f: &str| e.work.path().join(f).to_str().unwrap().to_string();
    let quantize = |name: &str, more: &[&str]| {
        let file = work(&format!("{name}.gguf"));
        let mut args = vec!["quantize", "src", "--format", "q8_0", "--out", &file];
        args.extend(["--name", name]);
        args.extend(more);
        (e.ok(&args), std::fs::metadata(&file).unwrap().len())
    };
    let (_, whole) = quantize("whole", &[]);
    let (said, half) = quantize("half", &["--merge-experts", "0.999"]);
    assert!(said.contains("6 of 12 kept"), "{said}");
    assert!(half < whole * 3 / 4, "{half} of {whole}");
    let (_, nested) = quantize("nested", &["--merge-experts", "0.999", "--refine", "q4_0"]);
    assert!(nested > half);
    let top = |m: &str| e.ok(&["check", m, "--tokens", "1,2,3,4,5,6", "--top", "5"]);
    let numbers = |s: String| -> Vec<(u32, f32)> {
        s.lines()
            .filter_map(|l| {
                let mut w = l.split_whitespace();
                Some((w.next()?.parse().ok()?, w.next()?.parse().ok()?))
            })
            .collect()
    };
    let (want, got, fine) = (
        numbers(top("whole")),
        numbers(top("half")),
        numbers(top("nested")),
    );
    assert_eq!((want.len(), got.len(), fine.len()), (5, 5, 5));
    for ((a, x), ((b, y), (_, z))) in want.iter().zip(got.iter().zip(&fine)) {
        assert_eq!(a, b);
        assert!((x - y).abs() < 1e-3, "{want:?} against {got:?}");
        assert!((x - z).abs() < 0.1, "{want:?} against {fine:?}");
    }
    // dropping needs to know what is used
    let out = e.fail(&[
        "quantize",
        "src",
        "--format",
        "q8_0",
        "--out",
        &work("d.gguf"),
        "--merge-experts",
        "0.99",
        "--drop-experts",
        "0.1",
    ]);
    assert!(out.contains("--stream-budget"), "{out}");
    // with statistics
    let notes = e.home.path().join("experts");
    std::fs::create_dir_all(&notes).unwrap();
    let usage = vec![vec![0.4, 0.3, 0.29, 0.01]; cfg.layers];
    std::fs::write(
        notes.join(format!("{root}.json")),
        serde_json::json!({"experts": 4, "usage": usage}).to_string(),
    )
    .unwrap();
    let (said, _) = quantize(
        "dropped",
        &["--merge-experts", "0.999", "--drop-experts", "0.3"],
    );
    // 0 and 2 become one with 0.69 of the use, 1 and 3 one with 0.31, which is not below the floor
    assert!(
        said.contains("6 of 12 kept") && !said.contains("assuming"),
        "{said}"
    );
    let (said, _) = quantize(
        "fewer",
        &["--merge-experts", "0.999", "--drop-experts", "0.4"],
    );
    assert!(said.contains("3 of 12 kept"), "{said}");
    assert_eq!(numbers(top("fewer")).len(), 5);
}

#[test]
fn thread_settings_are_measured_once_and_remembered() {
    let e = env();
    let tok =
        ws_runtime::Tokenizer::train(&"the quick brown fox ".repeat(10), 180, &["<|endoftext|>"])
            .unwrap();
    let cfg = ws_runtime::Config {
        vocab: tok.vocab_size(),
        ..ws_runtime::testing::tiny_config()
    };
    let set = ws_runtime::testing::random_tensors(&cfg, 5, ws_runtime::loader::Scheme::Hf);
    let dir = e.work.path().join("m");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), set.safetensors("F32")).unwrap();
    std::fs::write(dir.join("tokenizer.json"), tok.to_hf_json()).unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type":"llama","vocab_size":{},"hidden_size":64,"num_hidden_layers":{},"num_attention_heads":4,"num_key_value_heads":2,"intermediate_size":128,"max_position_embeddings":256}}"#,
            cfg.vocab, cfg.layers
        ),
    )
    .unwrap();
    e.ok(&["import", dir.to_str().unwrap(), "--name", "m"]);
    let run = |more: &[&str]| {
        let mut a = vec!["run", "m", "--prompt", "the quick", "--max-new", "8"];
        a.extend(["--threads", "2", "--temperature", "0"]);
        a.extend(more);
        e.ok(&a)
    };
    let text = |s: String| {
        s.lines()
            .find(|l| l.starts_with("the quick"))
            .map(String::from)
    };
    let plain = text(run(&[]));
    assert!(plain.is_some());
    assert_eq!(text(run(&["--tune-threads", "speed"])), plain);
    let file = e.home.path().join("threads.json");
    let first = std::fs::read(&file).unwrap();
    assert!(String::from_utf8_lossy(&first).contains("\"token\""));
    run(&["--tune-threads", "speed"]);
    assert_eq!(std::fs::read(&file).unwrap(), first);
    let bad = e.fail(&["run", "m", "--prompt", "a", "--tune-threads", "luck"]);
    assert!(bad.contains("speed or energy"), "{bad}");
}
