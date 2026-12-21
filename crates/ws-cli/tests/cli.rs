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
