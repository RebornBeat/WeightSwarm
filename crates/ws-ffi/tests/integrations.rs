//! Runs the shipped integrations (integrations/python, integrations/llama.cpp) against a real store and the built cdylib.
use std::path::PathBuf;
use std::process::Command;

use ws_core::builder::{ImportOptions, import_path};
use ws_core::format::testing::*;
use ws_store::{ObjectStore, StoreSink};

fn lib_dir() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    exe.parent().unwrap().parent().unwrap().to_path_buf()
}

fn build_cdylib() -> PathBuf {
    let dir = lib_dir();
    let mut b = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
    b.args(["build", "-p", "ws-ffi"]);
    match dir.file_name().and_then(|n| n.to_str()) {
        None | Some("debug") => {}
        Some(profile) => {
            b.args(["--profile", profile]);
        }
    }
    assert!(b.status().unwrap().success(), "building the cdylib failed");
    dir
}

fn import(home: &std::path::Path, file: &str, bytes: Vec<u8>, name: &str) {
    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join(file), bytes).unwrap();
    import_dir(home, src.path(), name);
}

fn import_dir(home: &std::path::Path, src: &std::path::Path, name: &str) {
    let store = ObjectStore::open(home).unwrap();
    let opts = ImportOptions {
        name: name.into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let m = import_path(src, &opts, &mut StoreSink(&store))
        .unwrap()
        .manifest;
    store
        .save_envelope(&ws_core::Envelope::unsigned(m))
        .unwrap();
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn have(cmd: &str) -> bool {
    Command::new(cmd).arg("--version").output().is_ok()
}

#[test]
fn python_loader_reads_verified_tensors() {
    if !have("python3") {
        eprintln!("python3 not installed: skipped");
        return;
    }
    let lib = build_cdylib();
    let home = tempfile::tempdir().unwrap();
    let data = random_bytes(900_000, 21);
    let sha = sha256_hex(&data);
    import(
        home.path(),
        "m.safetensors",
        safetensors(
            &[StTensor {
                name: "wt",
                dtype: "U8",
                shape: vec![900_000],
                data,
            }],
            &[],
        ),
        "py",
    );
    let lib_file = ["libweightswarm.so", "libweightswarm.dylib"]
        .iter()
        .map(|n| lib.join(n))
        .find(|p| p.exists())
        .expect("cdylib");
    let out = Command::new("python3")
        .args(["-I", "test_weightswarm.py", "-v"])
        .current_dir(repo_root().join("integrations/python"))
        .env("PYTHONPATH", repo_root().join("integrations/python"))
        .env("WEIGHTSWARM_LIB", lib_file)
        .env("WEIGHTSWARM_HOME", home.path())
        .env("WS_TEST_MODEL", "py")
        .env("WS_TEST_TENSOR", "wt")
        .env("WS_TEST_SHA256", sha)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "python tests failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Builds a tiny Llama with transformers, stores it, and loads it back through every Python loader.
#[test]
fn python_engine_loaders_give_the_stored_weights() {
    let py = |args: &[&str]| Command::new("python3").args(args).output();
    if !py(&["-c", "import torch, transformers"]).is_ok_and(|o| o.status.success()) {
        eprintln!("torch and transformers are not installed: skipped");
        return;
    }
    let lib = build_cdylib();
    let src = tempfile::tempdir().unwrap();
    let make = "import sys, torch; from transformers import LlamaConfig, LlamaForCausalLM as M; torch.manual_seed(3); \
                M(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, \
                num_attention_heads=4, num_key_value_heads=2)).save_pretrained(sys.argv[1])";
    let out = py(&["-c", make, src.path().to_str().unwrap()]).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let home = tempfile::tempdir().unwrap();
    import_dir(home.path(), src.path(), "loadme");
    let lib_file = ["libweightswarm.so", "libweightswarm.dylib"]
        .iter()
        .map(|n| lib.join(n))
        .find(|p| p.exists())
        .expect("cdylib");
    let out = Command::new("python3")
        .args(["-I", "test_loader.py", "-v"])
        .current_dir(repo_root().join("integrations/python"))
        .env("WEIGHTSWARM_LIB", lib_file)
        .env("WEIGHTSWARM_HOME", home.path())
        .env("WS_TEST_SOURCE", src.path())
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "loader tests failed:\n{text}");
    eprintln!("{text}");
}

#[test]
fn llama_cpp_file_shim_reads_the_gguf_byte_for_byte() {
    let lib = build_cdylib();
    let home = tempfile::tempdir().unwrap();
    let gg = gguf(
        &[GgufTensor {
            name: "a",
            ggml_type: 0,
            dims: vec![5000],
            data: random_bytes(20_000, 3),
        }],
        &[("general.architecture", "llama")],
        &[],
        32,
    );
    let sum: u64 = gg.iter().map(|b| *b as u64).sum();
    let size = gg.len() as u64;
    import(home.path(), "model.gguf", gg, "gg");
    let work = tempfile::tempdir().unwrap();
    let bin = work.path().join("t");
    let root = repo_root();
    let cc = Command::new("cc")
        .arg(root.join("integrations/llama.cpp/test_ws_file.c"))
        .arg(root.join("integrations/llama.cpp/ws_file.c"))
        .arg("-I")
        .arg(root.join("integrations/llama.cpp"))
        .arg("-I")
        .arg(root.join("crates/ws-ffi/include"))
        .arg("-L")
        .arg(&lib)
        .args(["-lweightswarm", "-o"])
        .arg(&bin)
        .arg(format!("-Wl,-rpath,{}", lib.display()))
        .output();
    let Ok(cc) = cc else {
        eprintln!("no C compiler: skipped");
        return;
    };
    assert!(
        cc.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin)
        .arg(home.path())
        .arg("gg")
        .arg("model.gguf")
        .env("LD_LIBRARY_PATH", &lib)
        .env("DYLD_LIBRARY_PATH", &lib)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let out = String::from_utf8_lossy(&run.stdout);
    let mut it = out.split_whitespace();
    let got_size: u64 = it.next().unwrap().parse().unwrap();
    let got_sum: u64 = it.next().unwrap().parse().unwrap();
    assert_eq!(got_size, size);
    assert_eq!(got_sum, sum);
}

fn sha256_hex(data: &[u8]) -> String {
    let mut f = tempfile::NamedTempFile::new().unwrap();
    std::io::Write::write_all(&mut f, data).unwrap();
    let out = Command::new("sha256sum")
        .arg(f.path())
        .output()
        .expect("sha256sum");
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .unwrap()
        .to_string()
}
