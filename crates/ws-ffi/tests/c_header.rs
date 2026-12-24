//! Compiles real C against include/weightswarm.h, links the built cdylib and
//! runs it, proving the header matches the exported ABI.
use std::path::PathBuf;
use std::process::Command;

use ws_core::builder::{ImportOptions, import_path};
use ws_core::format::testing::*;
use ws_store::{ObjectStore, StoreSink};

fn cdylib_dir() -> PathBuf {
    // target/<profile>/deps/<test exe> -> target/<profile>
    let exe = std::env::current_exe().unwrap();
    exe.parent().unwrap().parent().unwrap().to_path_buf()
}

#[test]
fn c_program_reads_a_tensor() {
    let home = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    let data = random_bytes(700_000, 9);
    let sum: u64 = data.iter().map(|b| *b as u64).sum();
    std::fs::write(
        src.path().join("m.safetensors"),
        safetensors(
            &[StTensor {
                name: "wt",
                dtype: "U8",
                shape: vec![700_000],
                data,
            }],
            &[],
        ),
    )
    .unwrap();
    let store = ObjectStore::open(home.path()).unwrap();
    let opts = ImportOptions {
        name: "c".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let m = import_path(src.path(), &opts, &mut StoreSink(&store))
        .unwrap()
        .manifest;
    store
        .save_envelope(&ws_core::Envelope::unsigned(m))
        .unwrap();

    let lib_dir = cdylib_dir();
    // Cargo does not build cdylib artifacts for test runs; build it here with
    // the same profile (a no-op when already fresh).
    let mut build = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
    build.args(["build", "-p", "ws-ffi"]);
    match lib_dir.file_name().and_then(|n| n.to_str()) {
        None | Some("debug") => {}
        Some(profile) => {
            build.args(["--profile", profile]);
        }
    }
    assert!(
        build.status().unwrap().success(),
        "building the cdylib failed"
    );
    assert!(
        lib_dir.join("libweightswarm.so").exists() || lib_dir.join("libweightswarm.dylib").exists(),
        "cdylib not built in {lib_dir:?}"
    );
    let work = tempfile::tempdir().unwrap();
    let bin = work.path().join("c_test");
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cc = Command::new("cc")
        .args(["-Wall", "-Werror", "-std=c11"])
        .arg("-I")
        .arg(manifest_dir.join("include"))
        .arg(manifest_dir.join("tests/c_header.c"))
        .arg("-L")
        .arg(&lib_dir)
        .arg("-lweightswarm")
        .arg("-o")
        .arg(&bin)
        .output()
        .unwrap();
    assert!(
        cc.status.success(),
        "{}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin)
        .arg(home.path())
        .arg("c")
        .env("LD_LIBRARY_PATH", &lib_dir)
        .env("DYLD_LIBRARY_PATH", &lib_dir)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout).trim(),
        format!("wt U8 700000 {sum}")
    );
}
