//! Compiles the CUDA/HIP kernel source for the CPU (with a thread-per-CUDA-thread shim) and checks all five kernels
//! against a double-precision reference. This validates the arithmetic and the buffer layouts the native backends
//! upload; the driver calls and the vendors' own compilers are exercised only on a machine with those toolkits.

use std::path::PathBuf;
use std::process::Command;

#[test]
fn kernel_source_matches_a_double_precision_reference_on_the_cpu() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests");
    let out = std::env::temp_dir().join(format!("ws_host_kernels_{}", std::process::id()));
    let cc = Command::new("g++")
        .args(["-std=c++20", "-O1", "-pthread", "-fno-strict-aliasing"])
        .arg(dir.join("host_kernels.cpp"))
        .arg("-o")
        .arg(&out)
        .output();
    let cc = match cc {
        Ok(o) => o,
        Err(e) => {
            assert!(
                std::env::var_os("WEIGHTSWARM_REQUIRE_GPU").is_none(),
                "g++ unavailable: {e}"
            );
            eprintln!("skipping: no g++ ({e})");
            return;
        }
    };
    assert!(
        cc.status.success(),
        "kernel source did not compile:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&out).output().unwrap();
    let _ = std::fs::remove_file(&out);
    assert!(
        run.status.success(),
        "kernel check failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let text = String::from_utf8_lossy(&run.stdout);
    assert!(text.starts_with("OK "), "unexpected output {text}");
    eprintln!("host kernel check: {text}");
}
