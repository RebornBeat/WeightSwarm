//! Compares the encoder byte for byte with PyTorch's float8 conversion when the reference files exist
//! (produced by `scripts/fp8_reference.py`); otherwise the test has nothing to compare and passes.
use ws_quant::fp8::Fp8;

#[test]
fn matches_pytorch_float8_when_reference_files_are_present() {
    let Ok(inp) = std::fs::read("/tmp/fp8_in.bin") else {
        return;
    };
    let x: Vec<f32> = inp
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    for (f, file) in [
        (Fp8::E4M3, "/tmp/fp8_torch.float8_e4m3fn.bin"),
        (Fp8::E5M2, "/tmp/fp8_torch.float8_e5m2.bin"),
    ] {
        let Ok(r) = std::fs::read(file) else { return };
        let bad: Vec<_> = x
            .iter()
            .zip(&r)
            .filter(|(v, c)| {
                f.encode(**v) != **c && !(f.decode(f.encode(**v)) == 0.0 && f.decode(**c) == 0.0)
            })
            .take(5)
            .collect();
        assert!(bad.is_empty(), "{f:?} differs from torch on {bad:?}");
    }
}
