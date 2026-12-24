//! Matrix-vector time of the IQ1-IQ3 formats (single thread): `cargo run --release -p ws-quant --example iq_bench`.
//! `WEIGHTSWARM_NO_SIMD=1` times the portable code.
use ws_quant::kquants::{KFormat, KMatrix};

fn main() {
    let (rows, cols) = (512, 2048);
    let x: Vec<f32> = (0..cols).map(|i| (i % 17) as f32 * 0.1 - 0.8).collect();
    let mut y = vec![0f32; rows];
    for fmt in [
        KFormat::Iq1S,
        KFormat::Iq1M,
        KFormat::Iq2Xxs,
        KFormat::Iq2Xs,
        KFormat::Iq2S,
        KFormat::Iq3Xxs,
        KFormat::Iq3S,
    ] {
        let mut data: Vec<u8> = (0..rows * fmt.row_bytes(cols))
            .map(|i| {
                (i as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left(23) as u8
            })
            .collect();
        for b in data.chunks_exact_mut(fmt.block_bytes()) {
            b[..2].copy_from_slice(&[0x1e, 0x21]); // ~0.01 as f16
        }
        let m = KMatrix::from_bytes(fmt, rows, cols, data).unwrap();
        let best = (0..15)
            .map(|_| {
                let t = std::time::Instant::now();
                m.matmul_rows(&x, 1, 0, rows, &mut y);
                t.elapsed().as_secs_f64()
            })
            .fold(f64::MAX, f64::min);
        println!(
            "{:8} {:7.3} ms  {:6.2} G weights/s",
            fmt.name(),
            best * 1e3,
            (rows * cols) as f64 / best / 1e9
        );
    }
}
