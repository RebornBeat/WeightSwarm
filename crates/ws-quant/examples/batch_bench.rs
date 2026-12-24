//! Batched (prefill-shaped) int8 matmul throughput: `cargo run --release -p ws-quant --example batch_bench`
//! env: COLS (640), ROWS (2048), BATCH (512). Compare `WEIGHTSWARM_NO_AVX512=1` / `WEIGHTSWARM_NO_VNNI=1`.
use std::time::Instant;
use ws_quant::formats::{Format, QuantMatrix};

fn env(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn main() {
    let (cols, rows, batch) = (env("COLS", 640), env("ROWS", 2048), env("BATCH", 512));
    let mut s = 1u64;
    let mut rnd = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| rnd() * 0.1).collect();
    let x: Vec<f32> = (0..batch * cols).map(|_| rnd()).collect();
    let m = QuantMatrix::quantize(Format::Q8_0, &w, cols, None);
    ws_quant::int8::set_enabled(true);
    let mut y = vec![0f32; rows * batch];
    m.matmul_rows(&x, batch, 0, rows, &mut y);
    let reps = (4_000_000_000usize / (rows * cols * batch)).max(3);
    let t = Instant::now();
    for _ in 0..reps {
        m.matmul_rows(&x, batch, 0, rows, &mut y);
    }
    let dt = t.elapsed().as_secs_f64() / reps as f64;
    println!(
        "rows {rows} cols {cols} batch {batch}: {:.1} GMAC/s ({:.1} GFLOP/s), {:.3} ms/call, checksum {:.4}",
        (rows * cols * batch) as f64 / dt / 1e9,
        2.0 * (rows * cols * batch) as f64 / dt / 1e9,
        dt * 1e3,
        y.iter().map(|v| *v as f64).sum::<f64>()
    );
}
