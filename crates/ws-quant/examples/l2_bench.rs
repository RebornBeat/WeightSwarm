//! Cache-resident Q8_0 matvec: separates the kernel's own cost from memory streaming.
//! `cargo run --release -p ws-quant --example l2_bench`
use std::time::Instant;
use ws_quant::formats::{Format, QuantMatrix};

fn main() {
    let cols: usize = std::env::var("COLS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(640);
    for rows in [1024usize, 8192, 60_000, 262_144 * 640 / cols] {
        let mut s = 1u64;
        let w: Vec<f32> = (0..rows * cols)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1
            })
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let m = QuantMatrix::quantize(Format::Q8_0, &w, cols, None);
        ws_quant::int8::set_enabled(true);
        let mut y = vec![0f32; rows];
        m.matvec(&x, &mut y);
        let reps = (200_000_000 / (rows * cols)).max(3);
        let t = Instant::now();
        for _ in 0..reps {
            m.matvec(&x, &mut y);
        }
        let secs = t.elapsed().as_secs_f64() / reps as f64;
        println!(
            "rows {rows:>6}: {:6.2} GB/s of weights ({:5.2} GMAC/s), {:.1} ns/block",
            m.data.len() as f64 / secs / 1e9,
            (rows * cols) as f64 / secs / 1e9,
            secs * 1e9 / (rows * cols / 32) as f64
        );
    }
}
