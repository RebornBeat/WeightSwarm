//! Micro-benchmark: one row against `batch` inputs, per-column `dot` against `dot_batch` (bit-identical results).
use std::time::Instant;

fn main() {
    let (cols, rows) = (4096usize, 2000usize);
    let mut s = 1u64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
    for batch in [1usize, 2, 3, 4, 8, 16] {
        let xs: Vec<f32> = (0..batch * cols).map(|_| next()).collect();
        let mut out = vec![0f32; batch * rows];
        let (mut t_dot, mut t_batch) = (f64::MAX, f64::MAX);
        for _ in 0..5 {
            let t = Instant::now();
            for r in 0..rows {
                for b in 0..batch {
                    out[b * rows + r] = ws_quant::simd::dot(
                        &w[r * cols..(r + 1) * cols],
                        &xs[b * cols..(b + 1) * cols],
                    );
                }
            }
            t_dot = t_dot.min(t.elapsed().as_secs_f64());
            let ref_out = out.clone();
            let t = Instant::now();
            for r in 0..rows {
                ws_quant::simd::dot_batch(
                    &w[r * cols..(r + 1) * cols],
                    &xs,
                    batch,
                    &mut out[r..],
                    rows,
                );
            }
            t_batch = t_batch.min(t.elapsed().as_secs_f64());
            assert!(
                out.iter()
                    .zip(&ref_out)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        let gflop = 2.0 * rows as f64 * cols as f64 * batch as f64 / 1e9;
        println!(
            "batch {batch:>2}: per-column {:.1} GFLOP/s, dot_batch {:.1} GFLOP/s ({:.2}x)",
            gflop / t_dot,
            gflop / t_batch,
            t_dot / t_batch
        );
    }
}
