//! Micro-benchmark for the tiled key layout (lever 105): scores of one query against N cached keys,
//! once per key with the canonical dot, and once 8 keys at a time from a `[head_dim][8]` tile.
//! `cargo run --release -p ws-quant --example tilekv_bench`

use std::time::Instant;

fn tile_scores(q: &[f32], tiles: &[f32], hd: usize, out: &mut [f32]) {
    for (t, tile) in tiles.chunks_exact(hd * 8).enumerate() {
        let mut lanes = [0f32; 8];
        ws_quant::simd::tile_scores8(q, tile, &mut lanes);
        out[t * 8..t * 8 + 8].copy_from_slice(&lanes);
    }
}

fn main() {
    for hd in [64usize, 128] {
        for n in [512usize, 4096, 32768] {
            let mut s = 1u32;
            let mut r = || {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1 << 24) as f32 - 0.5
            };
            let q: Vec<f32> = (0..hd).map(|_| r()).collect();
            let keys: Vec<f32> = (0..n * hd).map(|_| r()).collect();
            let mut tiles = vec![0f32; n * hd];
            for p in 0..n {
                for d in 0..hd {
                    tiles[(p / 8) * hd * 8 + d * 8 + p % 8] = keys[p * hd + d];
                }
            }
            let (mut a, mut b) = (vec![0f32; n], vec![0f32; n]);
            let reps = (200_000_000 / (n * hd)).max(3);
            let t = Instant::now();
            for _ in 0..reps {
                for (i, o) in a.iter_mut().enumerate() {
                    *o = ws_quant::simd::dot(&q, &keys[i * hd..(i + 1) * hd]);
                }
                std::hint::black_box(&a);
            }
            let t_dot = t.elapsed().as_secs_f64() / reps as f64;
            let t = Instant::now();
            for _ in 0..reps {
                tile_scores(&q, &tiles, hd, &mut b);
                std::hint::black_box(&b);
            }
            let t_tile = t.elapsed().as_secs_f64() / reps as f64;
            let max_diff = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            println!(
                "hd {hd:>3} n {n:>6}: per-key dot {:>8.1} us, tiled {:>8.1} us  ({:.2}x)  max |diff| {max_diff:.1e}",
                t_dot * 1e6,
                t_tile * 1e6,
                t_dot / t_tile
            );
        }
    }
}
