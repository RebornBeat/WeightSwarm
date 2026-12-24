//! Activation sparsity: after a ReLU-family nonlinearity most entries of the
//! FFN hidden vector are exactly or nearly zero, and a block of the input
//! that is all (near) zero contributes nothing to `W·x`. Skipping those
//! blocks skips reading and decoding the matching weight blocks, which is
//! where decode time goes. The skipped energy is reported so a caller can
//! pick the threshold that trades speed for output error.

use crate::formats::{BLOCK, Format, QuantMatrix, dequantize_row};

#[derive(Clone, Debug, PartialEq)]
pub struct Skipped {
    /// Blocks of `x` (width 32) that were skipped.
    pub blocks_skipped: usize,
    pub blocks_total: usize,
    /// Fraction of ‖x‖² that sat in the skipped blocks.
    pub energy_dropped: f64,
}

/// Which blocks of `x` are active: those whose largest magnitude exceeds `threshold`.
pub fn active_blocks(x: &[f32], threshold: f32) -> (Vec<bool>, Skipped) {
    let flags: Vec<bool> = x
        .chunks(BLOCK)
        .map(|b| b.iter().any(|v| v.abs() > threshold))
        .collect();
    let total_energy: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum();
    let dropped: f64 = x
        .chunks(BLOCK)
        .zip(&flags)
        .filter(|(_, a)| !**a)
        .map(|(b, _)| b.iter().map(|v| (*v as f64).powi(2)).sum::<f64>())
        .sum();
    let skipped = Skipped {
        blocks_skipped: flags.iter().filter(|a| !**a).count(),
        blocks_total: flags.len(),
        energy_dropped: if total_energy > 0.0 {
            dropped / total_energy
        } else {
            0.0
        },
    };
    (flags, skipped)
}

/// `y = W·x` visiting only the active blocks of `x`. Requires a block format
/// and `cols` a multiple of the block size.
pub fn matvec_active(m: &QuantMatrix, x: &[f32], active: &[bool], y: &mut [f32]) {
    assert!(
        !matches!(m.format, Format::F32 | Format::F16),
        "block formats only"
    );
    assert_eq!(x.len(), m.cols);
    assert_eq!(y.len(), m.rows);
    assert_eq!(active.len(), m.cols / BLOCK);
    let rb = m.format.row_bytes(m.cols);
    let bb = m.format.block_bytes();
    let mut tmp = [0f32; BLOCK];
    for (r, yr) in y.iter_mut().enumerate() {
        let row = &m.data[r * rb..(r + 1) * rb];
        let mut acc = 0f32;
        for (b, on) in active.iter().enumerate() {
            if !*on {
                continue;
            }
            dequantize_row(m.format, &row[b * bb..(b + 1) * bb], &mut tmp);
            acc += tmp
                .iter()
                .zip(&x[b * BLOCK..(b + 1) * BLOCK])
                .map(|(w, v)| w * v)
                .sum::<f32>();
        }
        *yr = acc;
    }
}

/// Each block's largest magnitude and energy, quietest first.
fn by_loudness(x: &[f32]) -> Vec<(f32, f64, usize)> {
    let mut v: Vec<(f32, f64, usize)> = x
        .chunks(BLOCK)
        .enumerate()
        .map(|(i, b)| {
            (
                b.iter().fold(0f32, |m, v| m.max(v.abs())),
                crate::vmath::sum_squares(b),
                i,
            )
        })
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v
}

/// The largest threshold whose dropped energy stays within `max_energy_dropped`.
pub fn choose_threshold(x: &[f32], max_energy_dropped: f64) -> f32 {
    let blocks = by_loudness(x);
    let budget = blocks.iter().map(|b| b.1).sum::<f64>() * max_energy_dropped;
    let (mut best, mut dropped) = (0.0f32, 0.0);
    let mut i = 0;
    while i < blocks.len() {
        // blocks with the same maximum fall under the same threshold
        let top = blocks[i].0;
        let j = i + blocks[i..].iter().take_while(|b| b.0 == top).count();
        dropped += blocks[i..j].iter().map(|b| b.1).sum::<f64>();
        if dropped > budget {
            break;
        }
        best = top;
        i = j;
    }
    best
}

/// Zeroes the quietest 32-wide blocks of `x`, up to `max_energy_dropped` of its energy. The int8 kernels pass over weight
/// blocks whose inputs are all zero. Returns (blocks that are zero now, all blocks).
pub fn silence(x: &mut [f32], max_energy_dropped: f64) -> (usize, usize) {
    let t = choose_threshold(x, max_energy_dropped);
    let (mut zero, mut all) = (0, 0);
    for b in x.chunks_mut(BLOCK) {
        all += 1;
        if b.iter().all(|v| v.abs() <= t) {
            b.fill(0.0);
            zero += 1;
        }
    }
    (zero, all)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// A ReLU-like activation: most blocks are exactly zero, a few are live.
    fn relu_like(blocks: usize, live: &[usize]) -> Vec<f32> {
        let mut x = vec![0.0f32; blocks * BLOCK];
        for (k, b) in live.iter().enumerate() {
            x[b * BLOCK..(b + 1) * BLOCK].copy_from_slice(&data(BLOCK, 100 + k as u64));
        }
        x
    }

    #[test]
    fn skipping_exactly_zero_blocks_changes_nothing() {
        let (rows, blocks) = (16, 12);
        let m = QuantMatrix::quantize(
            Format::Q8_0,
            &data(rows * blocks * BLOCK, 1),
            blocks * BLOCK,
            None,
        );
        let x = relu_like(blocks, &[1, 7]);
        let (flags, info) = active_blocks(&x, 0.0);
        assert_eq!(
            (info.blocks_skipped, info.blocks_total, info.energy_dropped),
            (10, 12, 0.0)
        );
        let (mut dense, mut sparse) = (vec![0.0; rows], vec![0.0; rows]);
        m.matvec(&x, &mut dense);
        matvec_active(&m, &x, &flags, &mut sparse);
        for (a, b) in dense.iter().zip(&sparse) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn thresholding_trades_error_for_skipped_work_monotonically() {
        let (rows, blocks) = (24, 16);
        let m = QuantMatrix::quantize(
            Format::Q5_0,
            &data(rows * blocks * BLOCK, 2),
            blocks * BLOCK,
            None,
        );
        // live blocks of decreasing loudness, the rest faint noise
        let mut x: Vec<f32> = data(blocks * BLOCK, 3).iter().map(|v| v * 0.01).collect();
        for (k, b) in [0usize, 3, 5, 9].iter().enumerate() {
            for v in &mut x[b * BLOCK..(b + 1) * BLOCK] {
                *v = data(1, 50 + (b * BLOCK) as u64)[0].signum() * (2.0 - k as f32 * 0.4);
            }
        }
        let mut dense = vec![0.0; rows];
        m.matvec(&x, &mut dense);
        let norm: f64 = dense
            .iter()
            .map(|v| (*v as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let mut last = (0usize, 0.0f64);
        for t in [0.0f32, 0.02, 0.5, 5.0] {
            let (flags, info) = active_blocks(&x, t);
            let mut y = vec![0.0; rows];
            matvec_active(&m, &x, &flags, &mut y);
            let err = (dense
                .iter()
                .zip(&y)
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum::<f64>())
            .sqrt()
                / norm;
            assert!(
                info.blocks_skipped >= last.0,
                "a higher threshold never skips fewer blocks"
            );
            assert!(
                err <= info.energy_dropped.sqrt() * 3.0 + 1e-6,
                "error {err} should track dropped energy {}",
                info.energy_dropped
            );
            last = (info.blocks_skipped, err);
        }
        assert_eq!(last.0, 16, "a huge threshold skips everything");
    }

    #[test]
    fn the_threshold_chooser_respects_the_energy_budget() {
        let mut x: Vec<f32> = data(8 * BLOCK, 4).iter().map(|v| v * 0.05).collect();
        for v in &mut x[2 * BLOCK..3 * BLOCK] {
            *v = 3.0;
        }
        let t = choose_threshold(&x, 0.01);
        let (_, info) = active_blocks(&x, t);
        assert!(
            info.energy_dropped <= 0.01 && info.blocks_skipped >= 5,
            "{info:?} at {t}"
        );
        // asking for no loss drops only exact zeros
        assert_eq!(
            active_blocks(&x, choose_threshold(&x, 0.0))
                .1
                .energy_dropped,
            0.0
        );
        assert_eq!(choose_threshold(&[0.0; 64], 0.5), 0.0);
        // silencing drops what the threshold says and nothing louder
        let mut y = x.clone();
        let (zero, all) = silence(&mut y, 0.01);
        assert_eq!((zero, all), (info.blocks_skipped, info.blocks_total));
        assert_eq!(y[2 * BLOCK..3 * BLOCK], x[2 * BLOCK..3 * BLOCK]);
    }
}
