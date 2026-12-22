//! Q4_0 repacked four rows at a time ("Q4x4").
//!
//! The canonical ggml layout stores each row's blocks contiguously, so a
//! kernel computing several rows walks several streams. Repacking groups
//! four rows: per block column, the four scales come first, then the packed
//! nibbles interleaved byte-by-byte across the rows. One pass over `x` then
//! feeds four dot products and every load is sequential. The mapping is
//! lossless and reversible, so the canonical (portable, content-addressed)
//! form stays the one on the network and this is a local derived artifact.

use crate::formats::{BLOCK, Format, QuantMatrix};
use half::f16;

const ROWS: usize = 4;
const BLOCK_Q: usize = 18; // f16 scale + 16 nibble bytes

#[derive(Clone, Debug, PartialEq)]
pub struct Q4x4 {
    pub rows: usize,
    pub cols: usize,
    /// For each row group, for each block: 4×2 scale bytes, then 16×4 interleaved nibble bytes.
    pub data: Vec<u8>,
}

const GROUP_BLOCK_BYTES: usize = ROWS * 2 + 16 * ROWS;

/// Repacks a canonical Q4_0 matrix. Requires `rows % 4 == 0`.
pub fn repack(m: &QuantMatrix) -> Option<Q4x4> {
    if m.format != Format::Q4_0 || !m.rows.is_multiple_of(ROWS) || !m.cols.is_multiple_of(BLOCK) {
        return None;
    }
    let blocks = m.cols / BLOCK;
    let rb = blocks * BLOCK_Q;
    let mut data = Vec::with_capacity(m.rows / ROWS * blocks * GROUP_BLOCK_BYTES);
    for g in 0..m.rows / ROWS {
        for b in 0..blocks {
            let blk = |r: usize| &m.data[(g * ROWS + r) * rb + b * BLOCK_Q..][..BLOCK_Q];
            for r in 0..ROWS {
                data.extend_from_slice(&blk(r)[..2]);
            }
            for j in 0..16 {
                for r in 0..ROWS {
                    data.push(blk(r)[2 + j]);
                }
            }
        }
    }
    Some(Q4x4 {
        rows: m.rows,
        cols: m.cols,
        data,
    })
}

impl Q4x4 {
    /// Exact inverse of [`repack`].
    pub fn unpack(&self) -> QuantMatrix {
        let blocks = self.cols / BLOCK;
        let rb = blocks * BLOCK_Q;
        let mut out = vec![0u8; self.rows * rb];
        for g in 0..self.rows / ROWS {
            for b in 0..blocks {
                let src = &self.data[(g * blocks + b) * GROUP_BLOCK_BYTES..][..GROUP_BLOCK_BYTES];
                for r in 0..ROWS {
                    let dst = &mut out[(g * ROWS + r) * rb + b * BLOCK_Q..][..BLOCK_Q];
                    dst[..2].copy_from_slice(&src[r * 2..r * 2 + 2]);
                    for j in 0..16 {
                        dst[2 + j] = src[ROWS * 2 + j * ROWS + r];
                    }
                }
            }
        }
        QuantMatrix {
            format: Format::Q4_0,
            rows: self.rows,
            cols: self.cols,
            data: out.into(),
        }
    }

    /// `y = W·x`, four rows per pass over `x`.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        let blocks = self.cols / BLOCK;
        for (g, yg) in y.chunks_exact_mut(ROWS).enumerate() {
            let mut acc = [0f32; ROWS];
            for b in 0..blocks {
                let src = &self.data[(g * blocks + b) * GROUP_BLOCK_BYTES..][..GROUP_BLOCK_BYTES];
                let xs = &x[b * BLOCK..(b + 1) * BLOCK];
                let mut lo = [0f32; ROWS]; // sums over the low-nibble half
                let mut hi = [0f32; ROWS];
                for j in 0..16 {
                    let (xl, xh) = (xs[j], xs[j + 16]);
                    for r in 0..ROWS {
                        let byte = src[ROWS * 2 + j * ROWS + r];
                        lo[r] += ((byte & 0xF) as i32 - 8) as f32 * xl;
                        hi[r] += ((byte >> 4) as i32 - 8) as f32 * xh;
                    }
                }
                for r in 0..ROWS {
                    let d = f16::from_le_bytes([src[r * 2], src[r * 2 + 1]]).to_f32();
                    acc[r] += (lo[r] + hi[r]) * d;
                }
            }
            yg.copy_from_slice(&acc);
        }
    }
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

    #[test]
    fn repacking_is_lossless_and_reversible() {
        let m = QuantMatrix::quantize(Format::Q4_0, &data(16 * 96, 1), 96, None);
        let p = repack(&m).unwrap();
        assert_eq!(p.data.len(), m.data.len(), "same size, different order");
        assert_ne!(p.data[..], m.data[..]);
        assert_eq!(p.unpack().data, m.data);
    }

    #[test]
    fn the_four_row_kernel_matches_the_canonical_kernel() {
        let (rows, cols) = (12, 128);
        let m = QuantMatrix::quantize(Format::Q4_0, &data(rows * cols, 2), cols, None);
        let x = data(cols, 3);
        let (mut want, mut got) = (vec![0.0; rows], vec![0.0; rows]);
        m.matvec(&x, &mut want);
        repack(&m).unwrap().matvec(&x, &mut got);
        for (a, b) in want.iter().zip(&got) {
            assert!((a - b).abs() < 1e-4 * a.abs().max(1.0), "{a} vs {b}");
        }
    }

    #[test]
    fn unsupported_shapes_and_formats_are_refused() {
        let q8 = QuantMatrix::quantize(Format::Q8_0, &data(4 * 64, 4), 64, None);
        assert!(repack(&q8).is_none());
        let three = QuantMatrix::quantize(Format::Q4_0, &data(3 * 64, 5), 64, None);
        assert!(repack(&three).is_none(), "rows must be a multiple of four");
    }
}
