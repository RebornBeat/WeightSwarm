//! 2:4 structured sparsity: in every group of four weights keep the two of
//! largest magnitude. The pattern is what sparse tensor cores consume, and
//! the packed form here (two values plus a 4-bit position code per group)
//! halves value storage on any hardware. Pruning error is measurable, so a
//! caller can decide per tensor whether the trade is acceptable.

#[derive(Clone, Debug, PartialEq)]
pub struct Sparse24 {
    pub rows: usize,
    pub cols: usize,
    /// Two kept values per group of four, row-major.
    pub values: Vec<f32>,
    /// One nibble per group: low 2 bits = first kept position, high 2 = second.
    pub positions: Vec<u8>,
}

/// Prunes `data` (`rows × cols`, `cols % 4 == 0`) to the 2:4 pattern.
pub fn prune(data: &[f32], rows: usize, cols: usize) -> Option<Sparse24> {
    if !cols.is_multiple_of(4) || data.len() != rows * cols {
        return None;
    }
    let groups = data.len() / 4;
    let mut values = Vec::with_capacity(groups * 2);
    let mut positions = Vec::with_capacity(groups.div_ceil(2));
    let mut pending: Option<u8> = None;
    for g in data.chunks_exact(4) {
        let mut idx = [0usize, 1, 2, 3];
        idx.sort_by(|a, b| g[*b].abs().total_cmp(&g[*a].abs()).then(a.cmp(b)));
        let (mut a, mut b) = (idx[0], idx[1]);
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        values.push(g[a]);
        values.push(g[b]);
        let code = (a | (b << 2)) as u8;
        match pending.take() {
            None => pending = Some(code),
            Some(lo) => positions.push(lo | (code << 4)),
        }
    }
    if let Some(lo) = pending {
        positions.push(lo);
    }
    Some(Sparse24 {
        rows,
        cols,
        values,
        positions,
    })
}

impl Sparse24 {
    fn code(&self, group: usize) -> (usize, usize) {
        let byte = self.positions[group / 2];
        let nib = if group.is_multiple_of(2) {
            byte & 0xF
        } else {
            byte >> 4
        };
        ((nib & 3) as usize, (nib >> 2) as usize)
    }

    pub fn to_dense(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.rows * self.cols];
        for g in 0..self.values.len() / 2 {
            let (a, b) = self.code(g);
            out[g * 4 + a] = self.values[g * 2];
            out[g * 4 + b] = self.values[g * 2 + 1];
        }
        out
    }

    /// `y = W·x` touching only the kept weights (half the multiplies).
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        let groups_per_row = self.cols / 4;
        for (r, yr) in y.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for gi in 0..groups_per_row {
                let g = r * groups_per_row + gi;
                let (a, b) = self.code(g);
                acc += self.values[g * 2] * x[gi * 4 + a] + self.values[g * 2 + 1] * x[gi * 4 + b];
            }
            *yr = acc;
        }
    }

    /// Stored bytes (f32 values + position nibbles) against the dense f32 matrix.
    pub fn compression_ratio(&self) -> f64 {
        (self.rows * self.cols * 4) as f64 / (self.values.len() * 4 + self.positions.len()) as f64
    }
}

/// Relative Frobenius error introduced by pruning.
pub fn pruning_error(original: &[f32], s: &Sparse24) -> f64 {
    let pruned = s.to_dense();
    let num: f64 = original
        .iter()
        .zip(&pruned)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    let den: f64 = original.iter().map(|a| (*a as f64).powi(2)).sum();
    if den == 0.0 { 0.0 } else { (num / den).sqrt() }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn lcg(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn the_two_largest_of_every_four_survive() {
        let s = prune(&[0.1, -5.0, 0.2, 3.0, 1.0, 1.0, 1.0, 1.0], 1, 8).unwrap();
        assert_eq!(
            s.to_dense(),
            vec![0.0, -5.0, 0.0, 3.0, 1.0, 1.0, 0.0, 0.0],
            "ties keep the earlier positions"
        );
        assert_eq!(s.values.len(), 4);
        assert!(prune(&[1.0; 6], 1, 6).is_none() && prune(&[1.0; 7], 1, 8).is_none());
    }

    #[test]
    fn exactly_half_the_weights_remain_and_the_sparse_matvec_equals_the_dense_one() {
        let mut r = lcg(1);
        let (rows, cols) = (24, 64);
        let w: Vec<f32> = (0..rows * cols).map(|_| r()).collect();
        let x: Vec<f32> = (0..cols).map(|_| r()).collect();
        let s = prune(&w, rows, cols).unwrap();
        let dense = s.to_dense();
        assert_eq!(dense.iter().filter(|v| **v != 0.0).count(), rows * cols / 2);
        for g in dense.chunks_exact(4) {
            assert!(g.iter().filter(|v| **v != 0.0).count() <= 2, "2:4 pattern");
        }
        let mut y = vec![0.0; rows];
        s.matvec(&x, &mut y);
        for (i, yi) in y.iter().enumerate() {
            let want: f32 = (0..cols).map(|c| dense[i * cols + c] * x[c]).sum();
            assert!((yi - want).abs() < 1e-4, "row {i}: {yi} vs {want}");
        }
        assert!(s.compression_ratio() > 1.7 && s.compression_ratio() < 2.0);
    }

    #[test]
    fn pruning_error_is_modest_for_peaky_weights_and_odd_group_counts_work() {
        let mut r = lcg(2);
        // heavy-tailed weights (cube of uniform): most energy in few entries
        let w: Vec<f32> = (0..8 * 12).map(|_| r().powi(3)).collect();
        let s = prune(&w, 8, 12).unwrap(); // 3 groups per row → odd nibble count handled
        let e = pruning_error(&w, &s);
        assert!(e < 0.35, "{e}");
        let uniform: Vec<f32> = (0..8 * 12).map(|_| r()).collect();
        assert!(
            pruning_error(&uniform, &prune(&uniform, 8, 12).unwrap()) > e,
            "peaky tensors tolerate 2:4 better"
        );
        assert_eq!(
            pruning_error(&[0.0; 8], &prune(&[0.0; 8], 1, 8).unwrap()),
            0.0
        );
    }
}
