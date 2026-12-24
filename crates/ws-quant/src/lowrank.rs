//! Low-rank factorisation of weight *differences*. A fine-tune's change to a
//! weight matrix is often close to low rank, so `ΔW ≈ U·V` with rank r
//! stores `r·(rows+cols)` numbers instead of `rows·cols`. The factors come
//! from block power (subspace) iteration with re-orthogonalisation, and the
//! residual is reported so a caller can reject a rank that loses too much.

#[derive(Clone, Debug)]
pub struct LowRank {
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    /// `[rows, rank]`
    pub u: Vec<f32>,
    /// `[rank, cols]`
    pub v: Vec<f32>,
}

fn matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            if aip != 0.0 {
                for j in 0..n {
                    out[i * n + j] += aip * b[p * n + j];
                }
            }
        }
    }
    out
}

fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut t = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            t[j * m + i] = a[i * n + j];
        }
    }
    t
}

/// Modified Gram–Schmidt on the columns of `q` (`m × r`).
fn orthonormalise(q: &mut [f64], m: usize, r: usize) {
    for j in 0..r {
        for p in 0..j {
            let dot: f64 = (0..m).map(|i| q[i * r + j] * q[i * r + p]).sum();
            for i in 0..m {
                q[i * r + j] -= dot * q[i * r + p];
            }
        }
        let norm: f64 = (0..m).map(|i| q[i * r + j].powi(2)).sum::<f64>().sqrt();
        if norm > 1e-300 {
            for i in 0..m {
                q[i * r + j] /= norm;
            }
        }
    }
}

/// Rank-`rank` approximation of `delta` (`rows × cols`).
pub fn factorise(
    delta: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    iters: usize,
) -> Option<LowRank> {
    if delta.len() != rows * cols || rank == 0 || rank > rows.min(cols) {
        return None;
    }
    let a: Vec<f64> = delta.iter().map(|x| *x as f64).collect();
    let at = transpose(&a, rows, cols);
    // deterministic start
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut q: Vec<f64> = (0..cols * rank)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f64 / (1u64 << 24) as f64) - 0.5
        })
        .collect();
    orthonormalise(&mut q, cols, rank);
    for _ in 0..iters.max(1) {
        let mut p = matmul(&a, rows, cols, &q, rank); // rows × rank
        orthonormalise(&mut p, rows, rank);
        q = matmul(&at, cols, rows, &p, rank); // cols × rank
        orthonormalise(&mut q, cols, rank);
    }
    // project: delta ≈ (A·Q)·Qᵀ
    let u = matmul(&a, rows, cols, &q, rank); // rows × rank
    let v = transpose(&q, cols, rank); // rank × cols
    Some(LowRank {
        rows,
        cols,
        rank,
        u: u.iter().map(|x| *x as f32).collect(),
        v: v.iter().map(|x| *x as f32).collect(),
    })
}

impl LowRank {
    pub fn reconstruct(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for i in 0..self.rows {
            for p in 0..self.rank {
                let u = self.u[i * self.rank + p];
                for j in 0..self.cols {
                    out[i * self.cols + j] += u * self.v[p * self.cols + j];
                }
            }
        }
        out
    }

    /// `y = (U·V)·x` without forming the full matrix.
    pub fn apply(&self, x: &[f32], y: &mut [f32]) {
        let mut t = vec![0.0f32; self.rank];
        for (p, tp) in t.iter_mut().enumerate() {
            *tp = self.v[p * self.cols..(p + 1) * self.cols]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum();
        }
        for (i, yi) in y.iter_mut().enumerate() {
            *yi = self.u[i * self.rank..(i + 1) * self.rank]
                .iter()
                .zip(&t)
                .map(|(a, b)| a * b)
                .sum();
        }
    }

    pub fn stored_values(&self) -> usize {
        self.rank * (self.rows + self.cols)
    }

    /// Relative Frobenius residual against the original.
    pub fn residual(&self, original: &[f32]) -> f64 {
        let r = self.reconstruct();
        let num: f64 = original
            .iter()
            .zip(&r)
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum();
        let den: f64 = original.iter().map(|a| (*a as f64).powi(2)).sum();
        if den == 0.0 { 0.0 } else { (num / den).sqrt() }
    }
}

/// The smallest rank (up to `max_rank`) whose residual is below `tolerance`
/// *and* that actually saves space; `None` means store the delta densely.
///
/// One factorisation serves every rank: subspace iteration orders its directions by the energy they
/// carry, and with orthonormal directions `q` the residual at rank `r` is `‖A‖² − Σ_{j<r} ‖A·q_j‖²`.
pub fn choose_rank(
    delta: &[f32],
    rows: usize,
    cols: usize,
    max_rank: usize,
    tolerance: f64,
) -> Option<LowRank> {
    let top = max_rank.min(rows).min(cols);
    let full = factorise(delta, rows, cols, top, 4)?;
    let total: f64 = delta.iter().map(|v| (*v as f64).powi(2)).sum();
    let mut left = total;
    for r in 1..=top {
        if r * (rows + cols) >= rows * cols {
            return None;
        }
        left -= (0..rows)
            .map(|i| (full.u[i * top + r - 1] as f64).powi(2))
            .sum::<f64>();
        // f32 factors leave a floor of about 1e-7 relative, below any tolerance worth asking for
        if total == 0.0 || (left.max(0.0) / total).sqrt() <= tolerance {
            return Some(full.truncated(r));
        }
    }
    None
}

impl LowRank {
    /// The first `rank` directions.
    pub fn truncated(&self, rank: usize) -> LowRank {
        let rank = rank.min(self.rank);
        LowRank {
            rows: self.rows,
            cols: self.cols,
            rank,
            u: self
                .u
                .chunks_exact(self.rank)
                .flat_map(|r| r[..rank].iter().copied())
                .collect(),
            v: self.v[..rank * self.cols].to_vec(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u64) -> impl FnMut() -> f32 {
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

    /// A matrix of exact rank `r`.
    fn rank_r(rows: usize, cols: usize, r: usize, seed: u64) -> Vec<f32> {
        let mut g = lcg(seed);
        let a: Vec<f32> = (0..rows * r).map(|_| g()).collect();
        let b: Vec<f32> = (0..r * cols).map(|_| g()).collect();
        let mut m = vec![0.0; rows * cols];
        for i in 0..rows {
            for p in 0..r {
                for j in 0..cols {
                    m[i * cols + j] += a[i * r + p] * b[p * cols + j];
                }
            }
        }
        m
    }

    #[test]
    fn an_exactly_low_rank_matrix_is_recovered() {
        let m = rank_r(48, 64, 4, 1);
        let f = factorise(&m, 48, 64, 4, 10).unwrap();
        assert!(f.residual(&m) < 1e-4, "{}", f.residual(&m));
        assert!(f.stored_values() < 48 * 64 / 4);
        // applying the factors equals multiplying by the reconstruction
        let mut g = lcg(9);
        let x: Vec<f32> = (0..64).map(|_| g()).collect();
        let mut y = vec![0.0; 48];
        f.apply(&x, &mut y);
        for (i, yi) in y.iter().enumerate() {
            let want: f32 = (0..64).map(|j| m[i * 64 + j] * x[j]).sum();
            assert!(
                (yi - want).abs() < 1e-2 * want.abs().max(1.0),
                "{yi} vs {want}"
            );
        }
    }

    #[test]
    fn too_small_a_rank_leaves_a_measurable_residual_and_choose_rank_finds_the_true_one() {
        let mut m = rank_r(40, 40, 3, 2);
        let mut g = lcg(3);
        m.iter_mut().for_each(|v| *v += g() * 0.01); // small full-rank noise
        assert!(factorise(&m, 40, 40, 1, 10).unwrap().residual(&m) > 0.2);
        let f = choose_rank(&m, 40, 40, 10, 0.05).unwrap();
        assert_eq!(f.rank, 3, "the smallest rank meeting the tolerance");
    }

    #[test]
    fn full_rank_deltas_are_left_dense_and_bad_input_is_rejected() {
        let mut g = lcg(4);
        let noise: Vec<f32> = (0..30 * 30).map(|_| g()).collect();
        assert!(
            choose_rank(&noise, 30, 30, 10, 0.05).is_none(),
            "random noise has no low-rank structure"
        );
        assert!(
            choose_rank(&rank_r(10, 10, 9, 5), 10, 10, 9, 0.001).is_none(),
            "rank 9 of 10×10 saves nothing"
        );
        assert!(
            factorise(&[0.0; 10], 3, 3, 1, 5).is_none()
                && factorise(&[0.0; 9], 3, 3, 0, 5).is_none()
                && factorise(&[0.0; 9], 3, 3, 4, 5).is_none()
        );
        assert_eq!(
            factorise(&[0.0; 16], 4, 4, 2, 3)
                .unwrap()
                .residual(&[0.0; 16]),
            0.0
        );
    }
}
