//! Descriptive statistics and bootstrap inference. Everything is
//! deterministic given a seed so benchmark reports are reproducible.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub n: usize,
    pub mean: f64,
    pub stddev: f64,
    pub min: f64,
    pub max: f64,
    pub p50: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
}

/// Linear-interpolated quantile of an already sorted slice (`q` in 0..=1).
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    match sorted.len() {
        0 => f64::NAN,
        1 => sorted[0],
        n => {
            let pos = q.clamp(0.0, 1.0) * (n - 1) as f64;
            let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
            sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
        }
    }
}

/// Non-finite samples are ignored.
pub fn summarize(samples: &[f64]) -> Summary {
    let mut v: Vec<f64> = samples.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return Summary::default();
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    let mean = v.iter().sum::<f64>() / n as f64;
    let var = if n > 1 {
        v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64
    } else {
        0.0
    };
    Summary {
        n,
        mean,
        stddev: var.sqrt(),
        min: v[0],
        max: v[n - 1],
        p50: quantile_sorted(&v, 0.50),
        p90: quantile_sorted(&v, 0.90),
        p95: quantile_sorted(&v, 0.95),
        p99: quantile_sorted(&v, 0.99),
    }
}

/// xorshift64* — small, fast, reproducible.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Percentile bootstrap confidence interval for `stat` over `samples`.
/// Returns `(lo, hi)` for confidence `conf` (e.g. 0.95).
pub fn bootstrap_ci(
    samples: &[f64],
    stat: impl Fn(&[f64]) -> f64,
    iters: usize,
    conf: f64,
    seed: u64,
) -> (f64, f64) {
    let v: Vec<f64> = samples.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mut rng = Rng::new(seed);
    let mut stats = Vec::with_capacity(iters);
    let mut buf = vec![0.0; v.len()];
    for _ in 0..iters.max(1) {
        for b in buf.iter_mut() {
            *b = v[rng.below(v.len())];
        }
        stats.push(stat(&buf));
    }
    stats.sort_by(|a, b| a.total_cmp(b));
    let alpha = (1.0 - conf) / 2.0;
    (
        quantile_sorted(&stats, alpha),
        quantile_sorted(&stats, 1.0 - alpha),
    )
}

pub fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len().max(1) as f64
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    /// Geometric-mean ratio candidate / baseline over the paired runs.
    pub ratio: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    /// The whole interval lies beyond 1.0 by at least [`PRACTICAL_MARGIN`]:
    /// the difference is both detectable and large enough to matter.
    pub significant: bool,
    pub pairs: usize,
}

/// Differences smaller than this (0.5%) are never reported as wins, however
/// tight the interval: they are inside run-to-run drift of real hardware.
pub const PRACTICAL_MARGIN: f64 = 0.005;

/// Compares paired runs (same workload, same order) of a baseline and a
/// candidate. The ratio is a geometric mean, with a bootstrap CI on the
/// log-ratios. For latencies, a ratio < 1 is an improvement; for
/// throughputs, > 1.
pub fn compare_paired(baseline: &[f64], candidate: &[f64], seed: u64) -> Option<Comparison> {
    if baseline.len() != candidate.len() || baseline.is_empty() {
        return None;
    }
    let logs: Vec<f64> = baseline
        .iter()
        .zip(candidate)
        .filter(|(b, c)| **b > 0.0 && **c > 0.0 && b.is_finite() && c.is_finite())
        .map(|(b, c)| (c / b).ln())
        .collect();
    if logs.is_empty() {
        return None;
    }
    let (lo, hi) = bootstrap_ci(&logs, mean, 2000, 0.95, seed);
    let (ratio, ci_low, ci_high) = (mean(&logs).exp(), lo.exp(), hi.exp());
    Some(Comparison {
        ratio,
        ci_low,
        ci_high,
        significant: ci_low > 1.0 + PRACTICAL_MARGIN || ci_high < 1.0 - PRACTICAL_MARGIN,
        pairs: logs.len(),
    })
}

/// Median absolute deviation (scaled to be comparable to a standard deviation).
pub fn mad(xs: &[f64]) -> f64 {
    let mut v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let med = quantile_sorted(&v, 0.5);
    let mut dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
    dev.sort_by(|a, b| a.total_cmp(b));
    quantile_sorted(&dev, 0.5) * 1.4826
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_is_correct() {
        let s = summarize(&[1.0, 2.0, 3.0, 4.0, 5.0, f64::NAN]);
        assert_eq!((s.n, s.mean, s.min, s.max, s.p50), (5, 3.0, 1.0, 5.0, 3.0));
        assert!((s.stddev - 1.5811388).abs() < 1e-6);
        assert!((s.p90 - 4.6).abs() < 1e-9);
        assert_eq!(summarize(&[]).n, 0);
        assert_eq!(summarize(&[7.0]).p99, 7.0);
    }

    #[test]
    fn bootstrap_interval_brackets_the_truth_and_is_deterministic() {
        let mut rng = Rng::new(5);
        let xs: Vec<f64> = (0..400).map(|_| 10.0 + (rng.unit() - 0.5) * 4.0).collect();
        let (lo, hi) = bootstrap_ci(&xs, mean, 1000, 0.95, 1);
        assert!(lo < 10.0 && 10.0 < hi, "({lo}, {hi})");
        assert!(hi - lo < 0.5);
        assert_eq!(bootstrap_ci(&xs, mean, 1000, 0.95, 1), (lo, hi));
    }

    #[test]
    fn paired_comparison_detects_real_gains_and_not_noise() {
        let mut rng = Rng::new(9);
        let base: Vec<f64> = (0..40)
            .map(|_| 100.0 * (1.0 + (rng.unit() - 0.5) * 0.1))
            .collect();
        let faster: Vec<f64> = base
            .iter()
            .map(|b| b * 1.15 * (1.0 + (rng.unit() - 0.5) * 0.02))
            .collect();
        let c = compare_paired(&base, &faster, 3).unwrap();
        assert!(c.significant && (c.ratio - 1.15).abs() < 0.02, "{c:?}");
        let same: Vec<f64> = base
            .iter()
            .map(|b| b * (1.0 + (rng.unit() - 0.5) * 0.02))
            .collect();
        let c = compare_paired(&base, &same, 3).unwrap();
        assert!(!c.significant, "noise flagged as a win: {c:?}");
        assert!(compare_paired(&[1.0], &[1.0, 2.0], 0).is_none());
        assert!(compare_paired(&[], &[], 0).is_none());
    }

    #[test]
    fn mad_ignores_outliers() {
        let m = mad(&[10.0, 10.1, 9.9, 10.05, 9.95, 1000.0]);
        assert!(m < 0.2, "{m}");
    }
}
