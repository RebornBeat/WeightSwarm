//! Population aggregation: turning many users' measurements into priors
//! without learning anything about any one of them, and without letting a
//! few liars steer everyone's configuration.
//!
//! Defences, in order:
//! 1. one report per (reporter, key) — the latest wins — so volume cannot
//!    buy influence;
//! 2. nothing is published below a minimum number of distinct reporters
//!    (k-anonymity); sparse keys are served from coarser cohorts;
//! 3. robust statistics (median, MAD-based outlier rejection) bound what
//!    any minority can do;
//! 4. optional Laplace noise on published histograms.
//!
//! The result is always a *prior*: callers blend it with local data.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::profile::ProfileKey;
use crate::stats::{Rng, mad, quantile_sorted};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    /// A rotating pseudonym, never a stable user identifier.
    pub reporter: String,
    pub key: ProfileKey,
    pub metric: String,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Published {
    pub level: usize,
    pub reporters: usize,
    pub median: f64,
    pub p25: f64,
    pub p75: f64,
    pub rejected_outliers: usize,
}

pub struct Aggregator {
    min_reporters: usize,
    outlier_z: f64,
    /// (key, metric) → reporter → value
    data: HashMap<(ProfileKey, String), HashMap<String, f64>>,
}

impl Aggregator {
    pub fn new(min_reporters: usize) -> Self {
        Aggregator {
            min_reporters: min_reporters.max(2),
            outlier_z: 5.0,
            data: HashMap::new(),
        }
    }

    pub fn submit(&mut self, r: Report) {
        if !r.value.is_finite() {
            return;
        }
        self.data
            .entry((r.key, r.metric))
            .or_default()
            .insert(r.reporter, r.value);
    }

    /// The robust summary for `key`/`metric` at the finest level that
    /// satisfies k-anonymity.
    pub fn publish(&self, key: &ProfileKey, metric: &str) -> Option<Published> {
        for level in 0..=4 {
            let g = key.generalize(level);
            let mut by_reporter: HashMap<&str, f64> = HashMap::new();
            for ((k, m), reps) in &self.data {
                if m == metric && k.generalize(level) == g {
                    for (who, v) in reps {
                        by_reporter.insert(who.as_str(), *v);
                    }
                }
            }
            if by_reporter.len() < self.min_reporters {
                continue;
            }
            let values: Vec<f64> = by_reporter.values().copied().collect();
            let mut sorted = values.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let med = quantile_sorted(&sorted, 0.5);
            let spread = mad(&values);
            let kept: Vec<f64> = if spread > 0.0 && values.len() >= 8 {
                values
                    .iter()
                    .copied()
                    .filter(|v| ((v - med) / spread).abs() <= self.outlier_z)
                    .collect()
            } else {
                values.clone()
            };
            if kept.len() < self.min_reporters {
                continue;
            }
            let mut kept_sorted = kept.clone();
            kept_sorted.sort_by(|a, b| a.total_cmp(b));
            return Some(Published {
                level,
                reporters: kept.len(),
                median: quantile_sorted(&kept_sorted, 0.5),
                p25: quantile_sorted(&kept_sorted, 0.25),
                p75: quantile_sorted(&kept_sorted, 0.75),
                rejected_outliers: values.len() - kept.len(),
            });
        }
        None
    }
}

/// Blends a population prior with local observations. With no local data the
/// prior is returned unchanged; as `local_n` grows, the local mean dominates.
/// `prior_strength` is the prior's weight in pseudo-observations.
pub fn blend(prior: f64, local_mean: f64, local_n: usize, prior_strength: f64) -> f64 {
    let n = local_n as f64;
    (prior * prior_strength + local_mean * n) / (prior_strength + n)
}

/// Per-(layer, expert) activation counts for one (model, task) cohort.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExpertHistogram {
    pub layers: Vec<Vec<u64>>,
}

impl ExpertHistogram {
    pub fn new(layers: usize, experts: usize) -> Self {
        ExpertHistogram {
            layers: vec![vec![0; experts]; layers],
        }
    }

    pub fn record(&mut self, layer: usize, expert: usize) {
        if let Some(c) = self.layers.get_mut(layer).and_then(|l| l.get_mut(expert)) {
            *c += 1;
        }
    }

    pub fn merge(&mut self, other: &ExpertHistogram) -> bool {
        if self.layers.len() != other.layers.len()
            || self
                .layers
                .iter()
                .zip(&other.layers)
                .any(|(a, b)| a.len() != b.len())
        {
            return false;
        }
        for (a, b) in self.layers.iter_mut().zip(&other.layers) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += *y;
            }
        }
        true
    }

    /// Per-layer probability distribution with Dirichlet(`alpha`) smoothing,
    /// so unseen experts keep a small non-zero prior.
    pub fn prior(&self, alpha: f64) -> Vec<Vec<f64>> {
        self.layers
            .iter()
            .map(|l| {
                let total: f64 = l.iter().map(|c| *c as f64).sum::<f64>() + alpha * l.len() as f64;
                l.iter().map(|c| (*c as f64 + alpha) / total).collect()
            })
            .collect()
    }

    /// Adds Laplace(`scale`) noise to every count (clamped at zero): the
    /// published histogram no longer reveals whether any single user's
    /// routing contributed.
    pub fn with_noise(&self, scale: f64, seed: u64) -> ExpertHistogram {
        let mut rng = Rng::new(seed);
        let layers = self
            .layers
            .iter()
            .map(|l| {
                l.iter()
                    .map(|c| {
                        let u = rng.unit() - 0.5;
                        let noise = -scale * u.signum() * (1.0 - 2.0 * u.abs()).max(1e-12).ln();
                        (*c as f64 + noise).round().max(0.0) as u64
                    })
                    .collect()
            })
            .collect();
        ExpertHistogram { layers }
    }

    /// Experts of `layer` ordered by popularity (descending), ties by index.
    pub fn ranked(&self, layer: usize) -> Vec<usize> {
        let Some(l) = self.layers.get(layer) else {
            return Vec::new();
        };
        let mut idx: Vec<usize> = (0..l.len()).collect();
        idx.sort_by(|a, b| l[*b].cmp(&l[*a]).then(a.cmp(b)));
        idx
    }
}

/// Merges per-reporter histograms, publishing only when enough distinct
/// reporters contributed.
pub fn merge_histograms(
    parts: &BTreeMap<String, ExpertHistogram>,
    min_reporters: usize,
) -> Option<ExpertHistogram> {
    if parts.len() < min_reporters {
        return None;
    }
    let mut it = parts.values();
    let mut acc = it.next()?.clone();
    for h in it {
        if !acc.merge(h) {
            return None;
        }
    }
    Some(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(hw: &str) -> ProfileKey {
        ProfileKey {
            family: "moe".into(),
            model_core: "m".into(),
            target: "decode".into(),
            capsule: "c".into(),
            hardware: hw.into(),
            runtime: "r".into(),
            workload: "chat".into(),
        }
    }

    fn rep(who: &str, hw: &str, v: f64) -> Report {
        Report {
            reporter: who.into(),
            key: key(hw),
            metric: "decode_tps".into(),
            value: v,
        }
    }

    #[test]
    fn k_anonymity_withholds_small_cohorts() {
        let mut a = Aggregator::new(5);
        for i in 0..4 {
            a.submit(rep(&format!("u{i}"), "nvidia/4090", 100.0));
        }
        assert!(a.publish(&key("nvidia/4090"), "decode_tps").is_none());
        a.submit(rep("u4", "nvidia/4090", 100.0));
        assert_eq!(
            a.publish(&key("nvidia/4090"), "decode_tps")
                .unwrap()
                .reporters,
            5
        );
    }

    #[test]
    fn volume_cannot_buy_influence() {
        let mut a = Aggregator::new(3);
        for i in 0..5 {
            a.submit(rep(&format!("honest{i}"), "amd/7900", 100.0));
        }
        for _ in 0..10_000 {
            a.submit(rep("spammer", "amd/7900", 1_000_000.0)); // same reporter: one vote
        }
        let p = a.publish(&key("amd/7900"), "decode_tps").unwrap();
        assert_eq!(p.reporters, 6);
        assert_eq!(p.median, 100.0);
    }

    #[test]
    fn colluding_minority_outliers_are_rejected() {
        let mut a = Aggregator::new(5);
        for i in 0..20 {
            a.submit(rep(&format!("h{i}"), "apple/m3", 80.0 + (i % 5) as f64));
        }
        for i in 0..4 {
            a.submit(rep(&format!("sybil{i}"), "apple/m3", 5_000.0));
        }
        let p = a.publish(&key("apple/m3"), "decode_tps").unwrap();
        assert_eq!(p.rejected_outliers, 4);
        assert!((80.0..=85.0).contains(&p.median), "{p:?}");
        assert!(p.p75 < 90.0);
    }

    #[test]
    fn sparse_keys_use_coarser_cohorts_and_report_the_level() {
        let mut a = Aggregator::new(5);
        for i in 0..6 {
            a.submit(rep(
                &format!("u{i}"),
                &format!("nvidia/gpu{i}"),
                90.0 + i as f64,
            ));
        }
        // exact hardware has one reporter; the vendor cohort has six
        let p = a.publish(&key("nvidia/gpu0"), "decode_tps").unwrap();
        assert_eq!(p.level, 4);
        assert_eq!(p.reporters, 6);
        assert!(a.publish(&key("intel/arc"), "decode_tps").is_none());
        a.submit(Report {
            value: f64::NAN,
            ..rep("x", "nvidia/gpu0", 0.0)
        });
        assert_eq!(
            a.publish(&key("nvidia/gpu0"), "decode_tps")
                .unwrap()
                .reporters,
            6,
            "non-finite values dropped"
        );
    }

    #[test]
    fn local_data_overrides_the_prior() {
        assert_eq!(blend(100.0, 0.0, 0, 10.0), 100.0);
        let early = blend(100.0, 50.0, 5, 10.0);
        let late = blend(100.0, 50.0, 500, 10.0);
        assert!(
            early > late && late < 52.0 && early > 80.0,
            "{early} {late}"
        );
    }

    #[test]
    fn histograms_merge_smooth_rank_and_noise() {
        let mut a = ExpertHistogram::new(2, 4);
        let mut b = ExpertHistogram::new(2, 4);
        for _ in 0..100 {
            a.record(0, 2);
        }
        for _ in 0..40 {
            b.record(0, 1);
        }
        b.record(1, 3);
        assert!(a.merge(&b));
        assert_eq!(a.ranked(0), vec![2, 1, 0, 3]);
        let p = a.prior(1.0);
        assert!((p[0].iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(p[0][0] > 0.0, "unseen experts keep non-zero prior mass");
        assert!(p[0][2] > p[0][1] && p[0][1] > p[0][0]);
        assert!(
            !a.merge(&ExpertHistogram::new(3, 4)),
            "shape mismatch rejected"
        );

        let noisy = a.with_noise(2.0, 7);
        assert_ne!(noisy, a);
        assert_eq!(noisy.ranked(0)[0], 2, "popular experts survive the noise");
        assert_eq!(a.with_noise(2.0, 7), noisy, "deterministic for a seed");
    }

    #[test]
    fn merge_requires_enough_reporters() {
        let mut parts = BTreeMap::new();
        for i in 0..3 {
            let mut h = ExpertHistogram::new(1, 3);
            h.record(0, i);
            parts.insert(format!("r{i}"), h);
        }
        assert!(merge_histograms(&parts, 4).is_none());
        assert_eq!(
            merge_histograms(&parts, 3).unwrap().layers[0],
            vec![1, 1, 1]
        );
    }
}
