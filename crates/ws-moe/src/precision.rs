//! Nested precision: an expert is stored as a small always-executable
//! *base* plus an optional *refinement* holding the residual. The base runs
//! on its own; fetching the refinement lifts the expert to near-higher
//! precision without re-downloading a full second copy. Refinement is a
//! labelled approximation mode: which experts get it is a policy decision.

use ws_quant::formats::{Format, QuantMatrix};

use crate::ExpertKey;

#[derive(Clone, Debug)]
pub struct NestedExpert {
    pub base: QuantMatrix,
    pub refinement: QuantMatrix,
}

impl NestedExpert {
    /// Quantizes `weights` to `base_fmt`, then quantizes the leftover error
    /// to `refine_fmt`.
    pub fn build(
        weights: &[f32],
        cols: usize,
        base_fmt: Format,
        refine_fmt: Format,
    ) -> NestedExpert {
        let base = QuantMatrix::quantize(base_fmt, weights, cols, None);
        let deq = base.dequantize();
        let residual: Vec<f32> = weights.iter().zip(&deq).map(|(w, d)| w - d).collect();
        let refinement = QuantMatrix::quantize(refine_fmt, &residual, cols, None);
        NestedExpert { base, refinement }
    }

    /// Base only: usable immediately.
    pub fn base_weights(&self) -> Vec<f32> {
        self.base.dequantize()
    }

    /// Base plus refinement.
    pub fn refined_weights(&self) -> Vec<f32> {
        let mut w = self.base.dequantize();
        for (x, r) in w.iter_mut().zip(self.refinement.dequantize()) {
            *x += r;
        }
        w
    }

    pub fn base_bytes(&self) -> u64 {
        self.base.data.len() as u64
    }
    pub fn refinement_bytes(&self) -> u64 {
        self.refinement.data.len() as u64
    }
}

/// What the runtime has observed about one expert.
#[derive(Clone, Copy, Debug)]
pub struct ExpertStats {
    pub key: ExpertKey,
    /// Accumulated gate weight of tokens routed here (how much the output
    /// leans on it).
    pub gate_mass: f64,
    /// Relative size of the quantization error of the base (‖residual‖/‖w‖).
    pub residual_rel: f64,
    pub refinement_bytes: u64,
}

/// Picks which experts to refine: highest `gate_mass × residual_rel` per
/// byte first, within `budget_bytes`, ignoring experts whose influence is
/// below `min_mass`.
pub fn choose_refinements(
    stats: &[ExpertStats],
    budget_bytes: u64,
    min_mass: f64,
) -> Vec<ExpertKey> {
    let mut v: Vec<&ExpertStats> = stats
        .iter()
        .filter(|s| s.gate_mass >= min_mass && s.refinement_bytes > 0)
        .collect();
    v.sort_by(|a, b| {
        let da = a.gate_mass * a.residual_rel / a.refinement_bytes as f64;
        let db = b.gate_mass * b.residual_rel / b.refinement_bytes as f64;
        db.total_cmp(&da).then(a.key.cmp(&b.key))
    });
    let mut left = budget_bytes;
    let mut out = Vec::new();
    for s in v {
        if s.refinement_bytes <= left {
            left -= s.refinement_bytes;
            out.push(s.key);
        }
    }
    out
}

/// Admission control for refinement payloads held in a fast tier. Each
/// refinement's value is how much it improves outputs (`gate mass × relative
/// residual`, as in [`choose_refinements`]) per byte it occupies; the cache
/// keeps the best-value-per-byte set and refuses refinements that would only
/// displace better ones.
pub struct RefinementCache {
    inner: crate::cache::ExpertCache<()>,
}

impl RefinementCache {
    pub fn new(budget_bytes: u64) -> Self {
        RefinementCache {
            inner: crate::cache::ExpertCache::new(budget_bytes),
        }
    }

    /// Offers a refinement; returns whether it is now resident.
    pub fn offer(&mut self, s: &ExpertStats) -> bool {
        if self.inner.contains(&s.key) {
            return true;
        }
        let value = s.gate_mass * s.residual_rel;
        matches!(
            self.inner
                .insert(s.key, (), s.refinement_bytes.max(1), value, 1.0),
            crate::cache::Insert::Admitted(_)
        )
    }

    /// Records that a resident refinement was used (raises its priority).
    pub fn touch(&mut self, key: &ExpertKey) -> bool {
        self.inner.get(key).is_some()
    }

    pub fn contains(&self, key: &ExpertKey) -> bool {
        self.inner.contains(key)
    }

    pub fn used_bytes(&self) -> u64 {
        self.inner.used_bytes()
    }
}

/// ‖residual‖/‖weights‖ for a nested expert.
pub fn residual_rel(weights: &[f32], e: &NestedExpert) -> f64 {
    let base = e.base_weights();
    let num: f64 = weights
        .iter()
        .zip(&base)
        .map(|(w, b)| ((w - b) as f64).powi(2))
        .sum();
    let den: f64 = weights.iter().map(|w| (*w as f64).powi(2)).sum();
    if den == 0.0 { 0.0 } else { (num / den).sqrt() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_quant::metrics::tensor_error;
    use ws_telemetry::stats::Rng;

    fn weights(n: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng::new(seed);
        (0..n).map(|_| (r.unit() as f32 - 0.5) * 0.2).collect()
    }

    #[test]
    fn refinement_adds_precision_at_a_fraction_of_a_second_copy() {
        let w = weights(64 * 128, 1);
        let n = NestedExpert::build(&w, 128, Format::Q4_0, Format::Q4_0);
        let base_err = tensor_error(&w, &n.base_weights());
        let refined_err = tensor_error(&w, &n.refined_weights());
        assert!(
            refined_err.mse < base_err.mse / 50.0,
            "base {} → refined {}",
            base_err.mse,
            refined_err.mse
        );
        assert!(refined_err.snr_db > base_err.snr_db + 15.0);
        // the refinement is the same size as the base, i.e. 8.0 effective bits
        // in total versus 16 for a full-precision second copy
        assert_eq!(n.refinement_bytes(), n.base_bytes());
        let q8 = QuantMatrix::quantize(Format::Q8_0, &w, 128, None);
        assert!(
            refined_err.mse < tensor_error(&w, &q8.dequantize()).mse * 2.0,
            "nested Q4+Q4 should be in Q8 territory"
        );
    }

    #[test]
    fn the_base_alone_is_a_complete_usable_expert() {
        let w = weights(32 * 64, 2);
        let n = NestedExpert::build(&w, 64, Format::Q4_0, Format::Q4_0);
        let direct = QuantMatrix::quantize(Format::Q4_0, &w, 64, None).dequantize();
        assert_eq!(
            n.base_weights(),
            direct,
            "the base is exactly an ordinary Q4_0 tensor"
        );
    }

    #[test]
    fn refinement_budget_goes_to_influential_experts() {
        let mk = |e, mass, rel, bytes| ExpertStats {
            key: ExpertKey::new(0, e),
            gate_mass: mass,
            residual_rel: rel,
            refinement_bytes: bytes,
        };
        let stats = [
            mk(0, 100.0, 0.1, 1000),
            mk(1, 5.0, 0.1, 1000),
            mk(2, 90.0, 0.12, 1000),
            mk(3, 0.001, 0.1, 1000),
            mk(4, 50.0, 0.1, 0),
        ];
        let picks = choose_refinements(&stats, 2000, 0.01);
        assert_eq!(
            picks,
            vec![ExpertKey::new(0, 2), ExpertKey::new(0, 0)],
            "{picks:?}"
        );
        assert!(choose_refinements(&stats, 0, 0.0).is_empty());
        assert_eq!(
            choose_refinements(&stats, 1 << 30, 0.01).len(),
            3,
            "zero-byte and negligible experts are skipped"
        );
    }

    #[test]
    fn the_refinement_cache_keeps_the_best_value_per_byte() {
        let mk = |e, mass, rel, bytes| ExpertStats {
            key: ExpertKey::new(0, e),
            gate_mass: mass,
            residual_rel: rel,
            refinement_bytes: bytes,
        };
        let mut c = RefinementCache::new(3000);
        assert!(c.offer(&mk(0, 10.0, 0.1, 1000))); // low value
        assert!(c.offer(&mk(1, 90.0, 0.1, 1000))); // high value
        assert!(c.offer(&mk(2, 50.0, 0.1, 1000)));
        assert_eq!(c.used_bytes(), 3000);
        // a worthless newcomer cannot displace anything
        assert!(!c.offer(&mk(3, 0.5, 0.1, 1000)));
        assert!(c.contains(&ExpertKey::new(0, 0)) && c.contains(&ExpertKey::new(0, 1)));
        // a valuable one evicts the weakest resident, not a strong one
        assert!(c.offer(&mk(4, 200.0, 0.1, 1000)));
        assert!(
            !c.contains(&ExpertKey::new(0, 0))
                && c.contains(&ExpertKey::new(0, 1))
                && c.contains(&ExpertKey::new(0, 4))
        );
        assert!(c.touch(&ExpertKey::new(0, 1)) && !c.touch(&ExpertKey::new(0, 9)));
        assert!(c.used_bytes() <= 3000);
    }

    #[test]
    fn residual_rel_matches_the_base_error() {
        let w = weights(32 * 64, 3);
        let n = NestedExpert::build(&w, 64, Format::Q4_0, Format::Q8_0);
        let r = residual_rel(&w, &n);
        assert!(r > 0.0 && r < 0.2, "{r}");
        assert!(
            residual_rel(
                &[0.0; 64],
                &NestedExpert::build(&[0.0; 64], 64, Format::Q4_0, Format::Q4_0)
            ) == 0.0
        );
    }
}
