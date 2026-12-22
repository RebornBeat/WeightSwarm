//! Online predictors of which experts a layer will route to.
//!
//! Three signals, each honest about its limits:
//! * **frequency** — what this workload tends to use (decayed, so it follows
//!   a topic change), optionally seeded by a population prior;
//! * **transition** — what layer `l+1` tends to pick *given* what layer `l`
//!   just picked, learned online (a first-order cross-layer model);
//! * an **ensemble** that re-weights the two by how well each has been
//!   predicting recently, plus a **calibrator** that turns raw scores into
//!   probabilities the prefetch controller can price.
//!
//! Predictions are only ever a hint for staging weights; the router's real
//! decision is authoritative and a wrong guess costs bandwidth, never
//! correctness.

use serde::Serialize;

#[derive(Clone, Debug)]
pub struct FrequencyModel {
    counts: Vec<Vec<f64>>,
    decay: f64,
}

impl FrequencyModel {
    pub fn new(layers: usize, experts: usize, decay: f64) -> Self {
        FrequencyModel {
            counts: vec![vec![0.0; experts]; layers],
            decay: decay.clamp(0.0, 1.0),
        }
    }

    /// Seeds a layer from a population prior worth `strength` observations.
    pub fn set_prior(&mut self, layer: usize, probs: &[f64], strength: f64) {
        if let Some(c) = self.counts.get_mut(layer) {
            for (x, p) in c.iter_mut().zip(probs) {
                *x = p * strength;
            }
        }
    }

    pub fn observe(&mut self, layer: usize, experts: &[usize]) {
        let Some(c) = self.counts.get_mut(layer) else {
            return;
        };
        for x in c.iter_mut() {
            *x *= self.decay;
        }
        for e in experts {
            if let Some(x) = c.get_mut(*e) {
                *x += 1.0;
            }
        }
    }

    pub fn probs(&self, layer: usize) -> Vec<f64> {
        let c = &self.counts[layer];
        let total: f64 = c.iter().sum::<f64>() + 1e-3 * c.len() as f64;
        c.iter().map(|x| (x + 1e-3) / total).collect()
    }
}

/// `P(expert at layer l+1 | expert at layer l)`, learned online.
#[derive(Clone, Debug)]
pub struct TransitionModel {
    experts: usize,
    /// rows[layer][from * experts + to]
    rows: Vec<Vec<f32>>,
    decay: f32,
}

impl TransitionModel {
    pub fn new(layers: usize, experts: usize, decay: f32) -> Self {
        TransitionModel {
            experts,
            rows: vec![Vec::new(); layers.saturating_sub(1)],
            decay,
        }
    }

    pub fn observe(&mut self, layer: usize, from: &[usize], to: &[usize]) {
        let Some(rows) = self.rows.get_mut(layer) else {
            return;
        };
        if rows.is_empty() {
            *rows = vec![0.0; self.experts * self.experts];
        }
        for f in from {
            if *f >= self.experts {
                continue;
            }
            let row = &mut rows[f * self.experts..(f + 1) * self.experts];
            for x in row.iter_mut() {
                *x *= self.decay;
            }
            for t in to {
                if *t < self.experts {
                    row[*t] += 1.0;
                }
            }
        }
    }

    /// Distribution over layer `layer+1` experts given the weighted experts
    /// chosen at `layer`. `None` before anything was learned.
    pub fn predict(&self, layer: usize, from: &[(usize, f32)]) -> Option<Vec<f64>> {
        let rows = self.rows.get(layer)?;
        if rows.is_empty() {
            return None;
        }
        let mut out = vec![0f64; self.experts];
        let mut mass = 0f64;
        for (f, w) in from {
            if *f >= self.experts {
                continue;
            }
            let row = &rows[f * self.experts..(f + 1) * self.experts];
            let total: f32 = row.iter().sum();
            if total <= 0.0 {
                continue;
            }
            for (o, x) in out.iter_mut().zip(row) {
                *o += (*w * x / total) as f64;
            }
            mass += *w as f64;
        }
        if mass <= 0.0 {
            return None;
        }
        let s: f64 = out.iter().sum::<f64>() + 1e-3 * self.experts as f64;
        Some(out.iter().map(|x| (x + 1e-3) / s).collect())
    }
}

/// Maps a predictor's raw probability to the frequency it actually achieves.
#[derive(Clone, Debug)]
pub struct Calibrator {
    /// (predicted-and-selected, predicted) per bucket.
    buckets: [(f64, f64); 10],
}

impl Default for Calibrator {
    fn default() -> Self {
        Calibrator {
            buckets: [(0.0, 0.0); 10],
        }
    }
}

impl Calibrator {
    fn bucket(p: f64) -> usize {
        ((p.clamp(0.0, 0.999_999)) * 10.0) as usize
    }

    pub fn record(&mut self, predicted: f64, happened: bool) {
        let b = &mut self.buckets[Self::bucket(predicted)];
        b.1 += 1.0;
        if happened {
            b.0 += 1.0;
        }
    }

    /// Calibrated probability. Each bucket's observed hit rate is shrunk
    /// towards its centre by a pseudo-count prior, then made monotone in `p`
    /// by isotonic regression (pool adjacent violators, weighted by sample
    /// count) so a well-sampled bucket outvotes a barely-sampled neighbour.
    pub fn calibrate(&self, p: f64) -> f64 {
        const PRIOR: f64 = 10.0;
        // (value, weight, bucket range covered)
        let mut blocks: Vec<(f64, f64, usize, usize)> = (0..10)
            .map(|i| {
                let centre = (i as f64 + 0.5) / 10.0;
                let (hit, n) = self.buckets[i];
                ((hit + centre * PRIOR) / (n + PRIOR), n + PRIOR, i, i)
            })
            .collect();
        let mut i = 0;
        while i + 1 < blocks.len() {
            if blocks[i].0 > blocks[i + 1].0 {
                let (a, b) = (blocks[i], blocks[i + 1]);
                let w = a.1 + b.1;
                blocks[i] = ((a.0 * a.1 + b.0 * b.1) / w, w, a.2, b.3);
                blocks.remove(i + 1);
                i = i.saturating_sub(1);
            } else {
                i += 1;
            }
        }
        let bucket = Self::bucket(p);
        blocks
            .iter()
            .find(|b| b.2 <= bucket && bucket <= b.3)
            .map_or(p, |b| b.0)
            .clamp(0.0, 1.0)
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Prediction {
    pub expert: usize,
    pub prob: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PredictorScore {
    pub recall_at_k: f64,
    pub precision_at_k: f64,
    pub samples: u64,
}

/// Blends the frequency and transition models per layer, shifting weight to
/// whichever has been predicting better (multiplicative-weights update on
/// the probability mass each assigned to what was actually selected).
pub struct Ensemble {
    pub freq: FrequencyModel,
    pub trans: TransitionModel,
    /// weight on the transition model per layer (rest goes to frequency)
    w_trans: Vec<f64>,
    eta: f64,
    pub calibrator: Calibrator,
    experts: usize,
}

impl Ensemble {
    pub fn new(layers: usize, experts: usize) -> Self {
        Ensemble {
            freq: FrequencyModel::new(layers, experts, 0.999),
            trans: TransitionModel::new(layers, experts, 0.9995),
            w_trans: vec![0.5; layers],
            eta: 2.0,
            calibrator: Calibrator::default(),
            experts,
        }
    }

    /// Scores for layer `layer`, using what layer `layer-1` selected (if known).
    pub fn scores(&self, layer: usize, previous: Option<&[(usize, f32)]>) -> Vec<f64> {
        let f = self.freq.probs(layer);
        let t = previous.and_then(|p| self.trans.predict(layer.checked_sub(1)?, p));
        match t {
            Some(t) => {
                let w = self.w_trans[layer];
                f.iter()
                    .zip(&t)
                    .map(|(a, b)| (1.0 - w) * a + w * b)
                    .collect()
            }
            None => f,
        }
    }

    pub fn top_k(
        &self,
        layer: usize,
        previous: Option<&[(usize, f32)]>,
        k: usize,
    ) -> Vec<Prediction> {
        let s = self.scores(layer, previous);
        let mut idx: Vec<usize> = (0..self.experts).collect();
        idx.sort_by(|a, b| s[*b].total_cmp(&s[*a]).then(a.cmp(b)));
        idx.into_iter()
            .take(k)
            .map(|e| Prediction {
                expert: e,
                prob: self.calibrator.calibrate(s[e]),
            })
            .collect()
    }

    /// Learns from the router's actual choice at `layer`.
    pub fn observe(&mut self, layer: usize, selected: &[usize], previous: Option<&[(usize, f32)]>) {
        if let Some(prev) = previous
            && layer > 0
        {
            let f = self.freq.probs(layer);
            let t = self.trans.predict(layer - 1, prev);
            if let Some(t) = t {
                let mass = |p: &[f64]| {
                    selected
                        .iter()
                        .filter_map(|e| p.get(*e))
                        .sum::<f64>()
                        .max(1e-9)
                };
                let (lf, lt) = (mass(&f).ln(), mass(&t).ln());
                // multiplicative weights on log-score advantage
                let w = self.w_trans[layer];
                let adv = (lt - lf).clamp(-3.0, 3.0);
                let num = w * (self.eta * adv).exp();
                self.w_trans[layer] = (num / (num + (1.0 - w))).clamp(0.02, 0.98);
            }
            let from: Vec<usize> = prev.iter().map(|p| p.0).collect();
            self.trans.observe(layer - 1, &from, selected);
        }
        // calibrate what we predicted for this layer against what happened
        let s = self.scores(layer, previous);
        for (e, p) in s.iter().enumerate() {
            self.calibrator.record(*p, selected.contains(&e));
        }
        self.freq.observe(layer, selected);
    }

    pub fn weight_on_transition(&self, layer: usize) -> f64 {
        self.w_trans[layer]
    }
}

/// Recall/precision of a top-`k` prediction against the true selection.
pub fn score_topk(pred: &[Prediction], truth: &[usize]) -> (f64, f64) {
    if pred.is_empty() || truth.is_empty() {
        return (0.0, 0.0);
    }
    let hit = pred.iter().filter(|p| truth.contains(&p.expert)).count() as f64;
    (hit / truth.len() as f64, hit / pred.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_telemetry::stats::Rng;

    /// A router with strong layer-to-layer structure: layer l+1's experts are
    /// a fixed function of layer l's, with some noise.
    fn route(rng: &mut Rng, layers: usize, experts: usize, k: usize, corr: f64) -> Vec<Vec<usize>> {
        let mut out: Vec<Vec<usize>> = Vec::new();
        for l in 0..layers {
            let mut picks = Vec::new();
            while picks.len() < k {
                let e = if l > 0 && rng.unit() < corr {
                    let base = out[l - 1][picks.len() % out[l - 1].len()];
                    (base * 7 + 3 + l) % experts
                } else {
                    // skewed: low indices are popular
                    ((rng.unit().powi(3)) * experts as f64) as usize % experts
                };
                if !picks.contains(&e) {
                    picks.push(e);
                }
            }
            out.push(picks);
        }
        out
    }

    fn weighted(p: &[usize]) -> Vec<(usize, f32)> {
        p.iter().map(|e| (*e, 1.0 / p.len() as f32)).collect()
    }

    #[test]
    fn transition_model_beats_frequency_when_layers_are_correlated() {
        let (layers, experts, k) = (6, 32, 2);
        let mut rng = Rng::new(1);
        let mut ens = Ensemble::new(layers, experts);
        let (mut rec_f, mut rec_e, mut n) = (0.0, 0.0, 0.0);
        for t in 0..3000 {
            let r = route(&mut rng, layers, experts, k, 0.9);
            for l in 0..layers {
                let prev = (l > 0).then(|| weighted(&r[l - 1]));
                if t > 1500 && l > 0 {
                    let freq_only: Vec<Prediction> = {
                        let p = ens.freq.probs(l);
                        let mut idx: Vec<usize> = (0..experts).collect();
                        idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
                        idx.into_iter()
                            .take(4)
                            .map(|e| Prediction {
                                expert: e,
                                prob: p[e],
                            })
                            .collect()
                    };
                    rec_f += score_topk(&freq_only, &r[l]).0;
                    rec_e += score_topk(&ens.top_k(l, prev.as_deref(), 4), &r[l]).0;
                    n += 1.0;
                }
                ens.observe(l, &r[l], prev.as_deref());
            }
        }
        let (rf, re) = (rec_f / n, rec_e / n);
        assert!(
            re > rf + 0.15,
            "ensemble recall {re:.2} should clearly beat frequency-only {rf:.2}"
        );
        assert!(
            ens.weight_on_transition(3) > 0.6,
            "weights should shift to the informative model"
        );
    }

    #[test]
    fn without_structure_the_ensemble_stays_with_frequency() {
        let (layers, experts) = (4, 16);
        let mut rng = Rng::new(2);
        let mut ens = Ensemble::new(layers, experts);
        for _ in 0..3000 {
            let r = route(&mut rng, layers, experts, 2, 0.0);
            for l in 0..layers {
                let prev = (l > 0).then(|| weighted(&r[l - 1]));
                ens.observe(l, &r[l], prev.as_deref());
            }
        }
        assert!(
            ens.weight_on_transition(2) < 0.7,
            "no signal in transitions: {}",
            ens.weight_on_transition(2)
        );
    }

    #[test]
    fn prior_gives_a_useful_cold_start_and_decay_follows_topic_change() {
        let mut m = FrequencyModel::new(1, 8, 0.99);
        m.set_prior(0, &[0.7, 0.2, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0], 50.0);
        let p = m.probs(0);
        assert!(p[0] > 0.6 && p[7] < 0.01);
        for _ in 0..600 {
            m.observe(0, &[5]); // the workload shifts to expert 5
        }
        let p = m.probs(0);
        let top = (0..8).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap();
        assert_eq!(top, 5, "decay must let the model follow the new topic");
    }

    #[test]
    fn calibration_is_monotone_and_corrects_overconfidence() {
        let mut c = Calibrator::default();
        // the model claims 0.9 but is right only 30% of the time
        let mut rng = Rng::new(3);
        for _ in 0..2000 {
            c.record(0.9, rng.unit() < 0.3);
            c.record(0.1, rng.unit() < 0.1);
        }
        let hi = c.calibrate(0.9);
        assert!((hi - 0.3).abs() < 0.06, "{hi}");
        let probe: Vec<f64> = (0..=10).map(|i| c.calibrate(i as f64 / 10.0)).collect();
        assert!(probe.windows(2).all(|w| w[0] <= w[1] + 1e-12), "{probe:?}");
        // an untrained calibrator is roughly the identity
        let fresh = Calibrator::default();
        assert!((fresh.calibrate(0.55) - 0.55).abs() < 0.06);
    }

    #[test]
    fn transition_predict_handles_empty_and_unseen_inputs() {
        let mut t = TransitionModel::new(3, 8, 1.0);
        assert!(t.predict(0, &[(1, 1.0)]).is_none());
        t.observe(0, &[1], &[2]);
        let p = t.predict(0, &[(1, 1.0)]).unwrap();
        assert!(p[2] > 0.9);
        assert!(
            t.predict(0, &[(7, 1.0)]).is_none(),
            "never-seen source expert"
        );
        assert!(t.predict(9, &[(1, 1.0)]).is_none());
        t.observe(9, &[1], &[2]); // out-of-range layer ignored
        assert_eq!(score_topk(&[], &[1]), (0.0, 0.0));
    }
}
