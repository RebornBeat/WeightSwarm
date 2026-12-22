//! Predicting a layer's experts from a hidden-state vector.
//!
//! A router *is* (approximately) a linear map from the hidden state to
//! expert logits. This learns such a map online from observed
//! `(hidden state → chosen experts)` pairs with multi-label softmax
//! regression, so a runtime that can expose the previous layer's hidden
//! state gets a prediction of the next layer's routing before it computes.

#[derive(Clone, Debug)]
pub struct HiddenStatePredictor {
    dim: usize,
    experts: usize,
    /// Row-major `[experts, dim]`.
    w: Vec<f32>,
    b: Vec<f32>,
    lr: f32,
    l2: f32,
    pub updates: u64,
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f32> = logits.iter().map(|x| (x - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

impl HiddenStatePredictor {
    pub fn new(dim: usize, experts: usize, lr: f32) -> Self {
        HiddenStatePredictor {
            dim,
            experts,
            w: vec![0.0; dim * experts],
            b: vec![0.0; experts],
            lr,
            l2: 1e-5,
            updates: 0,
        }
    }

    fn logits(&self, h: &[f32]) -> Vec<f32> {
        (0..self.experts)
            .map(|e| {
                self.b[e]
                    + self.w[e * self.dim..(e + 1) * self.dim]
                        .iter()
                        .zip(h)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
            })
            .collect()
    }

    pub fn probs(&self, h: &[f32]) -> Vec<f32> {
        assert_eq!(h.len(), self.dim);
        softmax(&self.logits(h))
    }

    /// The `k` most likely experts, most likely first.
    pub fn top_k(&self, h: &[f32], k: usize) -> Vec<(usize, f32)> {
        let p = self.probs(h);
        let mut idx: Vec<usize> = (0..self.experts).collect();
        idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]).then(a.cmp(b)));
        idx.into_iter().take(k).map(|e| (e, p[e])).collect()
    }

    /// One SGD step towards the experts the real router chose.
    pub fn update(&mut self, h: &[f32], chosen: &[usize]) {
        assert_eq!(h.len(), self.dim);
        if chosen.is_empty() {
            return;
        }
        let p = self.probs(h);
        let target = 1.0 / chosen.len() as f32;
        for (e, pe) in p.iter().enumerate() {
            let t = if chosen.contains(&e) { target } else { 0.0 };
            let g = pe - t; // d(cross-entropy)/d(logit)
            let row = &mut self.w[e * self.dim..(e + 1) * self.dim];
            for (wi, hi) in row.iter_mut().zip(h) {
                *wi -= self.lr * (g * hi + self.l2 * *wi);
            }
            self.b[e] -= self.lr * g;
        }
        self.updates += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_telemetry::stats::Rng;

    fn gauss(r: &mut Rng) -> f32 {
        let (u1, u2) = (r.unit().max(1e-12), r.unit());
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }

    /// A ground-truth router: top-k of a fixed linear map.
    struct Truth {
        w: Vec<f32>,
        dim: usize,
        experts: usize,
    }
    impl Truth {
        fn new(dim: usize, experts: usize, seed: u64) -> Self {
            let mut r = Rng::new(seed);
            Truth {
                w: (0..dim * experts).map(|_| gauss(&mut r)).collect(),
                dim,
                experts,
            }
        }
        fn route(&self, h: &[f32], k: usize) -> Vec<usize> {
            let l: Vec<f32> = (0..self.experts)
                .map(|e| {
                    self.w[e * self.dim..(e + 1) * self.dim]
                        .iter()
                        .zip(h)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect();
            let mut idx: Vec<usize> = (0..self.experts).collect();
            idx.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
            idx.truncate(k);
            idx
        }
    }

    fn recall(
        p: &HiddenStatePredictor,
        t: &Truth,
        k: usize,
        predict: usize,
        n: usize,
        seed: u64,
    ) -> f64 {
        let mut r = Rng::new(seed);
        let mut hit = 0.0;
        for _ in 0..n {
            let h: Vec<f32> = (0..t.dim).map(|_| gauss(&mut r)).collect();
            let truth = t.route(&h, k);
            let pred: Vec<usize> = p.top_k(&h, predict).into_iter().map(|x| x.0).collect();
            hit += truth.iter().filter(|e| pred.contains(e)).count() as f64 / k as f64;
        }
        hit / n as f64
    }

    #[test]
    fn it_learns_the_routing_function_from_observations() {
        let (dim, experts, k) = (32, 16, 2);
        let truth = Truth::new(dim, experts, 1);
        let mut p = HiddenStatePredictor::new(dim, experts, 0.05);
        let before = recall(&p, &truth, k, 4, 500, 9);
        let mut r = Rng::new(2);
        for _ in 0..30_000 {
            let h: Vec<f32> = (0..dim).map(|_| gauss(&mut r)).collect();
            p.update(&h, &truth.route(&h, k));
        }
        let after = recall(&p, &truth, k, 4, 500, 9);
        assert!(
            before < 0.4,
            "an untrained predictor is near chance: {before:.2}"
        );
        assert!(
            after > 0.9,
            "recall@4 for top-2 routing should be high after training: {after:.2}"
        );
        assert_eq!(p.updates, 30_000);
    }

    #[test]
    fn probabilities_are_a_distribution_and_the_api_is_safe() {
        let p = HiddenStatePredictor::new(8, 5, 0.1);
        let pr = p.probs(&[0.3; 8]);
        assert!((pr.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert_eq!(p.top_k(&[0.0; 8], 3).len(), 3);
        let mut q = p.clone();
        q.update(&[1.0; 8], &[]); // nothing chosen: no-op
        assert_eq!(q.updates, 0);
    }

    #[test]
    fn it_tracks_a_router_that_changes() {
        let (dim, experts, k) = (16, 8, 1);
        let (t1, t2) = (Truth::new(dim, experts, 5), Truth::new(dim, experts, 6));
        let mut p = HiddenStatePredictor::new(dim, experts, 0.08);
        let mut r = Rng::new(3);
        for t in [&t1, &t2] {
            for _ in 0..20_000 {
                let h: Vec<f32> = (0..dim).map(|_| gauss(&mut r)).collect();
                p.update(&h, &t.route(&h, k));
            }
        }
        assert!(
            recall(&p, &t2, k, 2, 400, 4) > 0.85,
            "adapts to the new router"
        );
    }
}
