//! Predicting experts from the *tokens* a draft model proposes.
//!
//! Token identity alone does not determine a route — the same token routes
//! differently in different contexts — but it shifts the odds a lot, and a
//! draft model hands us the next tokens several steps before the target
//! runs. This keeps, per layer, how often each expert fired for each token
//! id, and blends that with the layer's overall frequency (more weight on
//! the token statistics the more often the token has been seen). The blend
//! lets the prefetcher start loading experts for draft tokens before the
//! target verifies them.

use std::collections::HashMap;

pub struct TokenRoutes {
    experts: usize,
    /// (layer, token) → expert counts
    by_token: HashMap<(usize, u32), Vec<f32>>,
    /// layer → overall expert counts
    overall: Vec<Vec<f32>>,
    /// How many sightings of a token it takes for its own statistics to
    /// carry as much weight as the layer-wide prior.
    pub confidence_k: f32,
    max_tokens: usize,
}

impl TokenRoutes {
    pub fn new(layers: usize, experts: usize, max_tokens: usize) -> Self {
        TokenRoutes {
            experts,
            by_token: HashMap::new(),
            overall: vec![vec![0.0; experts]; layers],
            confidence_k: 4.0,
            max_tokens,
        }
    }

    pub fn observe(&mut self, layer: usize, token: u32, chosen: &[usize]) {
        let Some(o) = self.overall.get_mut(layer) else {
            return;
        };
        for e in chosen.iter().filter(|e| **e < self.experts) {
            o[*e] += 1.0;
        }
        if !self.by_token.contains_key(&(layer, token)) && self.by_token.len() >= self.max_tokens {
            return; // bounded memory: keep the tokens we already know
        }
        let row = self
            .by_token
            .entry((layer, token))
            .or_insert_with(|| vec![0.0; self.experts]);
        for e in chosen.iter().filter(|e| **e < self.experts) {
            row[*e] += 1.0;
        }
    }

    /// Probability distribution over experts for `token` at `layer`.
    pub fn probs(&self, layer: usize, token: u32) -> Vec<f64> {
        let uniform = 1.0 / self.experts as f64;
        let prior: Vec<f64> = match self.overall.get(layer) {
            Some(o) if o.iter().sum::<f32>() > 0.0 => {
                let t: f32 = o.iter().sum();
                o.iter().map(|c| (*c / t) as f64).collect()
            }
            _ => return vec![uniform; self.experts],
        };
        match self.by_token.get(&(layer, token)) {
            Some(row) => {
                let n: f32 = row.iter().sum();
                if n == 0.0 {
                    return prior;
                }
                let w = (n / (n + self.confidence_k)) as f64;
                row.iter()
                    .zip(&prior)
                    .map(|(c, p)| w * (*c / n) as f64 + (1.0 - w) * p)
                    .collect()
            }
            None => prior,
        }
    }

    /// Experts to prefetch for a set of draft tokens at one layer: the union
    /// of each token's top `per_token`, ranked by summed probability.
    pub fn prefetch_set(
        &self,
        layer: usize,
        draft_tokens: &[u32],
        per_token: usize,
        limit: usize,
    ) -> Vec<usize> {
        let mut score = vec![0.0f64; self.experts];
        for t in draft_tokens {
            let p = self.probs(layer, *t);
            let mut idx: Vec<usize> = (0..self.experts).collect();
            idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]).then(a.cmp(b)));
            for e in idx.into_iter().take(per_token) {
                score[e] += p[e];
            }
        }
        let mut idx: Vec<usize> = (0..self.experts).filter(|e| score[*e] > 0.0).collect();
        idx.sort_by(|a, b| score[*b].total_cmp(&score[*a]).then(a.cmp(b)));
        idx.truncate(limit);
        idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Routing that depends on the token 70% of the time and is random otherwise.
    fn route(layer: usize, token: u32, noise: &mut u64, experts: usize) -> usize {
        *noise = noise
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (*noise >> 33) as usize;
        if r % 10 < 7 {
            (token as usize * 7 + layer * 3) % experts
        } else {
            r / 10 % experts
        }
    }

    #[test]
    fn token_statistics_beat_the_layer_wide_prior() {
        let (layers, experts) = (4, 32);
        let mut m = TokenRoutes::new(layers, experts, 100_000);
        let mut noise = 1u64;
        // layers and tokens vary independently (a lockstep pairing would leave most (layer, token) pairs unseen)
        let mut pick = 99u64;
        let mut next = |bound: u64| {
            pick = pick
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (pick >> 33) % bound
        };
        for _ in 0..60_000 {
            let (layer, token) = (next(layers as u64) as usize, next(500) as u32);
            m.observe(layer, token, &[route(layer, token, &mut noise, experts)]);
        }
        let (mut hit_token, mut hit_prior, n) = (0, 0, 2000);
        for _ in 0..n {
            let (layer, token) = (next(layers as u64) as usize, next(500) as u32);
            let actual = route(layer, token, &mut noise, experts);
            let top = |p: Vec<f64>| (0..experts).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap();
            hit_token += (top(m.probs(layer, token)) == actual) as usize;
            hit_prior += (top(m.probs(layer, 9_999_999)) == actual) as usize; // an unseen token falls back to the prior
        }
        assert!(
            hit_token as f64 > n as f64 * 0.55,
            "token-aware top-1 accuracy {}",
            hit_token as f64 / n as f64
        );
        assert!(hit_token > hit_prior * 3, "{hit_token} vs {hit_prior}");
    }

    #[test]
    fn prefetch_sets_cover_the_experts_draft_tokens_will_use() {
        let (layers, experts) = (2, 16);
        let mut m = TokenRoutes::new(layers, experts, 1000);
        for _ in 0..50 {
            m.observe(0, 10, &[3]);
            m.observe(0, 11, &[9]);
            m.observe(0, 12, &[14]);
        }
        let set = m.prefetch_set(0, &[10, 11, 12], 1, 3);
        assert_eq!(set.len(), 3);
        for e in [3, 9, 14] {
            assert!(set.contains(&e), "{set:?}");
        }
        assert_eq!(
            m.prefetch_set(0, &[10, 11, 12], 1, 2).len(),
            2,
            "the limit applies"
        );
        assert!(m.prefetch_set(0, &[], 1, 5).is_empty());
    }

    #[test]
    fn it_is_safe_with_no_data_and_with_bounded_memory() {
        let mut m = TokenRoutes::new(1, 8, 3);
        let p = m.probs(0, 1);
        assert!(
            p.iter().all(|x| (*x - 0.125).abs() < 1e-12),
            "no data → uniform"
        );
        for t in 0..10 {
            m.observe(0, t, &[1, 99]); // 99 is out of range and ignored
        }
        assert!(m.by_token.len() <= 3);
        assert!((m.probs(0, 100).iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(
            m.probs(5, 0).len(),
            8,
            "unknown layer is uniform, not a panic"
        );
        m.observe(5, 0, &[1]); // ignored
    }
}
