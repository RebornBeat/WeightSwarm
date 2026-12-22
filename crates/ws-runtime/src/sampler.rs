//! Turning logits into a token. The same filtered distribution is used for
//! sampling and for speculative verification, so a speculative run emits
//! exactly the tokens a plain run would (in distribution).

use ws_telemetry::stats::Rng;

#[derive(Clone, Debug, PartialEq)]
pub struct SamplerConfig {
    /// 0 means greedy.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens (0 disables).
    pub top_k: usize,
    /// Keep the smallest set whose probability reaches `top_p` (1.0 disables).
    pub top_p: f32,
    /// Divides the logit of every token already seen when positive, multiplies when negative (1.0 disables).
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        SamplerConfig {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }
}

impl SamplerConfig {
    pub fn greedy() -> Self {
        SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }
}

pub struct Sampler {
    pub cfg: SamplerConfig,
    pub rng: Rng,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Sampler {
        let rng = Rng::new(cfg.seed);
        Sampler { cfg, rng }
    }

    /// The probability distribution this sampler draws from.
    pub fn distribution(&self, logits: &[f32], history: &[u32]) -> Vec<f32> {
        let c = &self.cfg;
        let mut l = logits.to_vec();
        if c.repetition_penalty != 1.0 && c.repetition_penalty > 0.0 {
            let mut seen = vec![false; l.len()];
            for t in history {
                if let Some(s) = seen.get_mut(*t as usize) {
                    *s = true;
                }
            }
            for (x, s) in l.iter_mut().zip(&seen) {
                if *s {
                    *x = if *x > 0.0 {
                        *x / c.repetition_penalty
                    } else {
                        *x * c.repetition_penalty
                    };
                }
            }
        }
        if c.temperature <= 0.0 {
            let best = l
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                .map_or(0, |x| x.0);
            let mut p = vec![0.0; l.len()];
            p[best] = 1.0;
            return p;
        }
        l.iter_mut().for_each(|x| *x /= c.temperature);
        let mut p = l;
        crate::ops::softmax(&mut p);
        let mut idx: Vec<usize> = (0..p.len()).collect();
        idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]).then(a.cmp(b)));
        let mut keep = idx.len();
        if c.top_k > 0 {
            keep = keep.min(c.top_k);
        }
        if c.top_p < 1.0 {
            let mut cum = 0.0;
            for (i, t) in idx.iter().enumerate() {
                cum += p[*t];
                if cum >= c.top_p {
                    keep = keep.min(i + 1);
                    break;
                }
            }
        }
        let mut out = vec![0.0; p.len()];
        let mass: f32 = idx[..keep].iter().map(|t| p[*t]).sum();
        for t in &idx[..keep] {
            out[*t] = p[*t] / mass;
        }
        out
    }

    /// Samples among the tokens `allow` accepts, in proportion to their
    /// probabilities (at most the 64 most likely allowed tokens are
    /// considered). If none of the sampler's candidates is allowed, the most
    /// likely allowed token overall is taken; `None` if nothing at all is.
    pub fn sample_filtered(
        &mut self,
        logits: &[f32],
        history: &[u32],
        allow: &dyn Fn(u32) -> bool,
    ) -> Option<u32> {
        const KEEP: usize = 64;
        let d = self.distribution(logits, history);
        let mut cand: Vec<usize> = (0..d.len()).filter(|i| d[*i] > 0.0).collect();
        if cand.len() > 4096 {
            cand.select_nth_unstable_by(4095, |a, b| d[*b].total_cmp(&d[*a]));
            cand.truncate(4096);
        }
        cand.sort_by(|a, b| d[*b].total_cmp(&d[*a]).then(a.cmp(b)));
        let allowed: Vec<usize> = cand
            .into_iter()
            .filter(|t| allow(*t as u32))
            .take(KEEP)
            .collect();
        if allowed.is_empty() {
            // nothing the sampler liked is permitted: take the best permitted token by raw logit
            let mut all: Vec<usize> = (0..logits.len()).collect();
            all.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
            return all.into_iter().find(|t| allow(*t as u32)).map(|t| t as u32);
        }
        let mut masked = vec![0.0f32; d.len()];
        for t in &allowed {
            masked[*t] = d[*t];
        }
        Some(ws_spec::verify::sample(&masked, &mut self.rng))
    }

    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let d = self.distribution(logits, history);
        ws_spec::verify::sample(&d, &mut self.rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_the_argmax_and_ties_go_to_the_lowest_id() {
        let mut s = Sampler::new(SamplerConfig::greedy());
        assert_eq!(s.sample(&[0.1, 3.0, 2.0], &[]), 1);
        assert_eq!(s.sample(&[2.0, 2.0, 1.0], &[]), 0);
    }

    #[test]
    fn top_k_and_top_p_cut_the_tail_and_renormalise() {
        let logits = [5.0, 4.0, 3.0, 0.0, -2.0];
        let k2 = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 1,
        })
        .distribution(&logits, &[]);
        assert_eq!(k2.iter().filter(|p| **p > 0.0).count(), 2);
        assert!((k2.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let p = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.5,
            repetition_penalty: 1.0,
            seed: 1,
        })
        .distribution(&logits, &[]);
        assert_eq!(
            p.iter().filter(|x| **x > 0.0).count(),
            1,
            "the top token alone carries more than 50%"
        );
    }

    #[test]
    fn temperature_sharpens_and_flattens() {
        let logits = [2.0, 1.0, 0.0];
        let at = |t| {
            Sampler::new(SamplerConfig {
                temperature: t,
                top_k: 0,
                top_p: 1.0,
                repetition_penalty: 1.0,
                seed: 1,
            })
            .distribution(&logits, &[])
        };
        assert!(at(0.3)[0] > at(1.0)[0] && at(1.0)[0] > at(3.0)[0]);
    }

    #[test]
    fn repetition_penalty_discourages_seen_tokens_and_sampling_follows_the_distribution() {
        let s = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 2.0,
            seed: 1,
        });
        let plain = Sampler::new(SamplerConfig {
            repetition_penalty: 1.0,
            ..s.cfg.clone()
        });
        let logits = [2.0, 2.0, -1.0];
        assert!(s.distribution(&logits, &[0])[0] < plain.distribution(&logits, &[0])[0]);
        assert!(
            s.distribution(&logits, &[2])[2] < plain.distribution(&logits, &[2])[2],
            "negative logits are pushed further down"
        );
        let mut sm = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 7,
        });
        let mut counts = [0usize; 3];
        for _ in 0..20_000 {
            counts[sm.sample(&[1.0, 0.0, -1.0], &[]) as usize] += 1;
        }
        let want = [0.665, 0.245, 0.090];
        for (c, w) in counts.iter().zip(want) {
            assert!((*c as f64 / 20_000.0 - w).abs() < 0.015, "{counts:?}");
        }
    }
}
