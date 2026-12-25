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
        let idx = likeliest(&p, c.top_k, c.top_p);
        if idx.len() == p.len() {
            return p;
        }
        let mut out = vec![0.0; p.len()];
        let mass: f32 = idx.iter().map(|t| p[*t]).sum();
        for t in &idx {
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

/// The tokens that `top_k` and `top_p` leave, most likely first; all of them, in any order, when neither cuts. Only as much of the
/// vocabulary is put in order as is needed to know where the cut falls: with 150 000 tokens, ordering them all takes longer than a
/// small model takes for the whole pass.
fn likeliest(p: &[f32], top_k: usize, top_p: f32) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    let most = if top_k > 0 {
        top_k.min(p.len())
    } else {
        p.len()
    };
    if most == p.len() && top_p >= 1.0 {
        return idx;
    }
    let order = |a: &usize, b: &usize| p[*b].total_cmp(&p[*a]).then(a.cmp(b));
    let mut sorted = 0;
    let mut mass = 0.0;
    let mut step = if top_p < 1.0 { 256 } else { most };
    while sorted < most {
        let n = step.min(most - sorted);
        let rest = &mut idx[sorted..];
        if n < rest.len() {
            rest.select_nth_unstable_by(n - 1, order);
        }
        rest[..n].sort_unstable_by(order);
        if top_p < 1.0 {
            for (i, t) in rest[..n].iter().enumerate() {
                mass += p[*t];
                if mass >= top_p {
                    idx.truncate(sorted + i + 1);
                    return idx;
                }
            }
        }
        sorted += n;
        step *= 8;
    }
    idx.truncate(most);
    idx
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
    fn ordering_only_what_is_needed_changes_nothing() {
        let mut rng = Rng::new(3);
        for n in [1usize, 7, 300, 5000] {
            // many equal values, so that ties matter
            let mut p: Vec<f32> = (0..n)
                .map(|_| (rng.unit() * 50.0).floor() as f32 / 10.0)
                .collect();
            crate::ops::softmax(&mut p);
            let mut all: Vec<usize> = (0..n).collect();
            all.sort_by(|a, b| p[*b].total_cmp(&p[*a]).then(a.cmp(b)));
            for (k, top) in [
                (0, 0.9),
                (0, 0.999),
                (40, 1.0),
                (40, 0.5),
                (4000, 0.95),
                (n, 0.3),
                (0, 0.0),
            ] {
                let mut keep = if k > 0 { k.min(n) } else { n };
                let mut mass = 0.0;
                if top < 1.0 {
                    for (i, t) in all.iter().enumerate() {
                        mass += p[*t];
                        if mass >= top {
                            keep = keep.min(i + 1);
                            break;
                        }
                    }
                }
                let got = likeliest(&p, k, top);
                if keep == n {
                    assert_eq!(got.len(), n); // nothing is cut, so nothing needs an order
                } else {
                    assert_eq!(got, all[..keep], "{n} {k} {top}");
                }
            }
        }
    }

    #[test]
    #[ignore = "prints timings; run with --release --ignored --nocapture"]
    fn time_of_one_choice() {
        let mut rng = Rng::new(3);
        let logits: Vec<f32> = (0..151_936).map(|_| (rng.unit() * 20.0) as f32).collect();
        for (top_k, top_p) in [(0, 0.95), (40, 0.95), (40, 1.0), (0, 1.0)] {
            let mut s = Sampler::new(SamplerConfig {
                temperature: 0.8,
                top_k,
                top_p,
                repetition_penalty: 1.0,
                seed: 1,
            });
            let t = std::time::Instant::now();
            for _ in 0..50 {
                std::hint::black_box(s.sample(&logits, &[]));
            }
            println!(
                "top-k {top_k}, top-p {top_p}: {:.2} ms",
                t.elapsed().as_secs_f64() * 20.0
            );
        }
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
