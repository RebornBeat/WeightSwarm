//! Exact speculative-sampling verification (Leviathan et al. 2023; Chen et
//! al. 2023). For any draft distributions the emitted tokens are distributed
//! exactly as if sampled one at a time from the target model.
//!
//! For a draft token `x` proposed from `q` where the target says `p`:
//! accept with probability `min(1, p(x)/q(x))`; on rejection resample from
//! the residual `norm(max(0, p − q))` and stop. If every draft token is
//! accepted, one bonus token is sampled from the target's next-position
//! distribution for free.

use ws_telemetry::stats::Rng;

use crate::Dist;

/// One drafted token with the distribution it was sampled from. A
/// deterministic drafter (e.g. n-gram lookup) uses a one-hot `q`.
#[derive(Clone, Debug)]
pub struct Proposal {
    pub token: u32,
    pub q: Dist,
}

impl Proposal {
    pub fn deterministic(token: u32, vocab: usize) -> Proposal {
        let mut q = vec![0.0; vocab];
        q[token as usize] = 1.0;
        Proposal { token, q }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    /// Tokens to emit: the accepted drafts, then one corrected or bonus token.
    pub tokens: Vec<u32>,
    /// How many of the proposals were accepted.
    pub accepted: usize,
}

pub fn sample(dist: &[f32], rng: &mut Rng) -> u32 {
    let mut u = rng.unit() as f32 * dist.iter().sum::<f32>();
    for (i, p) in dist.iter().enumerate() {
        u -= p;
        if u <= 0.0 {
            return i as u32;
        }
    }
    dist.len().saturating_sub(1) as u32
}

fn residual(p: &[f32], q: &[f32]) -> Dist {
    let mut r: Dist = p.iter().zip(q).map(|(a, b)| (a - b).max(0.0)).collect();
    let s: f32 = r.iter().sum();
    if s <= 1e-12 {
        // p == q everywhere: any draw from p is already correct
        return p.to_vec();
    }
    r.iter_mut().for_each(|x| *x /= s);
    r
}

/// `target[i]` is the target's distribution at the position of `proposals[i]`;
/// `target[proposals.len()]` is the distribution after the last proposal.
pub fn verify_sampling(proposals: &[Proposal], target: &[Dist], rng: &mut Rng) -> Outcome {
    assert_eq!(
        target.len(),
        proposals.len() + 1,
        "need one target distribution per position plus the bonus position"
    );
    let mut out = Vec::with_capacity(proposals.len() + 1);
    for (i, prop) in proposals.iter().enumerate() {
        let (p, q) = (&target[i], &prop.q);
        let (px, qx) = (p[prop.token as usize], q[prop.token as usize]);
        let accept = if qx <= 0.0 {
            false
        } else {
            rng.unit() < (px / qx).min(1.0) as f64
        };
        if accept {
            out.push(prop.token);
        } else {
            out.push(sample(&residual(p, q), rng));
            return Outcome {
                accepted: i,
                tokens: out,
            };
        }
    }
    out.push(sample(&target[proposals.len()], rng));
    Outcome {
        accepted: proposals.len(),
        tokens: out,
    }
}

/// Greedy (temperature 0) verification: a draft token is accepted iff it is
/// the target's argmax; the first disagreement emits the target's argmax.
pub fn verify_greedy(proposals: &[Proposal], target: &[Dist]) -> Outcome {
    assert_eq!(target.len(), proposals.len() + 1);
    let argmax = |d: &Dist| {
        d.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .map(|x| x.0 as u32)
            .unwrap_or(0)
    };
    let mut out = Vec::new();
    for (i, prop) in proposals.iter().enumerate() {
        let best = argmax(&target[i]);
        if best == prop.token {
            out.push(best);
        } else {
            out.push(best);
            return Outcome {
                accepted: i,
                tokens: out,
            };
        }
    }
    out.push(argmax(&target[proposals.len()]));
    Outcome {
        accepted: proposals.len(),
        tokens: out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normalised(v: &[f32]) -> Dist {
        let s: f32 = v.iter().sum();
        v.iter().map(|x| x / s).collect()
    }

    /// The defining property: the first emitted token follows the target
    /// distribution *regardless of how bad the draft is*.
    #[test]
    fn output_distribution_equals_the_target_for_any_draft() {
        let p = normalised(&[0.50, 0.25, 0.15, 0.07, 0.03]);
        for q in [
            normalised(&[0.2; 5]),
            normalised(&[0.01, 0.01, 0.01, 0.01, 0.96]),
            p.clone(),
            normalised(&[0.9, 0.05, 0.02, 0.02, 0.01]),
        ] {
            let mut rng = Rng::new(42);
            let n = 300_000;
            let mut counts = [0f64; 5];
            for _ in 0..n {
                let tok = sample(&q, &mut rng);
                let out = verify_sampling(
                    &[Proposal {
                        token: tok,
                        q: q.clone(),
                    }],
                    &[p.clone(), p.clone()],
                    &mut rng,
                );
                counts[out.tokens[0] as usize] += 1.0;
            }
            for (i, c) in counts.iter().enumerate() {
                let freq = c / n as f64;
                assert!(
                    (freq - p[i] as f64).abs() < 0.006,
                    "draft {q:?}: token {i} freq {freq:.4} vs target {:.4}",
                    p[i]
                );
            }
        }
    }

    #[test]
    fn a_perfect_draft_is_always_accepted_and_earns_a_bonus_token() {
        let p = normalised(&[0.6, 0.3, 0.1]);
        let mut rng = Rng::new(1);
        let mut total_accepted = 0;
        for _ in 0..2000 {
            let props: Vec<Proposal> = (0..4)
                .map(|_| Proposal {
                    token: sample(&p, &mut rng),
                    q: p.clone(),
                })
                .collect();
            let target = vec![p.clone(); 5];
            let o = verify_sampling(&props, &target, &mut rng);
            assert_eq!(o.accepted, 4);
            assert_eq!(o.tokens.len(), 5, "4 accepted + 1 bonus");
            total_accepted += o.accepted;
        }
        assert_eq!(total_accepted, 8000);
    }

    #[test]
    fn a_hopeless_draft_still_emits_exactly_one_correct_token() {
        // the draft only ever proposes a token the target forbids
        let p = normalised(&[0.5, 0.5, 0.0]);
        let mut rng = Rng::new(2);
        for _ in 0..500 {
            let o = verify_sampling(
                &[Proposal::deterministic(2, 3), Proposal::deterministic(2, 3)],
                &[p.clone(), p.clone(), p.clone()],
                &mut rng,
            );
            assert_eq!(o.accepted, 0);
            assert_eq!(o.tokens.len(), 1);
            assert!(o.tokens[0] < 2, "must never emit a zero-probability token");
        }
    }

    #[test]
    fn deterministic_proposals_preserve_the_distribution_too() {
        // an n-gram drafter proposes the single token 1; acceptance = p(1)
        let p = normalised(&[0.2, 0.5, 0.3]);
        let mut rng = Rng::new(5);
        let n = 200_000;
        let mut counts = [0f64; 3];
        for _ in 0..n {
            let o = verify_sampling(
                &[Proposal::deterministic(1, 3)],
                &[p.clone(), p.clone()],
                &mut rng,
            );
            counts[o.tokens[0] as usize] += 1.0;
        }
        for i in 0..3 {
            assert!((counts[i] / n as f64 - p[i] as f64).abs() < 0.006);
        }
    }

    #[test]
    fn two_token_joint_distribution_is_preserved() {
        // target depends on the previous token: p(x2 | x1)
        let first = normalised(&[0.7, 0.3]);
        let second = [normalised(&[0.9, 0.1]), normalised(&[0.2, 0.8])];
        let draft_q = normalised(&[0.5, 0.5]);
        let mut rng = Rng::new(9);
        let n = 400_000;
        let mut joint = [[0f64; 2]; 2];
        for _ in 0..n {
            let t0 = sample(&draft_q, &mut rng);
            let t1 = sample(&draft_q, &mut rng);
            // target distributions along the drafted path
            let target = vec![
                first.clone(),
                second[t0 as usize].clone(),
                second[t1 as usize].clone(),
            ];
            let o = verify_sampling(
                &[
                    Proposal {
                        token: t0,
                        q: draft_q.clone(),
                    },
                    Proposal {
                        token: t1,
                        q: draft_q.clone(),
                    },
                ],
                &target,
                &mut rng,
            );
            if o.tokens.len() >= 2 {
                joint[o.tokens[0] as usize][o.tokens[1] as usize] += 1.0;
            } else {
                // only one token emitted: complete the pair by sampling the
                // true conditional (what the next round would do)
                let x1 = o.tokens[0] as usize;
                let x2 = sample(&second[x1], &mut rng) as usize;
                joint[x1][x2] += 1.0;
            }
        }
        for a in 0..2 {
            for b in 0..2 {
                let expect = first[a] as f64 * second[a][b] as f64;
                assert!(
                    (joint[a][b] / n as f64 - expect).abs() < 0.006,
                    "({a},{b}): {:.4} vs {expect:.4}",
                    joint[a][b] / n as f64
                );
            }
        }
    }

    #[test]
    fn greedy_verification_matches_plain_argmax_decoding() {
        let d = |v: &[f32]| v.to_vec();
        let target = vec![
            d(&[0.1, 0.8, 0.1]),
            d(&[0.7, 0.2, 0.1]),
            d(&[0.2, 0.2, 0.6]),
            d(&[0.3, 0.3, 0.4]),
        ];
        let all_good = [
            Proposal::deterministic(1, 3),
            Proposal::deterministic(0, 3),
            Proposal::deterministic(2, 3),
        ];
        let o = verify_greedy(&all_good, &target);
        assert_eq!((o.accepted, o.tokens), (3, vec![1, 0, 2, 2]));
        let diverges = [
            Proposal::deterministic(1, 3),
            Proposal::deterministic(2, 3),
            Proposal::deterministic(2, 3),
        ];
        let o = verify_greedy(&diverges, &target);
        assert_eq!(
            (o.accepted, o.tokens),
            (1, vec![1, 0]),
            "emits the target's token at the first mismatch"
        );
        assert_eq!(verify_greedy(&[], &target[..1]).tokens, vec![1]);
    }

    #[test]
    #[should_panic(expected = "one target distribution per position")]
    fn wrong_number_of_target_distributions_is_a_programming_error() {
        let p = vec![0.5, 0.5];
        verify_sampling(&[Proposal::deterministic(0, 2)], &[p], &mut Rng::new(1));
    }
}
