//! Per-request adaptive draft length. Acceptance varies by prompt and by
//! position, so the controller tracks per-position acceptance online and
//! re-picks the draft length that maximises expected tokens per second
//! under measured costs.

use crate::portfolio::{Method, Target, tokens_per_s};

#[derive(Clone, Debug)]
pub struct AdaptiveGamma {
    /// EWMA of the probability that a draft survives to position `i`
    /// given that earlier positions were accepted.
    pos_alpha: Vec<f64>,
    attempts: Vec<f64>,
    rate: f64,
    draft_s: f64,
    max_gamma: usize,
}

impl AdaptiveGamma {
    pub fn new(max_gamma: usize, prior_alpha: f64, draft_s: f64) -> Self {
        AdaptiveGamma {
            pos_alpha: vec![prior_alpha; max_gamma],
            attempts: vec![0.0; max_gamma],
            rate: 0.03,
            draft_s,
            max_gamma,
        }
    }

    /// Records one verification round: `proposed` draft tokens, `accepted` of
    /// them accepted (a prefix).
    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        // Evidence ages: positions no longer being reached gradually lose
        // their weight and fall back to the inherited estimate.
        for n in self.attempts.iter_mut() {
            *n *= Self::FORGET;
        }
        for i in 0..proposed.min(self.max_gamma) {
            let reached = i <= accepted; // position i was actually tested
            if !reached {
                break;
            }
            let hit = if i < accepted { 1.0 } else { 0.0 };
            // 1/n at first (fast, unbiased), settling to a small constant
            // step so the estimate is stable yet still follows drift
            let step = (1.0 / (self.attempts[i] + 1.0)).max(self.rate);
            self.pos_alpha[i] += step * (hit - self.pos_alpha[i]);
            self.attempts[i] += 1.0;
        }
    }

    /// Observations needed before a position's own estimate is trusted.
    const RELIABLE: f64 = 20.0;
    /// Per-round decay of observation counts.
    const FORGET: f64 = 0.998;

    /// Acceptance estimate for position `i`. A position that has rarely been
    /// reached inherits the previous position's estimate (optimism under
    /// uncertainty), so the controller keeps trying longer drafts until the
    /// data shows acceptance really falls off; otherwise it could never
    /// learn about positions beyond its current draft length.
    fn effective_alpha(&self, i: usize) -> f64 {
        if self.attempts[i] >= Self::RELIABLE || i == 0 {
            self.pos_alpha[i]
        } else {
            self.effective_alpha(i - 1)
        }
    }

    /// Expected tokens for draft length `g` from the per-position estimates.
    fn expected(&self, g: usize) -> f64 {
        let mut survive = 1.0;
        let mut e = 1.0; // the corrected/bonus token
        for i in 0..g {
            survive *= self.effective_alpha(i);
            e += survive;
        }
        e
    }

    /// The draft length to use next.
    pub fn choose(&self, target: &Target) -> usize {
        let mut best = (0usize, 1.0 / target.step_s);
        for g in 1..=self.max_gamma {
            let tps = self.expected(g) / (g as f64 * self.draft_s + target.verify_s(g + 1));
            if tps > best.1 {
                best = (g, tps);
            }
        }
        best.0
    }

    pub fn alpha_at(&self, position: usize) -> f64 {
        self.effective_alpha(position)
    }

    /// A summary `Method` for the portfolio selector, using the mean
    /// per-position acceptance.
    pub fn as_method(&self, name: &str, memory_bytes: u64, exact: bool) -> Method {
        let seen: f64 = self.attempts.iter().sum();
        let alpha = if seen > 0.0 {
            self.pos_alpha
                .iter()
                .zip(&self.attempts)
                .map(|(a, n)| a * n)
                .sum::<f64>()
                / seen
        } else {
            self.pos_alpha[0]
        };
        Method {
            name: name.into(),
            draft_s: self.draft_s,
            memory_bytes,
            alpha,
            exact,
        }
    }
}

/// Sanity: for a constant-α workload the adaptive controller must agree with
/// the closed-form optimum.
pub fn closed_form_gamma(alpha: f64, draft_s: f64, t: &Target, max_gamma: usize) -> usize {
    let m = Method {
        name: "x".into(),
        draft_s,
        memory_bytes: 0,
        alpha,
        exact: true,
    };
    let mut best = (0usize, 1.0 / t.step_s);
    for g in 1..=max_gamma {
        let tps = tokens_per_s(&m, t, g);
        if tps > best.1 {
            best = (g, tps);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_telemetry::stats::Rng;

    fn target() -> Target {
        Target {
            step_s: 0.025,
            verify_slope: 0.05,
        }
    }

    fn feed(a: &mut AdaptiveGamma, alpha: f64, rounds: usize, seed: u64) {
        let mut rng = Rng::new(seed);
        for _ in 0..rounds {
            let g = a.choose(&target()).max(1);
            let mut acc = 0;
            while acc < g && rng.unit() < alpha {
                acc += 1;
            }
            a.observe(g, acc);
        }
    }

    #[test]
    fn converges_to_the_closed_form_optimum() {
        for alpha in [0.4, 0.7, 0.9] {
            let mut a = AdaptiveGamma::new(10, 0.5, 0.002);
            feed(&mut a, alpha, 4000, 3);
            let got = a.choose(&target());
            let want = closed_form_gamma(alpha, 0.002, &target(), 10);
            assert!(
                got.abs_diff(want) <= 1,
                "α={alpha}: adaptive {got} vs closed-form {want}"
            );
        }
    }

    #[test]
    fn backs_off_to_no_speculation_when_drafts_keep_failing() {
        let mut a = AdaptiveGamma::new(8, 0.8, 0.010); // optimistic prior, costly drafter
        feed(&mut a, 0.05, 2000, 4);
        assert_eq!(
            a.choose(&target()),
            0,
            "should stop drafting when it only costs time"
        );
    }

    #[test]
    fn tracks_a_change_in_the_workload() {
        let mut a = AdaptiveGamma::new(10, 0.5, 0.002);
        feed(&mut a, 0.9, 3000, 5);
        let confident = a.choose(&target());
        feed(&mut a, 0.2, 3000, 6);
        let wary = a.choose(&target());
        assert!(confident > wary, "{confident} → {wary}");
        let m = a.as_method("adaptive", 1 << 28, true);
        assert!(m.alpha < 0.5);
        assert!(a.alpha_at(0) < 0.4);
    }
}
