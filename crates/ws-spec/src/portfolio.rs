//! Choosing a speculative method: which drafter, how many tokens ahead, or
//! none at all. The decision is arithmetic on *measured* acceptance and
//! cost, because a draft that is slow or often wrong loses to plain decoding.
//!
//! With per-token acceptance probability `α` and draft length `γ`, one
//! verification step yields on average
//! `E = (1 − α^(γ+1)) / (1 − α)` tokens (accepted drafts plus the
//! corrected/bonus token), at a cost of `γ · t_draft + t_verify(γ+1)`.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Method {
    pub name: String,
    /// Time for the drafter to produce one token (seconds).
    pub draft_s: f64,
    /// Extra device memory the method needs (bytes).
    pub memory_bytes: u64,
    /// Per-token acceptance probability on the workload.
    pub alpha: f64,
    /// Exact (distribution-preserving) vs approximate.
    pub exact: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Target {
    /// One plain decode step of the target (seconds).
    pub step_s: f64,
    /// Verifying `n` positions in one pass costs `step_s * (1 + verify_slope * (n-1))`:
    /// memory-bound decode reads the weights once however many positions.
    pub verify_slope: f64,
}

impl Target {
    pub fn verify_s(&self, positions: usize) -> f64 {
        self.step_s * (1.0 + self.verify_slope * positions.saturating_sub(1) as f64)
    }
}

/// Expected tokens emitted per verification step.
pub fn expected_tokens(alpha: f64, gamma: usize) -> f64 {
    let a = alpha.clamp(0.0, 0.999_999);
    (1.0 - a.powi(gamma as i32 + 1)) / (1.0 - a)
}

/// Tokens/second for `method` at draft length `gamma`.
pub fn tokens_per_s(m: &Method, t: &Target, gamma: usize) -> f64 {
    let step = gamma as f64 * m.draft_s + t.verify_s(gamma + 1);
    expected_tokens(m.alpha, gamma) / step
}

pub fn baseline_tokens_per_s(t: &Target) -> f64 {
    1.0 / t.step_s
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Choice {
    pub method: Option<String>,
    pub gamma: usize,
    pub tokens_per_s: f64,
    pub speedup: f64,
    pub reason: String,
}

/// The best (method, γ) under a memory budget, or plain decoding when no
/// method clears `min_speedup` (accounting for risk the estimate is off).
pub fn select(
    methods: &[Method],
    t: &Target,
    memory_budget: u64,
    max_gamma: usize,
    min_speedup: f64,
    require_exact: bool,
) -> Choice {
    let base = baseline_tokens_per_s(t);
    let mut best: Option<(f64, &Method, usize)> = None;
    let mut rejected = Vec::new();
    for m in methods {
        if m.memory_bytes > memory_budget {
            rejected.push(format!(
                "{}: needs {} MiB, only {} MiB free",
                m.name,
                m.memory_bytes >> 20,
                memory_budget >> 20
            ));
            continue;
        }
        if require_exact && !m.exact {
            rejected.push(format!("{}: approximate, exactness required", m.name));
            continue;
        }
        for g in 1..=max_gamma {
            let tps = tokens_per_s(m, t, g);
            if best.is_none_or(|b| tps > b.0) {
                best = Some((tps, m, g));
            }
        }
    }
    match best {
        Some((tps, m, g)) if tps / base >= min_speedup => Choice {
            method: Some(m.name.clone()),
            gamma: g,
            tokens_per_s: tps,
            speedup: tps / base,
            reason: format!(
                "{} at γ={g}: {:.2}× over plain decoding (α={:.2})",
                m.name,
                tps / base,
                m.alpha
            ),
        },
        Some((tps, m, _)) => Choice {
            method: None,
            gamma: 0,
            tokens_per_s: base,
            speedup: 1.0,
            reason: format!(
                "best candidate {} reaches only {:.2}× (< {min_speedup:.2}× required); plain decoding is better value",
                m.name,
                tps / base
            ),
        },
        None => Choice {
            method: None,
            gamma: 0,
            tokens_per_s: base,
            speedup: 1.0,
            reason: if rejected.is_empty() {
                "no speculative methods available".into()
            } else {
                rejected.join("; ")
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> Target {
        Target {
            step_s: 0.025,
            verify_slope: 0.05,
        } // 40 tok/s, nearly free to verify extra positions
    }

    fn method(name: &str, alpha: f64, draft_s: f64) -> Method {
        Method {
            name: name.into(),
            draft_s,
            memory_bytes: 1 << 30,
            alpha,
            exact: true,
        }
    }

    #[test]
    fn expected_tokens_matches_the_closed_form_and_limits() {
        assert!(
            (expected_tokens(0.0, 4) - 1.0).abs() < 1e-12,
            "never-accepted drafts still yield the corrected token"
        );
        assert!((expected_tokens(1.0, 4) - 5.0).abs() < 1e-3);
        assert!((expected_tokens(0.5, 2) - 1.75).abs() < 1e-12);
        // Monte-Carlo cross-check of the formula
        let mut rng = ws_telemetry::stats::Rng::new(1);
        let (alpha, gamma) = (0.7, 5);
        let n = 200_000;
        let total: usize = (0..n)
            .map(|_| {
                let mut acc = 0;
                while acc < gamma && rng.unit() < alpha {
                    acc += 1;
                }
                acc + 1
            })
            .sum();
        assert!((total as f64 / n as f64 - expected_tokens(alpha, gamma)).abs() < 0.02);
    }

    #[test]
    fn high_acceptance_cheap_drafts_win_and_poor_ones_are_declined() {
        let t = target();
        let good = select(&[method("eagle", 0.8, 0.002)], &t, 8 << 30, 8, 1.1, true);
        assert_eq!(good.method.as_deref(), Some("eagle"));
        assert!(good.speedup > 2.0, "{good:?}");
        let bad = select(&[method("weak", 0.15, 0.012)], &t, 8 << 30, 8, 1.1, true);
        assert_eq!(bad.method, None, "{bad:?}");
        assert_eq!(bad.speedup, 1.0);
        assert!(bad.reason.contains("plain decoding"));
    }

    #[test]
    fn optimal_draft_length_grows_with_acceptance() {
        let t = target();
        let best_gamma =
            |alpha: f64| select(&[method("m", alpha, 0.002)], &t, 8 << 30, 16, 1.0, true).gamma;
        assert!(
            best_gamma(0.9) > best_gamma(0.5),
            "{} vs {}",
            best_gamma(0.9),
            best_gamma(0.5)
        );
        assert!(best_gamma(0.5) >= 1);
    }

    #[test]
    fn memory_and_exactness_constraints_are_enforced() {
        let t = target();
        let mut big = method("big", 0.9, 0.002);
        big.memory_bytes = 6 << 30;
        let mut approx = method("approx", 0.95, 0.001);
        approx.exact = false;
        let c = select(&[big.clone(), approx.clone()], &t, 2 << 30, 8, 1.1, true);
        assert_eq!(c.method, None);
        assert!(
            c.reason.contains("big") && c.reason.contains("approx"),
            "{}",
            c.reason
        );
        let c = select(&[big, approx.clone()], &t, 8 << 30, 8, 1.1, false);
        assert!(c.method.is_some());
        assert_eq!(
            select(&[], &t, 0, 8, 1.1, true).reason,
            "no speculative methods available"
        );
        assert_eq!(
            select(&[approx], &t, 8 << 30, 8, 1.1, false)
                .method
                .as_deref(),
            Some("approx")
        );
    }

    #[test]
    fn the_best_of_several_methods_is_chosen() {
        let t = target();
        let c = select(
            &[
                method("ngram", 0.3, 0.0),
                method("eagle", 0.8, 0.003),
                method("medusa", 0.6, 0.001),
            ],
            &t,
            8 << 30,
            8,
            1.1,
            true,
        );
        assert_eq!(c.method.as_deref(), Some("eagle"), "{c:?}");
    }

    #[test]
    fn verification_cost_model_is_memory_bound() {
        let t = target();
        assert!((t.verify_s(1) - 0.025).abs() < 1e-12);
        assert!((t.verify_s(9) - 0.025 * 1.4).abs() < 1e-12);
    }
}
