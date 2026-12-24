//! Predicting a workflow's next model, and deciding whether preparing it
//! early is worth the resources. Everything is learned locally from the
//! user's own transitions and never leaves the machine.

use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct TransitionModel {
    counts: HashMap<String, HashMap<String, f64>>,
    decay: f64,
}

impl TransitionModel {
    pub fn new(decay: f64) -> Self {
        TransitionModel {
            counts: HashMap::new(),
            decay: decay.clamp(0.0, 1.0),
        }
    }

    pub fn observe(&mut self, from: &str, to: &str) {
        let row = self.counts.entry(from.to_string()).or_default();
        for v in row.values_mut() {
            *v *= self.decay;
        }
        *row.entry(to.to_string()).or_default() += 1.0;
    }

    /// Adds a transition nobody has made yet, worth `weight` observations.
    pub fn declare(&mut self, from: &str, to: &str, weight: f64) {
        *self
            .counts
            .entry(from.to_string())
            .or_default()
            .entry(to.to_string())
            .or_default() += weight;
    }

    /// Likelihood of each successor of `from`, most likely first. The total
    /// observation weight is returned so callers can tell confidence from a
    /// guess made on two data points.
    pub fn predict(&self, from: &str) -> (Vec<(String, f64)>, f64) {
        let Some(row) = self.counts.get(from) else {
            return (Vec::new(), 0.0);
        };
        let total: f64 = row.values().sum();
        if total <= 0.0 {
            return (Vec::new(), 0.0);
        }
        let mut v: Vec<(String, f64)> = row.iter().map(|(k, c)| (k.clone(), c / total)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        (v, total)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Prewarm {
    /// Seconds the user would wait if the model were not ready.
    pub load_s: f64,
    /// Seconds until the next model is likely to be requested.
    pub slack_s: f64,
    /// Does it fit without displacing anything in use?
    pub memory_fits: bool,
    /// Cost weight of loading in vain (bandwidth, energy, cache churn),
    /// relative to one second of user waiting.
    pub waste_weight: f64,
}

/// A pre-warm is a bet with the same shape as a prefetch: a hit hides up to
/// `min(load, slack)` seconds of waiting; a miss wastes `load` seconds of
/// resources. Only worthwhile with enough confidence and room.
pub fn should_prewarm(prob: f64, observations: f64, p: &Prewarm) -> bool {
    const MIN_OBSERVATIONS: f64 = 3.0;
    if !p.memory_fits || observations < MIN_OBSERVATIONS {
        return false;
    }
    let saved = prob * p.load_s.min(p.slack_s.max(0.0));
    let wasted = (1.0 - prob) * p.load_s * p.waste_weight;
    saved > wasted
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cycle(m: &mut TransitionModel, rounds: usize) {
        for _ in 0..rounds {
            m.observe("router", "coder");
            m.observe("coder", "verifier");
            m.observe("verifier", "router");
        }
    }

    #[test]
    fn learns_a_repeating_workflow() {
        let mut m = TransitionModel::new(0.99);
        cycle(&mut m, 10);
        let (next, n) = m.predict("coder");
        assert_eq!(next[0], ("verifier".to_string(), 1.0));
        assert!(n > 9.0);
        assert!(m.predict("unknown").0.is_empty());
    }

    #[test]
    fn splits_probability_between_branches_and_follows_drift() {
        let mut m = TransitionModel::new(0.9);
        for i in 0..40 {
            m.observe("planner", if i % 4 == 0 { "search" } else { "coder" });
        }
        let (next, _) = m.predict("planner");
        assert_eq!(next[0].0, "coder");
        assert!((next[0].1 - 0.75).abs() < 0.12, "{next:?}");
        for _ in 0..60 {
            m.observe("planner", "writer"); // behaviour changes
        }
        assert_eq!(m.predict("planner").0[0].0, "writer");
    }

    #[test]
    fn prewarm_needs_confidence_room_and_a_favourable_bet() {
        let base = Prewarm {
            load_s: 20.0,
            slack_s: 60.0,
            memory_fits: true,
            waste_weight: 0.5,
        };
        assert!(should_prewarm(0.9, 20.0, &base));
        assert!(
            !should_prewarm(0.9, 2.0, &base),
            "two observations are not evidence"
        );
        assert!(
            !should_prewarm(
                0.9,
                20.0,
                &Prewarm {
                    memory_fits: false,
                    ..base
                }
            ),
            "never evict useful work for a guess"
        );
        assert!(
            !should_prewarm(0.2, 20.0, &base),
            "low odds do not repay a 20 s load"
        );
        assert!(
            should_prewarm(
                0.2,
                20.0,
                &Prewarm {
                    waste_weight: 0.05,
                    ..base
                }
            ),
            "cheap speculation is fine at low odds"
        );
        // no slack means preparing can hide nothing
        assert!(!should_prewarm(
            0.9,
            20.0,
            &Prewarm {
                slack_s: 0.0,
                ..base
            }
        ));
    }
}
