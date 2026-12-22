//! Model cascades: answer with a small, cheap model when it is confident and
//! escalate to a larger one when it is not. The escalation threshold is
//! chosen from a labelled calibration set so a quality target is met at the
//! lowest expected cost — and it says honestly when no threshold can.

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    /// The small model's confidence in its answer (0..1).
    pub confidence: f64,
    /// Whether the small model's answer was acceptable.
    pub small_correct: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Costs {
    /// Cost of running the small model (always paid).
    pub small: f64,
    /// Cost of additionally running the large model.
    pub large: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    /// Escalate when confidence < threshold.
    pub threshold: f64,
    pub escalation_rate: f64,
    /// Accuracy of the cascade assuming the large model is always right.
    pub quality: f64,
    pub expected_cost: f64,
}

fn evaluate(samples: &[Sample], costs: Costs, threshold: f64) -> Calibration {
    let n = samples.len() as f64;
    let esc = samples.iter().filter(|s| s.confidence < threshold).count() as f64;
    let good = samples
        .iter()
        .filter(|s| s.confidence < threshold || s.small_correct)
        .count() as f64;
    Calibration {
        threshold,
        escalation_rate: esc / n,
        quality: good / n,
        expected_cost: costs.small + costs.large * esc / n,
    }
}

/// The cheapest threshold whose quality reaches `target_quality`. `None`
/// when even escalating everything (quality 1.0 by assumption) cannot — i.e.
/// only for targets above 1 — or when there is no data.
pub fn calibrate(samples: &[Sample], costs: Costs, target_quality: f64) -> Option<Calibration> {
    if samples.is_empty() || target_quality > 1.0 {
        return None;
    }
    let mut candidates: Vec<f64> = samples.iter().map(|s| s.confidence).collect();
    candidates.push(0.0); // never escalate
    candidates.push(f64::INFINITY); // always escalate
    candidates.sort_by(f64::total_cmp);
    candidates.dedup();
    candidates
        .iter()
        .map(|t| evaluate(samples, costs, *t))
        .filter(|c| c.quality >= target_quality)
        .min_by(|a, b| {
            a.expected_cost
                .total_cmp(&b.expected_cost)
                .then(a.threshold.total_cmp(&b.threshold))
        })
}

/// A running cascade that re-checks its calibration as outcomes arrive.
pub struct Cascade {
    pub costs: Costs,
    pub threshold: f64,
    window: std::collections::VecDeque<Sample>,
    cap: usize,
    target: f64,
}

impl Cascade {
    pub fn new(costs: Costs, threshold: f64, target_quality: f64, window: usize) -> Self {
        Cascade {
            costs,
            threshold,
            window: Default::default(),
            cap: window.max(20),
            target: target_quality,
        }
    }

    pub fn should_escalate(&self, confidence: f64) -> bool {
        confidence < self.threshold
    }

    /// Feeds a graded outcome (e.g. from spot checks against the large
    /// model) and re-calibrates once the window is full.
    pub fn observe(&mut self, s: Sample) {
        if self.window.len() == self.cap {
            self.window.pop_front();
        }
        self.window.push_back(s);
        if self.window.len() == self.cap {
            let v: Vec<Sample> = self.window.iter().copied().collect();
            if let Some(c) = calibrate(&v, self.costs, self.target) {
                self.threshold = c.threshold;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_telemetry::stats::Rng;

    /// A small model whose confidence is informative: it is correct more
    /// often when more confident.
    fn data(n: usize, seed: u64) -> Vec<Sample> {
        let mut r = Rng::new(seed);
        (0..n)
            .map(|_| {
                let c = r.unit();
                Sample {
                    confidence: c,
                    small_correct: r.unit() < 0.35 + 0.65 * c,
                }
            })
            .collect()
    }

    const COSTS: Costs = Costs {
        small: 1.0,
        large: 10.0,
    };

    #[test]
    fn the_threshold_trades_cost_for_quality() {
        let d = data(5000, 1);
        let lax = calibrate(&d, COSTS, 0.80).unwrap();
        let strict = calibrate(&d, COSTS, 0.95).unwrap();
        assert!(lax.quality >= 0.80 && strict.quality >= 0.95);
        assert!(strict.threshold > lax.threshold && strict.expected_cost > lax.expected_cost);
        // far cheaper than always using the large model, which costs 11
        assert!(lax.expected_cost < 6.0, "{lax:?}");
        // a target the small model already meets needs no escalation at all
        let base = d.iter().filter(|s| s.small_correct).count() as f64 / d.len() as f64;
        let easy = calibrate(&d, COSTS, base - 0.01).unwrap();
        assert_eq!(easy.escalation_rate, 0.0);
        assert_eq!(easy.expected_cost, COSTS.small);
    }

    #[test]
    fn a_perfect_target_escalates_every_wrong_answer_it_can_see() {
        let d = data(2000, 2);
        let c = calibrate(&d, COSTS, 1.0).unwrap();
        assert_eq!(c.quality, 1.0);
        assert!(c.escalation_rate > 0.5, "{c:?}");
        assert!(calibrate(&d, COSTS, 1.01).is_none());
        assert!(calibrate(&[], COSTS, 0.5).is_none());
    }

    #[test]
    fn an_uninformative_confidence_is_no_better_than_always_escalating() {
        let mut r = Rng::new(3);
        let d: Vec<Sample> = (0..4000)
            .map(|_| Sample {
                confidence: r.unit(),
                small_correct: r.unit() < 0.5,
            })
            .collect();
        let c = calibrate(&d, COSTS, 0.95).unwrap();
        // to reach 95% when confidence says nothing you must escalate ~90% of traffic
        assert!(c.escalation_rate > 0.85, "{c:?}");
    }

    #[test]
    fn the_running_cascade_recalibrates_when_the_small_model_degrades() {
        let mut c = Cascade::new(COSTS, 0.2, 0.9, 400);
        for s in data(400, 5) {
            c.observe(s);
        }
        let healthy = c.threshold;
        // the traffic shifts to harder prompts: the small model is now wrong far more often
        let mut r = Rng::new(6);
        for _ in 0..400 {
            let conf = r.unit();
            c.observe(Sample {
                confidence: conf,
                small_correct: r.unit() < 0.1 + 0.6 * conf,
            });
        }
        assert!(c.threshold > healthy, "{} -> {}", healthy, c.threshold);
        assert!(c.should_escalate(c.threshold - 0.01) && !c.should_escalate(c.threshold + 0.01));
    }
}
