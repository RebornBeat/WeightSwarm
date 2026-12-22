//! Deciding which predicted experts are worth fetching ahead of time.
//!
//! A prefetch is a bet: it spends link time and cache space now to save a
//! stall later, and loses both if the expert is not used. The expected net
//! value of fetching expert `e` (probability `p`, transfer time `T`, `d`
//! seconds until it is needed) is
//!
//! ```text
//! saved   = p · min(T, d)                  stall hidden when it is used
//! wasted  = (1 − p) · T · waste_weight     link time spent when it is not
//! displace = bytes · displacement_per_byte cache pressure caused
//! net     = saved · stall_weight − wasted − displace
//! ```
//! Candidates with positive net value are taken best-density-first until the
//! link-time budget for the window is spent.

use crate::ExpertKey;

#[derive(Clone, Copy, Debug)]
pub struct Tier {
    pub bytes_per_s: f64,
    pub latency_s: f64,
}

impl Tier {
    pub fn transfer_s(&self, bytes: u64) -> f64 {
        self.latency_s + bytes as f64 / self.bytes_per_s.max(1.0)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub key: ExpertKey,
    /// Calibrated probability of being used.
    pub prob: f64,
    pub bytes: u64,
    /// Seconds until the expert is needed.
    pub deadline_s: f64,
    /// Where it would be fetched from.
    pub tier: Tier,
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub stall_weight: f64,
    pub waste_weight: f64,
    /// Seconds of cost per byte of cache displaced.
    pub displacement_per_byte: f64,
    /// Link time available in this window (seconds).
    pub link_budget_s: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            stall_weight: 1.0,
            waste_weight: 0.5,
            displacement_per_byte: 0.0,
            link_budget_s: f64::INFINITY,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decision {
    pub key: ExpertKey,
    pub net_value_s: f64,
    /// The transfer finishes before the deadline (fully hides the stall).
    pub arrives_in_time: bool,
}

pub fn net_value(c: &Candidate, p: &Params) -> f64 {
    let t = c.tier.transfer_s(c.bytes);
    let saved = c.prob * t.min(c.deadline_s.max(0.0));
    let wasted = (1.0 - c.prob) * t * p.waste_weight;
    saved * p.stall_weight - wasted - c.bytes as f64 * p.displacement_per_byte
}

/// Returns the experts to prefetch, best first.
pub fn plan(cands: &[Candidate], p: &Params) -> Vec<Decision> {
    let mut scored: Vec<(f64, f64, &Candidate)> = cands
        .iter()
        .filter(|c| c.prob > 0.0 && c.bytes > 0)
        .map(|c| (net_value(c, p), c.tier.transfer_s(c.bytes), c))
        .filter(|(v, _, _)| *v > 0.0)
        .collect();
    scored.sort_by(|a, b| (b.0 / b.1).total_cmp(&(a.0 / a.1)));
    let mut spent = 0.0;
    let mut out = Vec::new();
    for (v, t, c) in scored {
        if spent + t > p.link_budget_s {
            continue;
        }
        spent += t;
        out.push(Decision {
            key: c.key,
            net_value_s: v,
            arrives_in_time: t <= c.deadline_s,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const NVME: Tier = Tier {
        bytes_per_s: 3.0e9,
        latency_s: 100e-6,
    };
    const WAN: Tier = Tier {
        bytes_per_s: 20e6,
        latency_s: 40e-3,
    };

    fn cand(e: usize, prob: f64, bytes: u64, deadline: f64, tier: Tier) -> Candidate {
        Candidate {
            key: ExpertKey::new(0, e),
            prob,
            bytes,
            deadline_s: deadline,
            tier,
        }
    }

    #[test]
    fn likely_cheap_experts_are_fetched_and_unlikely_expensive_ones_are_not() {
        let p = Params::default();
        let picks = plan(
            &[
                cand(0, 0.9, 50 << 20, 0.01, NVME),
                cand(1, 0.02, 500 << 20, 0.01, WAN),
                cand(2, 0.5, 50 << 20, 0.01, NVME),
            ],
            &p,
        );
        let keys: Vec<_> = picks.iter().map(|d| d.key.expert).collect();
        assert!(
            keys.contains(&0) && keys.contains(&2) && !keys.contains(&1),
            "{keys:?}"
        );
        assert_eq!(keys[0], 0, "higher-value first");
    }

    #[test]
    fn a_fetch_that_cannot_finish_still_helps_partially_but_is_flagged() {
        let c = cand(0, 0.8, 100 << 20, 0.005, NVME); // ~35 ms transfer, 5 ms deadline
        let d = plan(&[c], &Params::default());
        assert_eq!(d.len(), 1);
        assert!(!d[0].arrives_in_time);
        assert!(d[0].net_value_s > 0.0);
    }

    #[test]
    fn wasted_bandwidth_makes_marginal_bets_unprofitable() {
        let c = cand(0, 0.15, 200 << 20, 1.0, WAN); // 10 s of link time at 15% odds
        assert!(plan(&[c], &Params::default()).is_empty());
        let cheap = Params {
            waste_weight: 0.0,
            ..Default::default()
        };
        assert!(
            !plan(&[c], &cheap).is_empty(),
            "free bandwidth makes any positive-probability fetch worthwhile"
        );
    }

    #[test]
    fn link_budget_caps_the_plan_and_prefers_value_density() {
        let cands: Vec<_> = (0..10)
            .map(|e| cand(e, 0.6, 30 << 20, 1.0, NVME))
            .chain([cand(10, 0.99, 1 << 20, 1.0, NVME)])
            .collect();
        let one = NVME.transfer_s(30 << 20);
        let p = Params {
            link_budget_s: one * 2.5 + NVME.transfer_s(1 << 20),
            ..Default::default()
        };
        let d = plan(&cands, &p);
        assert!(d.len() <= 3 + 1, "{d:?}");
        assert_eq!(
            d[0].key.expert, 10,
            "the near-certain tiny expert has the best value density"
        );
        let total: f64 = d
            .iter()
            .map(|x| {
                cands
                    .iter()
                    .find(|c| c.key == x.key)
                    .map(|c| c.tier.transfer_s(c.bytes))
                    .unwrap()
            })
            .sum();
        assert!(total <= p.link_budget_s + 1e-9);
    }

    #[test]
    fn displacement_cost_can_veto() {
        let c = cand(0, 0.6, 100 << 20, 1.0, NVME);
        assert!(!plan(&[c], &Params::default()).is_empty());
        assert!(
            plan(&[cand(0, 0.3, 100 << 20, 1.0, NVME)], &Params::default()).is_empty(),
            "30% odds do not repay the wasted link time"
        );
        let tight = Params {
            displacement_per_byte: 1e-6,
            ..Default::default()
        };
        assert!(plan(&[c], &tight).is_empty());
        assert!(
            plan(
                &[cand(0, 0.0, 100, 1.0, NVME), cand(1, 0.9, 0, 1.0, NVME)],
                &Params::default()
            )
            .is_empty()
        );
    }
}
