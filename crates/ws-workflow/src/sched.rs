//! Serving scheduler: which waiting requests to admit and how much prompt
//! to process per iteration, so long prompts do not stall everyone else's
//! token stream and interactive requests are not starved by batch jobs.
//!
//! A runtime calls [`Scheduler::plan`] once per iteration. The simulator
//! below drives the same code against a cost model to compare policies.

use serde::Serialize;
use ws_telemetry::stats::{Summary, summarize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Class {
    /// A person is waiting: low time-to-first-token matters.
    Interactive,
    /// Throughput work with a loose deadline.
    Batch,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub id: u32,
    pub arrival_s: f64,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    pub class: Class,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Process a whole prompt in one iteration, first come first served.
    WholePrefill,
    /// First come first served, but at most `chunk` prompt tokens per iteration.
    Chunked { chunk: u32 },
    /// Interactive first; prompt budget sized so an iteration stays within
    /// the inter-token-latency target; batch work only uses what is left.
    SloAware,
}

/// What one engine iteration costs.
#[derive(Clone, Copy, Debug)]
pub struct CostModel {
    /// Reading the weights once (independent of batch).
    pub base_s: f64,
    /// Extra per decoding sequence (KV reads, sampling).
    pub per_decode_s: f64,
    /// Per prompt token processed.
    pub per_prefill_token_s: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Concurrent sequences the KV cache can hold.
    pub max_seqs: usize,
    /// Target inter-token latency for the SLO-aware policy.
    pub itl_target_s: f64,
    /// Interactive requests should see a first token within this.
    pub ttft_slo_s: f64,
}

#[derive(Clone, Debug)]
pub struct Seq {
    pub req: Request,
    pub prompt_left: u32,
    pub output_left: u32,
    pub admitted_s: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// (index into `running`, prompt tokens to process this iteration)
    pub prefill: Vec<(usize, u32)>,
    /// Waiting indices to admit this iteration.
    pub admit: Vec<usize>,
}

pub struct Scheduler {
    pub policy: Policy,
    pub cost: CostModel,
    pub limits: Limits,
}

impl Scheduler {
    pub fn new(policy: Policy, cost: CostModel, limits: Limits) -> Self {
        Scheduler {
            policy,
            cost,
            limits,
        }
    }

    /// Decides admissions and the per-sequence prompt budget for the next
    /// iteration. `waiting` is in arrival order.
    pub fn plan(&self, waiting: &[Request], running: &[Seq]) -> Plan {
        let mut plan = Plan::default();
        let free = self.limits.max_seqs.saturating_sub(running.len());
        let decoding = running.iter().filter(|s| s.prompt_left == 0).count();

        // admission order
        let mut order: Vec<usize> = (0..waiting.len()).collect();
        if self.policy == Policy::SloAware {
            order.sort_by(|a, b| {
                let (ra, rb) = (&waiting[*a], &waiting[*b]);
                (ra.class as u8)
                    .cmp(&(rb.class as u8))
                    .then(ra.arrival_s.total_cmp(&rb.arrival_s))
            });
        }
        // The naive policy handles one prompt at a time, entirely.
        let admit_cap = if self.policy == Policy::WholePrefill {
            free.min(1)
        } else {
            free
        };
        plan.admit = order.iter().copied().take(admit_cap).collect();

        // prompt budget for this iteration
        let budget: u32 = match self.policy {
            Policy::WholePrefill => u32::MAX,
            Policy::Chunked { chunk } => chunk,
            Policy::SloAware => {
                let headroom = self.limits.itl_target_s
                    - self.cost.base_s
                    - self.cost.per_decode_s * decoding as f64;
                // always make *some* progress, or a saturated engine would never finish a prompt
                ((headroom / self.cost.per_prefill_token_s).floor().max(16.0)) as u32
            }
        };
        let mut left = budget;
        // sequences already prefilling, interactive first under SLO-aware
        let mut prefilling: Vec<usize> = (0..running.len())
            .filter(|i| running[*i].prompt_left > 0)
            .collect();
        if self.policy == Policy::SloAware {
            prefilling.sort_by_key(|i| running[*i].req.class as u8);
        }
        for i in prefilling {
            if left == 0 {
                break;
            }
            let take = running[i].prompt_left.min(left);
            plan.prefill.push((i, take));
            left -= take;
        }
        // newly admitted sequences join the budget at the end of `running`
        for (k, w) in plan.admit.iter().enumerate() {
            if left == 0 {
                break;
            }
            let take = waiting[*w].prompt_tokens.min(left);
            plan.prefill.push((running.len() + k, take));
            left -= take;
        }
        plan
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Metrics {
    pub completed: usize,
    pub makespan_s: f64,
    pub tokens_per_s: f64,
    pub ttft_interactive: Summary,
    pub ttft_batch: Summary,
    /// Gaps between consecutive tokens of the same request, all requests.
    pub itl: Summary,
    /// Interactive requests that met the TTFT SLO.
    pub slo_attainment: f64,
}

/// Runs `requests` to completion under `sched`.
pub fn simulate(sched: &Scheduler, requests: &[Request]) -> Metrics {
    let mut pending: Vec<Request> = requests.to_vec();
    pending.sort_by(|a, b| a.arrival_s.total_cmp(&b.arrival_s));
    let mut pending = std::collections::VecDeque::from(pending);
    let mut waiting: Vec<Request> = Vec::new();
    let mut running: Vec<Seq> = Vec::new();
    let mut last_token: std::collections::HashMap<u32, f64> = Default::default();
    let (mut ttft_i, mut ttft_b, mut itl) = (Vec::new(), Vec::new(), Vec::new());
    let (mut t, mut tokens, mut completed) = (0.0f64, 0u64, 0usize);

    while completed < requests.len() {
        while pending.front().is_some_and(|r| r.arrival_s <= t) {
            waiting.push(pending.pop_front().expect("front exists"));
        }
        if waiting.is_empty() && running.is_empty() {
            t = pending.front().map_or(t, |r| r.arrival_s.max(t)); // idle until the next arrival
            continue;
        }
        let plan = sched.plan(&waiting, &running);
        // admit (highest index first so removals keep earlier indices valid)
        let mut admitted: Vec<Request> = Vec::new();
        let mut idx = plan.admit.clone();
        idx.sort_unstable_by(|a, b| b.cmp(a));
        let order: Vec<usize> = plan.admit.clone();
        for i in &idx {
            admitted.push(waiting.remove(*i));
        }
        // restore the plan's admission order for index stability
        let mut by_plan: Vec<Request> = Vec::new();
        for want in &order {
            let pos = idx.iter().position(|i| i == want).expect("admitted index");
            by_plan.push(admitted[pos].clone());
        }
        for r in by_plan {
            running.push(Seq {
                prompt_left: r.prompt_tokens,
                output_left: r.output_tokens,
                admitted_s: t,
                req: r,
            });
        }

        let decoding: Vec<usize> = (0..running.len())
            .filter(|i| running[*i].prompt_left == 0)
            .collect();
        let prefill_tokens: u32 = plan.prefill.iter().map(|(_, n)| *n).sum();
        let dt = sched.cost.base_s
            + sched.cost.per_decode_s * decoding.len() as f64
            + sched.cost.per_prefill_token_s * prefill_tokens as f64;
        t += dt;

        let mut finished = Vec::new();
        // decode sequences each emit a token
        for i in &decoding {
            let s = &mut running[*i];
            if let Some(prev) = last_token.insert(s.req.id, t) {
                itl.push(t - prev);
            }
            s.output_left -= 1;
            tokens += 1;
            if s.output_left == 0 {
                finished.push(*i);
            }
        }
        // sequences whose prompt completed this iteration emit their first token
        for (i, n) in &plan.prefill {
            let s = &mut running[*i];
            s.prompt_left -= n;
            if s.prompt_left == 0 && s.output_left > 0 {
                let ttft = t - s.req.arrival_s;
                if s.req.class == Class::Interactive {
                    ttft_i.push(ttft)
                } else {
                    ttft_b.push(ttft)
                }
                last_token.insert(s.req.id, t);
                s.output_left -= 1;
                tokens += 1;
                if s.output_left == 0 {
                    finished.push(*i);
                }
            }
        }
        finished.sort_unstable_by(|a, b| b.cmp(a));
        finished.dedup();
        for i in finished {
            running.remove(i);
            completed += 1;
        }
    }
    let slo = if ttft_i.is_empty() {
        1.0
    } else {
        ttft_i
            .iter()
            .filter(|x| **x <= sched.limits.ttft_slo_s)
            .count() as f64
            / ttft_i.len() as f64
    };
    Metrics {
        completed,
        makespan_s: t,
        tokens_per_s: tokens as f64 / t.max(1e-9),
        ttft_interactive: summarize(&ttft_i),
        ttft_batch: summarize(&ttft_b),
        itl: summarize(&itl),
        slo_attainment: slo,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_telemetry::stats::Rng;

    fn sched(p: Policy) -> Scheduler {
        Scheduler::new(
            p,
            CostModel {
                base_s: 0.020,
                per_decode_s: 0.0004,
                per_prefill_token_s: 0.0002,
            },
            Limits {
                max_seqs: 32,
                itl_target_s: 0.050,
                ttft_slo_s: 1.0,
            },
        )
    }

    /// Steady chat traffic with the occasional 16k-token document.
    fn mixed_workload() -> Vec<Request> {
        let mut rng = Rng::new(3);
        let mut v = Vec::new();
        for k in 0..120u32 {
            let id = k;
            let arrival = k as f64 * 0.25;
            let long = k % 15 == 7;
            v.push(Request {
                id,
                arrival_s: arrival,
                prompt_tokens: if long {
                    16_000
                } else {
                    200 + rng.below(300) as u32
                },
                output_tokens: 60 + rng.below(80) as u32,
                class: if long {
                    Class::Batch
                } else {
                    Class::Interactive
                },
            });
        }
        v
    }

    #[test]
    fn every_policy_completes_every_request_and_conserves_tokens() {
        let w = mixed_workload();
        let total: u64 = w.iter().map(|r| r.output_tokens as u64).sum();
        for p in [
            Policy::WholePrefill,
            Policy::Chunked { chunk: 512 },
            Policy::SloAware,
        ] {
            let m = simulate(&sched(p), &w);
            assert_eq!(m.completed, w.len(), "{p:?}");
            assert!(
                (m.tokens_per_s * m.makespan_s - total as f64).abs() < 1.0,
                "{p:?}: tokens must be conserved"
            );
            assert!(m.ttft_interactive.n > 0 && m.itl.n > 0);
        }
    }

    #[test]
    fn chunked_prefill_removes_the_long_prompt_stall() {
        let w = mixed_workload();
        let naive = simulate(&sched(Policy::WholePrefill), &w);
        let chunked = simulate(&sched(Policy::Chunked { chunk: 512 }), &w);
        // a 16k-token prompt costs ~3.2 s of compute; whole-prefill freezes every other stream for it
        assert!(naive.itl.p99 > 3.0, "{:?}", naive.itl);
        assert!(
            chunked.itl.p99 < naive.itl.p99 / 5.0,
            "chunked p99 {} vs naive {}",
            chunked.itl.p99,
            naive.itl.p99
        );
        // Chunking smooths *running* streams. It does not fix time-to-first-token:
        // FCFS keeps the long prompt at the head of the queue, so new chat
        // requests still wait behind it. Only SLO-aware ordering does (see the
        // next test).
        assert!(
            chunked.tokens_per_s >= naive.tokens_per_s * 0.9,
            "chunking must not cost meaningful throughput"
        );
    }

    #[test]
    fn slo_awareness_protects_interactive_users_when_batch_work_floods_in() {
        // a burst of large batch prompts arrives together with chat traffic
        let mut w = mixed_workload();
        for k in 0..20u32 {
            w.push(Request {
                id: 1000 + k,
                arrival_s: 5.0 + k as f64 * 0.05,
                prompt_tokens: 8_000,
                output_tokens: 40,
                class: Class::Batch,
            });
        }
        let chunked = simulate(&sched(Policy::Chunked { chunk: 2048 }), &w);
        let slo = simulate(&sched(Policy::SloAware), &w);
        assert!(
            slo.ttft_interactive.p95 < chunked.ttft_interactive.p95 * 0.8,
            "slo-aware p95 TTFT {:.2}s vs chunked {:.2}s",
            slo.ttft_interactive.p95,
            chunked.ttft_interactive.p95
        );
        assert!(
            slo.slo_attainment > chunked.slo_attainment,
            "{} vs {}",
            slo.slo_attainment,
            chunked.slo_attainment
        );
        assert!(
            slo.itl.p95 <= chunked.itl.p95 * 1.05,
            "and no worse for streaming latency"
        );
        assert_eq!(slo.completed, w.len(), "batch work still finishes");
    }

    #[test]
    fn memory_limits_cap_concurrency() {
        let mut s = sched(Policy::Chunked { chunk: 512 });
        s.limits.max_seqs = 4;
        let reqs: Vec<Request> = (0..20)
            .map(|i| Request {
                id: i,
                arrival_s: 0.0,
                prompt_tokens: 100,
                output_tokens: 30,
                class: Class::Interactive,
            })
            .collect();
        let waiting = reqs.clone();
        let running: Vec<Seq> = (0..3)
            .map(|i| Seq {
                req: reqs[i].clone(),
                prompt_left: 0,
                output_left: 10,
                admitted_s: 0.0,
            })
            .collect();
        let p = s.plan(&waiting[3..], &running);
        assert_eq!(p.admit.len(), 1, "only one slot is free");
        let full: Vec<Seq> = (0..4)
            .map(|i| Seq {
                req: reqs[i].clone(),
                prompt_left: 0,
                output_left: 10,
                admitted_s: 0.0,
            })
            .collect();
        assert!(s.plan(&waiting[4..], &full).admit.is_empty());
        assert_eq!(
            simulate(&s, &reqs).completed,
            20,
            "queued requests are served as slots free up"
        );
    }

    #[test]
    fn slo_aware_budget_adapts_to_decode_load_but_always_progresses() {
        let s = sched(Policy::SloAware);
        let req = |id| Request {
            id,
            arrival_s: 0.0,
            prompt_tokens: 5000,
            output_tokens: 10,
            class: Class::Batch,
        };
        let mk = |n_dec: usize| -> Vec<Seq> {
            (0..n_dec)
                .map(|i| Seq {
                    req: req(i as u32),
                    prompt_left: 0,
                    output_left: 5,
                    admitted_s: 0.0,
                })
                .collect()
        };
        let budget = |n_dec: usize| {
            s.plan(&[req(99)], &mk(n_dec))
                .prefill
                .iter()
                .map(|(_, n)| *n)
                .sum::<u32>()
        };
        assert!(
            budget(0) > budget(16),
            "more decoders → less room for prompt work"
        );
        assert!(
            budget(31) >= 16,
            "even a saturated engine makes progress on prompts"
        );
    }
}
