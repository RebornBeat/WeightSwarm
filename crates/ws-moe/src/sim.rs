//! A discrete-time simulator of expert streaming, used to compare cache and
//! prefetch policies on controlled routing traces.
//!
//! Model: one transfer link shared by demand fetches and prefetches
//! (transfers serialise on bandwidth, latency overlaps). At the start of each
//! layer the needed experts are resolved — resident ones are free (or wait
//! for an in-flight transfer), missing ones are demand-fetched and stall the
//! token — then the policy may issue prefetches for the next layer, and
//! the layer computes. It measures what a policy achieves; it makes no
//! claim about any specific model or machine.

use std::collections::{BTreeMap, HashMap, HashSet};

use ws_telemetry::stats::Rng;

use crate::ExpertKey;
use crate::cache::{ExpertCache, Insert};
use crate::predict::Ensemble;
use crate::prefetch::{Candidate, Params, Tier, plan};

#[derive(Clone, Debug)]
pub struct RouterModel {
    pub layers: usize,
    pub experts: usize,
    pub top_k: usize,
    /// Zipf exponent of expert popularity (0 = uniform).
    pub zipf_s: f64,
    /// Probability a layer's choice follows the previous layer's.
    pub corr: f64,
    pub seed: u64,
    popularity_order: Vec<usize>,
    follow: Vec<Vec<usize>>,
}

fn permutation(n: usize, rng: &mut Rng) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        v.swap(i, rng.below(i + 1));
    }
    v
}

impl RouterModel {
    pub fn new(
        layers: usize,
        experts: usize,
        top_k: usize,
        zipf_s: f64,
        corr: f64,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed ^ 0xABCD);
        let popularity_order = permutation(experts, &mut rng);
        let follow = (0..layers)
            .map(|_| permutation(experts, &mut rng))
            .collect();
        RouterModel {
            layers,
            experts,
            top_k,
            zipf_s,
            corr,
            seed,
            popularity_order,
            follow,
        }
    }

    fn zipf(&self, rng: &mut Rng) -> usize {
        // inverse-CDF over ranks with weight 1/rank^s
        let total: f64 = (1..=self.experts)
            .map(|r| 1.0 / (r as f64).powf(self.zipf_s))
            .sum();
        let mut u = rng.unit() * total;
        for r in 1..=self.experts {
            u -= 1.0 / (r as f64).powf(self.zipf_s);
            if u <= 0.0 {
                return self.popularity_order[r - 1];
            }
        }
        self.popularity_order[self.experts - 1]
    }

    /// The experts each layer selects for one token.
    pub fn route_token(&self, rng: &mut Rng) -> Vec<Vec<usize>> {
        let mut out: Vec<Vec<usize>> = Vec::with_capacity(self.layers);
        for l in 0..self.layers {
            let mut picks: Vec<usize> = Vec::new();
            let mut guard = 0;
            while picks.len() < self.top_k && guard < 1000 {
                guard += 1;
                let e = if l > 0 && rng.unit() < self.corr {
                    let prev = &out[l - 1];
                    (self.follow[l][prev[picks.len() % prev.len()]] + picks.len()) % self.experts
                } else {
                    self.zipf(rng)
                };
                if !picks.contains(&e) {
                    picks.push(e);
                }
            }
            out.push(picks);
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Policy {
    Lru,
    Gdsf,
    /// GDSF plus predictor-driven prefetch of the top `top_n` candidates.
    GdsfPrefetch {
        top_n: usize,
    },
}

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub cache_experts: usize,
    pub expert_bytes: u64,
    pub tier: Tier,
    pub compute_s_per_layer: f64,
    pub tokens: usize,
    pub warmup_tokens: usize,
    pub policy: Policy,
}

#[derive(Clone, Debug, Default)]
pub struct SimResult {
    pub tokens: usize,
    pub total_s: f64,
    pub stall_s: f64,
    pub tokens_per_s: f64,
    pub hit_rate: f64,
    pub demand_bytes: u64,
    pub prefetch_bytes: u64,
    pub prefetch_used: u64,
    pub prefetch_wasted: u64,
}

struct Lru {
    cap: usize,
    tick: u64,
    map: HashMap<ExpertKey, u64>,
    order: BTreeMap<u64, ExpertKey>,
}

impl Lru {
    fn new(cap: usize) -> Self {
        Lru {
            cap,
            tick: 0,
            map: HashMap::new(),
            order: BTreeMap::new(),
        }
    }
    fn contains(&self, k: &ExpertKey) -> bool {
        self.map.contains_key(k)
    }
    fn touch(&mut self, k: ExpertKey) {
        self.tick += 1;
        if let Some(old) = self.map.insert(k, self.tick) {
            self.order.remove(&old);
        }
        self.order.insert(self.tick, k);
    }
    fn insert(&mut self, k: ExpertKey) -> Vec<ExpertKey> {
        let mut ev = Vec::new();
        self.touch(k);
        while self.map.len() > self.cap {
            let (&t, &victim) = self.order.iter().next().expect("non-empty");
            self.order.remove(&t);
            self.map.remove(&victim);
            ev.push(victim);
        }
        ev
    }
}

enum Store {
    Lru(Lru),
    Gdsf(ExpertCache<()>),
}

impl Store {
    fn contains(&self, k: &ExpertKey) -> bool {
        match self {
            Store::Lru(l) => l.contains(k),
            Store::Gdsf(c) => c.contains(k),
        }
    }
    fn touch(&mut self, k: ExpertKey) {
        match self {
            Store::Lru(l) => l.touch(k),
            Store::Gdsf(c) => {
                c.get(&k);
            }
        }
    }
    /// Inserts and returns evicted keys.
    fn insert(&mut self, k: ExpertKey, bytes: u64, cost: f64, hint: f64) -> Vec<ExpertKey> {
        match self {
            Store::Lru(l) => l.insert(k),
            Store::Gdsf(c) => match c.insert(k, (), bytes, cost, hint) {
                Insert::Admitted(ev) => ev.into_iter().map(|e| e.0).collect(),
                _ => Vec::new(),
            },
        }
    }
}

pub fn simulate(router: &RouterModel, cfg: &SimConfig) -> SimResult {
    let mut rng = Rng::new(router.seed ^ 0x5151);
    let mut store = match cfg.policy {
        Policy::Lru => Store::Lru(Lru::new(cfg.cache_experts)),
        _ => Store::Gdsf(ExpertCache::new(
            cfg.cache_experts as u64 * cfg.expert_bytes,
        )),
    };
    let mut ens = Ensemble::new(router.layers, router.experts);
    let transfer = cfg.tier.transfer_s(cfg.expert_bytes);
    let link_s = cfg.expert_bytes as f64 / cfg.tier.bytes_per_s;

    let mut t = 0.0f64;
    let mut link_free = 0.0f64;
    let mut ready_at: HashMap<ExpertKey, f64> = HashMap::new();
    let mut prefetched: HashSet<ExpertKey> = HashSet::new();
    let mut r = SimResult::default();
    let (mut needs, mut hits) = (0u64, 0u64);
    let mut measured_from = 0.0;
    let mut stall_before = 0.0;

    for tok in 0..cfg.tokens + cfg.warmup_tokens {
        if tok == cfg.warmup_tokens {
            measured_from = t;
            stall_before = r.stall_s;
            r.demand_bytes = 0;
            r.prefetch_bytes = 0;
            r.prefetch_used = 0;
            r.prefetch_wasted = 0;
            needs = 0;
            hits = 0;
        }
        let route = router.route_token(&mut rng);
        for l in 0..router.layers {
            let needed = &route[l];
            let mut resume = t;
            for &e in needed {
                let key = ExpertKey::new(l, e);
                needs += 1;
                if store.contains(&key) {
                    hits += 1;
                    store.touch(key);
                    if prefetched.remove(&key) {
                        r.prefetch_used += 1;
                    }
                    if let Some(&ra) = ready_at.get(&key) {
                        resume = resume.max(ra);
                    }
                } else {
                    let start = t.max(link_free);
                    let done = start + cfg.tier.latency_s + link_s;
                    link_free = start + link_s;
                    r.demand_bytes += cfg.expert_bytes;
                    for victim in store.insert(key, cfg.expert_bytes, transfer, 1.0) {
                        ready_at.remove(&victim);
                        if prefetched.remove(&victim) {
                            r.prefetch_wasted += 1;
                        }
                    }
                    ready_at.insert(key, done);
                    resume = resume.max(done);
                }
            }
            r.stall_s += resume - t;
            t = resume;

            if let Policy::GdsfPrefetch { top_n } = cfg.policy
                && l + 1 < router.layers
            {
                let prev: Vec<(usize, f32)> = needed
                    .iter()
                    .map(|e| (*e, 1.0 / needed.len() as f32))
                    .collect();
                let preds = ens.top_k(l + 1, Some(&prev), top_n);
                let cands: Vec<Candidate> = preds
                    .iter()
                    .filter(|p| !store.contains(&ExpertKey::new(l + 1, p.expert)))
                    .map(|p| Candidate {
                        key: ExpertKey::new(l + 1, p.expert),
                        prob: p.prob,
                        bytes: cfg.expert_bytes,
                        deadline_s: cfg.compute_s_per_layer,
                        tier: cfg.tier,
                    })
                    .collect();
                // link time not already committed to queued transfers, over a short horizon
                let backlog = (link_free - t).max(0.0);
                let params = Params {
                    link_budget_s: (cfg.compute_s_per_layer * 4.0 - backlog).max(0.0),
                    ..Default::default()
                };
                for d in plan(&cands, &params) {
                    let start = t.max(link_free);
                    let done = start + cfg.tier.latency_s + link_s;
                    link_free = start + link_s;
                    r.prefetch_bytes += cfg.expert_bytes;
                    let prob = cands
                        .iter()
                        .find(|c| c.key == d.key)
                        .map_or(0.0, |c| c.prob);
                    for victim in store.insert(d.key, cfg.expert_bytes, transfer, 1.0 + prob * 2.0)
                    {
                        ready_at.remove(&victim);
                        if prefetched.remove(&victim) {
                            r.prefetch_wasted += 1;
                        }
                    }
                    if store.contains(&d.key) {
                        ready_at.insert(d.key, done);
                        prefetched.insert(d.key);
                    }
                }
            }
            t += cfg.compute_s_per_layer;
            let prev_obs: Option<Vec<(usize, f32)>> = (l > 0).then(|| {
                route[l - 1]
                    .iter()
                    .map(|e| (*e, 1.0 / route[l - 1].len() as f32))
                    .collect()
            });
            ens.observe(l, needed, prev_obs.as_deref());
        }
    }
    r.prefetch_wasted += prefetched.len() as u64;
    r.tokens = cfg.tokens;
    r.total_s = t - measured_from;
    r.stall_s -= stall_before;
    r.tokens_per_s = cfg.tokens as f64 / r.total_s.max(1e-12);
    r.hit_rate = if needs == 0 {
        0.0
    } else {
        hits as f64 / needs as f64
    };
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(policy: Policy) -> SimConfig {
        SimConfig {
            cache_experts: 160, // of 12 × 64 = 768
            expert_bytes: 30 << 20,
            tier: Tier {
                bytes_per_s: 3.0e9,
                latency_s: 100e-6,
            },
            compute_s_per_layer: 0.003,
            tokens: 1500,
            warmup_tokens: 300,
            policy,
        }
    }

    #[test]
    fn results_are_deterministic() {
        let r = RouterModel::new(12, 64, 2, 1.1, 0.8, 7);
        let a = simulate(&r, &cfg(Policy::Gdsf));
        let b = simulate(&r, &cfg(Policy::Gdsf));
        assert_eq!((a.stall_s, a.hit_rate), (b.stall_s, b.hit_rate));
    }

    #[test]
    fn a_big_enough_cache_never_stalls_after_warmup() {
        let r = RouterModel::new(4, 8, 2, 1.0, 0.5, 1);
        let mut c = cfg(Policy::Lru);
        c.cache_experts = 4 * 8;
        let res = simulate(&r, &c);
        assert!(res.stall_s < 1e-9 && res.hit_rate > 0.999, "{res:?}");
        assert!((res.total_s - 1500.0 * 4.0 * 0.003).abs() < 1e-6);
    }

    #[test]
    fn frequency_aware_caching_beats_lru_on_skewed_routing() {
        let r = RouterModel::new(12, 64, 2, 1.1, 0.8, 7);
        let lru = simulate(&r, &cfg(Policy::Lru));
        let gdsf = simulate(&r, &cfg(Policy::Gdsf));
        assert!(
            gdsf.hit_rate > lru.hit_rate + 0.02,
            "GDSF {:.3} vs LRU {:.3}",
            gdsf.hit_rate,
            lru.hit_rate
        );
        assert!(
            gdsf.tokens_per_s > lru.tokens_per_s,
            "{:.1} vs {:.1} tok/s",
            gdsf.tokens_per_s,
            lru.tokens_per_s
        );
    }

    /// Experts small enough that the link has slack between demand misses.
    fn slack_cfg(policy: Policy) -> SimConfig {
        SimConfig {
            expert_bytes: 4 << 20,
            ..cfg(policy)
        }
    }

    #[test]
    fn a_saturated_link_cannot_be_helped_by_prefetch() {
        // 30 MB experts: demand misses alone need far more link time than
        // compute provides, so prefetch merely reorders transfers
        let r = RouterModel::new(12, 64, 2, 1.1, 0.9, 7);
        let base = simulate(&r, &cfg(Policy::Gdsf));
        let pf = simulate(&r, &cfg(Policy::GdsfPrefetch { top_n: 3 }));
        assert!(
            base.stall_s > base.total_s * 0.7,
            "scenario should be link-bound: {base:?}"
        );
        assert!(
            pf.stall_s > base.stall_s * 0.9,
            "no free lunch on a saturated link: {} vs {}",
            pf.stall_s,
            base.stall_s
        );
    }

    #[test]
    fn learned_prefetch_cuts_stalls_when_layers_are_correlated_and_the_link_has_slack() {
        let r = RouterModel::new(12, 64, 2, 1.1, 0.9, 7);
        let base = simulate(&r, &slack_cfg(Policy::Gdsf));
        let pf = simulate(&r, &slack_cfg(Policy::GdsfPrefetch { top_n: 3 }));
        assert!(
            pf.stall_s < base.stall_s * 0.95,
            "prefetch stall {:.3}s vs {:.3}s",
            pf.stall_s,
            base.stall_s
        );
        assert!(pf.prefetch_used > 0 && pf.prefetch_bytes > 0);
        let precision =
            pf.prefetch_used as f64 / (pf.prefetch_used + pf.prefetch_wasted).max(1) as f64;
        assert!(precision > 0.25, "prefetch precision {precision:.2}");
    }

    #[test]
    fn prefetch_does_not_help_uncorrelated_routing_and_the_controller_limits_the_damage() {
        let r = RouterModel::new(12, 64, 2, 0.0, 0.0, 9); // uniform, no structure
        let base = simulate(&r, &cfg(Policy::Gdsf));
        let pf = simulate(&r, &cfg(Policy::GdsfPrefetch { top_n: 3 }));
        // no free lunch: with nothing to predict, prefetch must not be a big win…
        assert!(
            pf.stall_s > base.stall_s * 0.85,
            "{} vs {}",
            pf.stall_s,
            base.stall_s
        );
        // …and calibrated probabilities must keep it from being a disaster
        assert!(
            pf.stall_s < base.stall_s * 1.35,
            "prefetch made things much worse: {} vs {}",
            pf.stall_s,
            base.stall_s
        );
    }
}
