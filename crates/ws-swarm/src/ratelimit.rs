//! Per-peer request rate limiting for the swarm service.
//!
//! Every peer owns a token bucket. A request spends tokens in proportion to the work it makes this
//! node do (a ping is cheap, a manifest or challenge read is not), so a peer that floods any handler
//! is answered `Busy` instead of consuming the node. The table of buckets is itself bounded so that a
//! swarm of throw-away identities cannot grow it without limit.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use ws_net::NodeId;

#[derive(Clone, Copy, Debug)]
pub struct RateConfig {
    /// Sustained tokens per second granted to each peer.
    pub per_sec: f64,
    /// Bucket capacity: the largest burst a peer can spend at once.
    pub burst: f64,
    /// Most peers tracked at once; the least recently seen are forgotten beyond this.
    pub max_peers: usize,
}

impl Default for RateConfig {
    fn default() -> Self {
        RateConfig {
            per_sec: 500.0,
            burst: 1000.0,
            max_peers: 20_000,
        }
    }
}

#[derive(Clone, Copy)]
struct Bucket {
    tokens: f64,
    last: Instant,
}

pub struct RateLimiter {
    cfg: RateConfig,
    buckets: Mutex<HashMap<NodeId, Bucket>>,
}

impl RateLimiter {
    pub fn new(cfg: RateConfig) -> Self {
        RateLimiter {
            cfg,
            buckets: Mutex::new(HashMap::new()),
        }
    }

    /// Spends `cost` tokens for `peer` if it has them. `Err(retry)` says how long until it would.
    pub fn check(&self, peer: &NodeId, cost: f64) -> Result<(), Duration> {
        self.check_at(peer, cost, Instant::now())
    }

    /// [`check`](Self::check) with an explicit clock, for tests.
    pub fn check_at(&self, peer: &NodeId, cost: f64, now: Instant) -> Result<(), Duration> {
        let cfg = self.cfg;
        // a request dearer than the bucket could ever hold would never be admitted: cap it
        let cost = cost.min(cfg.burst);
        let mut map = self.buckets.lock().unwrap_or_else(|p| p.into_inner());
        if map.len() >= cfg.max_peers && !map.contains_key(peer) {
            // forget the half that has been quiet the longest
            let mut by_age: Vec<(Instant, NodeId)> =
                map.iter().map(|(k, b)| (b.last, *k)).collect();
            by_age.sort();
            for (_, k) in by_age.into_iter().take(cfg.max_peers / 2 + 1) {
                map.remove(&k);
            }
        }
        let b = map.entry(*peer).or_insert(Bucket {
            tokens: cfg.burst,
            last: now,
        });
        let elapsed = now.saturating_duration_since(b.last).as_secs_f64();
        b.tokens = (b.tokens + elapsed * cfg.per_sec).min(cfg.burst);
        b.last = now;
        if b.tokens >= cost {
            b.tokens -= cost;
            Ok(())
        } else {
            Err(Duration::from_secs_f64(
                (cost - b.tokens) / cfg.per_sec.max(f64::MIN_POSITIVE),
            ))
        }
    }

    pub fn tracked_peers(&self) -> usize {
        self.buckets.lock().unwrap_or_else(|p| p.into_inner()).len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u8) -> NodeId {
        NodeId([n; 32])
    }

    #[test]
    fn a_burst_is_allowed_then_refused_then_refills() {
        let rl = RateLimiter::new(RateConfig {
            per_sec: 10.0,
            burst: 20.0,
            max_peers: 100,
        });
        let t0 = Instant::now();
        for _ in 0..20 {
            assert!(rl.check_at(&id(1), 1.0, t0).is_ok());
        }
        let wait = rl.check_at(&id(1), 1.0, t0).unwrap_err();
        assert!(
            wait >= Duration::from_millis(99) && wait <= Duration::from_millis(101),
            "{wait:?}"
        );
        // a tenth of a second later exactly one more is admitted
        let t1 = t0 + Duration::from_millis(100);
        assert!(rl.check_at(&id(1), 1.0, t1).is_ok());
        assert!(rl.check_at(&id(1), 1.0, t1).is_err());
        // refilling never exceeds the burst
        let t2 = t1 + Duration::from_secs(3600);
        for _ in 0..20 {
            assert!(rl.check_at(&id(1), 1.0, t2).is_ok());
        }
        assert!(rl.check_at(&id(1), 1.0, t2).is_err());
    }

    #[test]
    fn peers_are_limited_independently_and_costs_are_weighted() {
        let rl = RateLimiter::new(RateConfig {
            per_sec: 1.0,
            burst: 10.0,
            max_peers: 100,
        });
        let t = Instant::now();
        assert!(rl.check_at(&id(1), 10.0, t).is_ok());
        assert!(rl.check_at(&id(1), 1.0, t).is_err());
        assert!(
            rl.check_at(&id(2), 5.0, t).is_ok(),
            "another peer is unaffected"
        );
        assert!(rl.check_at(&id(2), 5.0, t).is_ok());
        assert!(rl.check_at(&id(2), 5.0, t).is_err());
        // a request dearer than the whole bucket is still admissible from a full bucket
        assert!(rl.check_at(&id(3), 1e9, t).is_ok());
    }

    #[test]
    fn the_peer_table_stays_bounded_under_identity_churn() {
        let rl = RateLimiter::new(RateConfig {
            per_sec: 1.0,
            burst: 5.0,
            max_peers: 50,
        });
        let t = Instant::now();
        for i in 0..1000u32 {
            let mut b = [0u8; 32];
            b[..4].copy_from_slice(&i.to_le_bytes());
            let _ = rl.check_at(&NodeId(b), 1.0, t + Duration::from_millis(i as u64));
            assert!(rl.tracked_peers() <= 50, "{}", rl.tracked_peers());
        }
    }
}
