//! Per-peer measurements used for source selection.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::identity::NodeId;

#[derive(Clone, Debug)]
pub struct PeerStats {
    pub addr: SocketAddr,
    /// Smoothed round-trip time of small requests.
    pub rtt: Option<Duration>,
    /// Smoothed goodput of bulk transfers, bytes/second.
    pub goodput: Option<f64>,
    pub successes: u64,
    pub failures: u64,
    pub bytes_in: u64,
    pub last_seen: Instant,
    /// Consecutive failures since the last success.
    pub strikes: u32,
}

#[derive(Default)]
pub struct PeerBook {
    inner: Mutex<HashMap<NodeId, PeerStats>>,
}

const ALPHA: f64 = 0.25;

fn ewma(old: Option<f64>, sample: f64) -> f64 {
    old.map_or(sample, |o| o * (1.0 - ALPHA) + sample * ALPHA)
}

impl PeerBook {
    pub fn new() -> Self {
        Self::default()
    }

    fn with<R>(&self, f: impl FnOnce(&mut HashMap<NodeId, PeerStats>) -> R) -> R {
        f(&mut self.inner.lock().unwrap_or_else(|p| p.into_inner()))
    }

    fn entry<'a>(m: &'a mut HashMap<NodeId, PeerStats>, id: NodeId, addr: SocketAddr) -> &'a mut PeerStats {
        let e = m.entry(id).or_insert_with(|| PeerStats { addr, rtt: None, goodput: None, successes: 0, failures: 0, bytes_in: 0, last_seen: Instant::now(), strikes: 0 });
        e.addr = addr;
        e
    }

    pub fn record_success(&self, id: NodeId, addr: SocketAddr, rtt: Duration, bytes: u64) {
        self.with(|m| {
            let e = Self::entry(m, id, addr);
            e.successes += 1;
            e.strikes = 0;
            e.bytes_in += bytes;
            e.last_seen = Instant::now();
            e.rtt = Some(Duration::from_secs_f64(ewma(e.rtt.map(|d| d.as_secs_f64()), rtt.as_secs_f64())));
            // only large transfers say anything about bandwidth
            if bytes >= 16 * 1024 && rtt > Duration::ZERO {
                e.goodput = Some(ewma(e.goodput, bytes as f64 / rtt.as_secs_f64()));
            }
        });
    }

    pub fn record_failure(&self, id: NodeId, addr: SocketAddr) {
        self.with(|m| {
            let e = Self::entry(m, id, addr);
            e.failures += 1;
            e.strikes += 1;
        });
    }

    pub fn touch(&self, id: NodeId, addr: SocketAddr) {
        self.with(|m| {
            Self::entry(m, id, addr).last_seen = Instant::now();
        });
    }

    pub fn get(&self, id: &NodeId) -> Option<PeerStats> {
        self.with(|m| m.get(id).cloned())
    }

    pub fn len(&self) -> usize {
        self.with(|m| m.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Higher is better. Unknown peers get a neutral prior so they are tried;
    /// repeated failures push a peer to the back.
    pub fn score(&self, id: &NodeId) -> f64 {
        self.with(|m| match m.get(id) {
            None => 1.0,
            Some(p) => {
                let total = (p.successes + p.failures) as f64;
                let reliability = if total == 0.0 { 0.7 } else { (p.successes as f64 + 1.0) / (total + 2.0) };
                let rtt_ms = p.rtt.map_or(80.0, |d| d.as_secs_f64() * 1e3);
                let speed = p.goodput.map_or(1.0, |g| (g / 1e6).max(0.05)); // MB/s
                let strike_penalty = 0.5f64.powi(p.strikes.min(8) as i32);
                reliability * speed / (1.0 + rtt_ms / 50.0) * strike_penalty
            }
        })
    }

    /// Candidates ordered best-first.
    pub fn rank(&self, ids: &[NodeId]) -> Vec<NodeId> {
        let mut v: Vec<(f64, NodeId)> = ids.iter().map(|i| (self.score(i), *i)).collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        v.into_iter().map(|x| x.1).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u8) -> NodeId {
        NodeId([n; 32])
    }
    fn addr() -> SocketAddr {
        "127.0.0.1:1".parse().unwrap()
    }

    #[test]
    fn fast_reliable_peers_rank_first() {
        let b = PeerBook::new();
        for _ in 0..5 {
            b.record_success(id(1), addr(), Duration::from_millis(10), 1 << 20); // ~100MB/s
            b.record_success(id(2), addr(), Duration::from_millis(500), 1 << 20); // ~2MB/s
        }
        for _ in 0..5 {
            b.record_failure(id(3), addr());
        }
        let ranked = b.rank(&[id(3), id(2), id(1), id(4)]);
        assert_eq!(ranked[0], id(1));
        assert_eq!(*ranked.last().unwrap(), id(3));
    }

    #[test]
    fn strikes_reset_on_success() {
        let b = PeerBook::new();
        b.record_failure(id(1), addr());
        b.record_failure(id(1), addr());
        let low = b.score(&id(1));
        b.record_success(id(1), addr(), Duration::from_millis(20), 100_000);
        assert!(b.score(&id(1)) > low);
        assert_eq!(b.get(&id(1)).unwrap().strikes, 0);
    }
}
