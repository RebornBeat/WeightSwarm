//! Per-peer measurements used for source selection.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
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

    fn entry(m: &mut HashMap<NodeId, PeerStats>, id: NodeId, addr: SocketAddr) -> &mut PeerStats {
        let e = m.entry(id).or_insert_with(|| PeerStats {
            addr,
            rtt: None,
            goodput: None,
            successes: 0,
            failures: 0,
            bytes_in: 0,
            last_seen: Instant::now(),
            strikes: 0,
        });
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
            e.rtt = Some(Duration::from_secs_f64(ewma(
                e.rtt.map(|d| d.as_secs_f64()),
                rtt.as_secs_f64(),
            )));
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

    /// The peer has not answered in the time it should have needed. It is asked last until it delivers something.
    pub fn record_stall(&self, id: &NodeId) {
        self.with(|m| {
            if let Some(e) = m.get_mut(id) {
                e.strikes += 1;
            }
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
                let reliability = if total == 0.0 {
                    0.7
                } else {
                    (p.successes as f64 + 1.0) / (total + 2.0)
                };
                let rtt_ms = p.rtt.map_or(80.0, |d| d.as_secs_f64() * 1e3);
                let speed = p.goodput.map_or(1.0, |g| (g / 1e6).max(0.05)); // MB/s
                let strike_penalty = 0.5f64.powi(p.strikes.min(8) as i32);
                reliability * speed / (1.0 + rtt_ms / 50.0) * strike_penalty
            }
        })
    }

    /// Like [`score`](Self::score) but with a bonus for peers that share a
    /// network prefix with `local` (same LAN or provider), which usually
    /// means fewer hops and cheaper transfer even before any measurement.
    pub fn score_near(&self, id: &NodeId, local: IpAddr) -> f64 {
        let base = self.score(id);
        match self.get(id) {
            Some(p) => base * (1.0 + 0.5 * locality(local, p.addr.ip())),
            None => base,
        }
    }

    /// Candidates ordered best-first, preferring nearby peers.
    pub fn rank_near(&self, ids: &[NodeId], local: IpAddr) -> Vec<NodeId> {
        let mut v: Vec<(f64, NodeId)> = ids
            .iter()
            .map(|i| (self.score_near(i, local), *i))
            .collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        v.into_iter().map(|x| x.1).collect()
    }

    /// Candidates ordered best-first.
    pub fn rank(&self, ids: &[NodeId]) -> Vec<NodeId> {
        let mut v: Vec<(f64, NodeId)> = ids.iter().map(|i| (self.score(i), *i)).collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        v.into_iter().map(|x| x.1).collect()
    }
}

/// Closeness of two addresses in `[0, 1]`: the shared leading bits relative
/// to a /24 (IPv4) or /48 (IPv6) boundary. Loopback and link-local pairs
/// count as fully local; mixed families share nothing.
pub fn locality(a: IpAddr, b: IpAddr) -> f64 {
    fn common(x: &[u8], y: &[u8]) -> u32 {
        let mut bits = 0;
        for (p, q) in x.iter().zip(y) {
            let d = p ^ q;
            if d == 0 {
                bits += 8;
            } else {
                bits += d.leading_zeros();
                break;
            }
        }
        bits
    }
    match (a, b) {
        (IpAddr::V4(x), IpAddr::V4(y)) => {
            if x.is_loopback() && y.is_loopback() {
                return 1.0;
            }
            (common(&x.octets(), &y.octets()) as f64 / 24.0).min(1.0)
        }
        (IpAddr::V6(x), IpAddr::V6(y)) => {
            if x.is_loopback() && y.is_loopback() {
                return 1.0;
            }
            (common(&x.octets(), &y.octets()) as f64 / 48.0).min(1.0)
        }
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locality_orders_addresses_by_shared_prefix() {
        let ip = |s: &str| s.parse::<IpAddr>().unwrap();
        let me = ip("192.168.1.10");
        assert_eq!(locality(me, ip("192.168.1.77")), 1.0, "same /24");
        assert!(locality(me, ip("192.168.2.5")) > locality(me, ip("10.0.0.1")));
        assert!(locality(me, ip("192.168.2.5")) < 1.0);
        assert_eq!(locality(me, ip("2001:db8::1")), 0.0, "different families");
        assert_eq!(locality(ip("127.0.0.1"), ip("127.0.0.1")), 1.0);
        assert!(locality(ip("2001:db8:1::1"), ip("2001:db8:1:5::2")) == 1.0);
        assert!(locality(ip("2001:db8:1::1"), ip("2001:db8:9::2")) < 1.0);
    }

    #[test]
    fn nearby_peers_win_ties_but_not_over_a_much_better_far_peer() {
        let b = PeerBook::new();
        let (near, far, fast_far) = (id(1), id(2), id(3));
        let rtt = Duration::from_millis(20);
        for _ in 0..4 {
            b.record_success(near, "192.168.1.20:9".parse().unwrap(), rtt, 1_000_000);
            b.record_success(far, "8.8.8.8:9".parse().unwrap(), rtt, 1_000_000);
            b.record_success(
                fast_far,
                "9.9.9.9:9".parse().unwrap(),
                Duration::from_millis(5),
                40_000_000,
            );
        }
        let me: IpAddr = "192.168.1.10".parse().unwrap();
        let tie = b.rank_near(&[far, near], me);
        assert_eq!(tie[0], near, "equal measurements → the neighbour first");
        assert_eq!(
            b.rank_near(&[near, fast_far], me)[0],
            fast_far,
            "locality is a nudge, not an override"
        );
        assert_eq!(b.rank_near(&[], me), vec![]);
    }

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
