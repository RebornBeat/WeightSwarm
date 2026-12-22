//! Reciprocity: bilateral share-ratio accounting, service classes, and the
//! upload shaper.
//!
//! Each node keeps its own view of what it has served to / received from
//! every peer (verifiable because it witnessed the bytes). Combined with
//! storage-proof results and credential lineage, that yields a service
//! class per peer. There is no token and no global ledger: standing is
//! earned by service and decays with disuse because only a rolling window
//! counts.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use ws_core::signing::PublicKey;
use ws_net::NodeId;

use crate::trust::Credential;

const DAY: u64 = 86_400;

#[derive(Clone, Debug)]
pub struct LedgerConfig {
    /// Bytes a peer may take before it must give back.
    pub grace_bytes: u64,
    /// Extra allowance for a peer with a valid credential, divided by depth.
    pub credential_bonus: u64,
    pub window_days: u32,
    /// Peers whose served ≥ taken (and served at least this much) are Priority.
    pub priority_min_served: u64,
    /// Debt beyond `deny_multiple * allowance` is refused outright.
    pub deny_multiple: f64,
    /// Failed storage proofs / corrupt deliveries tolerated before denial.
    pub max_strikes: u32,
    pub trusted_roots: Vec<PublicKey>,
}

impl Default for LedgerConfig {
    fn default() -> Self {
        LedgerConfig {
            grace_bytes: 2 << 30,
            credential_bonus: 8 << 30,
            window_days: 30,
            priority_min_served: 64 << 20,
            deny_multiple: 4.0,
            max_strikes: 3,
            trusted_roots: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Class {
    Denied,
    Limited,
    Standard,
    Priority,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Account {
    /// day number → (bytes we served to the peer, bytes we got from the peer)
    days: BTreeMap<u64, (u64, u64)>,
    pub challenges_ok: u32,
    pub challenges_failed: u32,
    pub corrupt_deliveries: u32,
    pub credential_depth: Option<u32>,
    pub first_seen_unix: u64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Standing {
    pub class: Class,
    pub served_to_peer: u64,
    pub received_from_peer: u64,
    pub allowance: u64,
    pub debt: i64,
}

pub struct Ledger {
    cfg: LedgerConfig,
    path: Option<PathBuf>,
    accounts: Mutex<HashMap<NodeId, Account>>,
    revoked: Mutex<HashSet<NodeId>>,
    /// Bytes admitted but not yet recorded, per peer. Counted as debt so a
    /// burst of parallel requests cannot all pass the check before any of
    /// them is accounted for.
    pending: Mutex<HashMap<NodeId, u64>>,
}

/// An admission hold on `bytes` of upload; released on drop.
pub struct Reservation<'a> {
    ledger: &'a Ledger,
    peer: NodeId,
    bytes: u64,
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        let mut p = self
            .ledger
            .pending
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(v) = p.get_mut(&self.peer) {
            *v = v.saturating_sub(self.bytes);
            if *v == 0 {
                p.remove(&self.peer);
            }
        }
    }
}

fn day_of(unix: u64) -> u64 {
    unix / DAY
}

impl Ledger {
    pub fn new(cfg: LedgerConfig) -> Self {
        Ledger {
            cfg,
            path: None,
            accounts: Mutex::new(HashMap::new()),
            revoked: Mutex::new(HashSet::new()),
            pending: Mutex::new(HashMap::new()),
        }
    }

    /// A ledger persisted to `path` (JSON, written atomically by `flush`).
    pub fn open(cfg: LedgerConfig, path: PathBuf) -> std::io::Result<Self> {
        let accounts: HashMap<NodeId, Account> = match std::fs::read(&path) {
            Ok(b) => serde_json::from_slice::<Vec<(NodeId, Account)>>(&b)
                .map(|v| v.into_iter().collect())
                .unwrap_or_default(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => HashMap::new(),
            Err(e) => return Err(e),
        };
        Ok(Ledger {
            cfg,
            path: Some(path),
            accounts: Mutex::new(accounts),
            revoked: Mutex::new(HashSet::new()),
            pending: Mutex::new(HashMap::new()),
        })
    }

    pub fn flush(&self) -> std::io::Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let list: Vec<(NodeId, Account)> = self
            .accounts
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        let tmp = path.with_extension("tmp");
        std::fs::write(
            &tmp,
            serde_json::to_vec(&list).map_err(std::io::Error::other)?,
        )?;
        std::fs::rename(tmp, path)
    }

    fn with<R>(&self, id: NodeId, now: u64, f: impl FnOnce(&mut Account) -> R) -> R {
        let mut m = self.accounts.lock().unwrap_or_else(|p| p.into_inner());
        let a = m.entry(id).or_insert_with(|| Account {
            first_seen_unix: now,
            ..Default::default()
        });
        f(a)
    }

    fn prune(&self, a: &mut Account, now: u64) {
        let cutoff = day_of(now).saturating_sub(self.cfg.window_days as u64);
        a.days.retain(|d, _| *d >= cutoff);
    }

    pub fn record_served(&self, peer: NodeId, bytes: u64, now: u64) {
        self.with(peer, now, |a| {
            a.days.entry(day_of(now)).or_default().0 += bytes;
            self.prune(a, now);
        });
    }

    pub fn record_received(&self, peer: NodeId, bytes: u64, now: u64) {
        self.with(peer, now, |a| {
            a.days.entry(day_of(now)).or_default().1 += bytes;
            self.prune(a, now);
        });
    }

    pub fn record_challenge(&self, peer: NodeId, passed: bool, now: u64) {
        self.with(peer, now, |a| {
            if passed {
                a.challenges_ok += 1
            } else {
                a.challenges_failed += 1
            }
        });
    }

    pub fn record_corrupt(&self, peer: NodeId, now: u64) {
        self.with(peer, now, |a| a.corrupt_deliveries += 1);
    }

    pub fn revoke(&self, issuer: NodeId) {
        self.revoked
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(issuer);
    }

    /// Validates and records a peer's credential.
    pub fn present(
        &self,
        peer: NodeId,
        cred: &Credential,
        now: u64,
    ) -> Result<usize, crate::trust::CredentialError> {
        let revoked = self
            .revoked
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let depth = cred.verify(&peer, &self.cfg.trusted_roots, &revoked, now)?;
        self.with(peer, now, |a| a.credential_depth = Some(depth as u32));
        Ok(depth)
    }

    /// Places a hold on `bytes` about to be served to `peer`.
    pub fn reserve(&self, peer: NodeId, bytes: u64) -> Reservation<'_> {
        *self
            .pending
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(peer)
            .or_default() += bytes;
        Reservation {
            ledger: self,
            peer,
            bytes,
        }
    }

    pub fn standing(&self, peer: &NodeId, now: u64) -> Standing {
        let in_flight = self
            .pending
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(peer)
            .copied()
            .unwrap_or(0);
        let m = self.accounts.lock().unwrap_or_else(|p| p.into_inner());
        let default = Account {
            first_seen_unix: now,
            ..Default::default()
        };
        let a = m.get(peer).unwrap_or(&default);
        let cutoff = day_of(now).saturating_sub(self.cfg.window_days as u64);
        let (served, received) = a
            .days
            .iter()
            .filter(|(d, _)| **d >= cutoff)
            .fold((0u64, 0u64), |s, (_, v)| (s.0 + v.0, s.1 + v.1));
        let settled_served = served;
        let served = served + in_flight;
        let allowance = self.cfg.grace_bytes
            + a.credential_depth
                .map_or(0, |d| self.cfg.credential_bonus / d.max(1) as u64);
        let debt = served as i64 - received as i64;
        let strikes = a.challenges_failed + a.corrupt_deliveries;
        let class = if strikes >= self.cfg.max_strikes
            && a.challenges_failed >= a.challenges_ok.max(1)
            || a.corrupt_deliveries >= self.cfg.max_strikes
        {
            Class::Denied
        } else if received >= settled_served && received >= self.cfg.priority_min_served {
            Class::Priority
        } else if debt <= allowance as i64 {
            Class::Standard
        } else if (debt as f64) <= self.cfg.deny_multiple * allowance as f64 {
            Class::Limited
        } else {
            Class::Denied
        };
        Standing {
            class,
            served_to_peer: served,
            received_from_peer: received,
            allowance,
            debt,
        }
    }

    pub fn class_of(&self, peer: &NodeId, now: u64) -> Class {
        self.standing(peer, now).class
    }

    pub fn peers(&self) -> usize {
        self.accounts
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len()
    }
}

/// Upload bandwidth shaping: a global rate, an extra cap for `Limited`
/// peers, and a reduced rate while the local user is running inference so
/// seeding never competes with the weights feeding their own GPU.
pub struct Shaper {
    inner: Mutex<ShaperState>,
}

struct ShaperState {
    base_bps: f64,
    limited_bps: f64,
    inference_fraction: f64,
    inference_active: bool,
    global_free: tokio::time::Instant,
    limited_free: tokio::time::Instant,
}

impl Shaper {
    pub fn new(base_bps: u64, limited_bps: u64, inference_fraction: f64) -> Self {
        let now = tokio::time::Instant::now();
        Shaper {
            inner: Mutex::new(ShaperState {
                base_bps: base_bps.max(1) as f64,
                limited_bps: limited_bps.max(1) as f64,
                inference_fraction: inference_fraction.clamp(0.01, 1.0),
                inference_active: false,
                global_free: now,
                limited_free: now,
            }),
        }
    }

    pub fn unlimited() -> Self {
        Shaper::new(u64::MAX / 4, u64::MAX / 4, 1.0)
    }

    pub fn set_inference_active(&self, active: bool) {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .inference_active = active;
    }

    /// Reserves capacity for `bytes` and returns how long to wait first.
    pub fn reserve(&self, class: Class, bytes: u64) -> Duration {
        let mut s = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let now = tokio::time::Instant::now();
        let rate = if s.inference_active {
            s.base_bps * s.inference_fraction
        } else {
            s.base_bps
        };
        let gstart = s.global_free.max(now);
        s.global_free = gstart + Duration::from_secs_f64(bytes as f64 / rate);
        let mut start = gstart;
        if class == Class::Limited {
            let lstart = s.limited_free.max(now);
            s.limited_free = lstart + Duration::from_secs_f64(bytes as f64 / s.limited_bps);
            start = start.max(lstart);
        }
        start.saturating_duration_since(now)
    }

    pub async fn wait(&self, class: Class, bytes: u64) {
        let d = self.reserve(class, bytes);
        if !d.is_zero() {
            tokio::time::sleep(d).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_net::Identity;

    const NOW: u64 = 100 * DAY;

    fn cfg() -> LedgerConfig {
        LedgerConfig {
            grace_bytes: 1000,
            credential_bonus: 4000,
            window_days: 30,
            priority_min_served: 500,
            deny_multiple: 4.0,
            max_strikes: 3,
            trusted_roots: vec![],
        }
    }
    fn peer(n: u8) -> NodeId {
        NodeId([n; 32])
    }

    #[test]
    fn classes_follow_the_share_ratio() {
        let l = Ledger::new(cfg());
        let p = peer(1);
        assert_eq!(
            l.class_of(&p, NOW),
            Class::Standard,
            "newcomers get their grace allowance"
        );
        l.record_served(p, 900, NOW);
        assert_eq!(l.class_of(&p, NOW), Class::Standard);
        l.record_served(p, 1000, NOW); // debt 1900 > allowance 1000
        assert_eq!(l.class_of(&p, NOW), Class::Limited);
        l.record_served(p, 5000, NOW); // debt 6900 > 4 * 1000
        assert_eq!(l.class_of(&p, NOW), Class::Denied);
        l.record_received(p, 7000, NOW); // they gave back more than they took
        assert_eq!(l.class_of(&p, NOW), Class::Priority);
    }

    #[test]
    fn standing_decays_outside_the_window() {
        let l = Ledger::new(cfg());
        let p = peer(2);
        l.record_served(p, 100_000, NOW - 40 * DAY);
        assert_eq!(l.class_of(&p, NOW), Class::Standard, "old debt is forgiven");
        l.record_received(p, 9999, NOW - 40 * DAY);
        l.record_served(p, 10, NOW);
        assert_eq!(
            l.standing(&p, NOW).received_from_peer,
            0,
            "old credit expires too"
        );
    }

    #[test]
    fn strikes_and_corruption_deny_service() {
        let l = Ledger::new(cfg());
        let p = peer(3);
        for _ in 0..3 {
            l.record_challenge(p, false, NOW);
        }
        assert_eq!(l.class_of(&p, NOW), Class::Denied);
        let q = peer(4);
        l.record_challenge(q, true, NOW);
        l.record_challenge(q, true, NOW);
        l.record_challenge(q, false, NOW);
        assert_ne!(
            l.class_of(&q, NOW),
            Class::Denied,
            "an isolated failure among passes is tolerated"
        );
        let r = peer(5);
        for _ in 0..3 {
            l.record_corrupt(r, NOW);
        }
        assert_eq!(l.class_of(&r, NOW), Class::Denied);
    }

    #[test]
    fn credentials_raise_the_allowance_by_lineage_depth() {
        let root = ws_core::Keypair::generate();
        let mut c = cfg();
        c.trusted_roots = vec![root.public()];
        let l = Ledger::new(c);
        let (a, b) = (Identity::generate().unwrap(), Identity::generate().unwrap());
        let ca = Credential::issue_root(&root, a.id, NOW, 10_000);
        let cb = Credential::delegate(&a, &ca, b.id, NOW, 10_000);
        assert_eq!(l.present(a.id, &ca, NOW + 1), Ok(1));
        assert_eq!(l.present(b.id, &cb, NOW + 1), Ok(2));
        assert_eq!(l.standing(&a.id, NOW).allowance, 1000 + 4000);
        assert_eq!(
            l.standing(&b.id, NOW).allowance,
            1000 + 2000,
            "deeper lineage, smaller bonus"
        );
        assert!(
            l.present(b.id, &ca, NOW + 1).is_err(),
            "stolen credential rejected"
        );
        l.revoke(a.id);
        let c3 = Identity::generate().unwrap();
        let cc = Credential::delegate(&b, &cb, c3.id, NOW, 10_000);
        assert!(l.present(c3.id, &cc, NOW + 1).is_err());
    }

    #[test]
    fn persistence_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ledger.json");
        let l = Ledger::open(cfg(), path.clone()).unwrap();
        l.record_served(peer(9), 1234, NOW);
        l.record_challenge(peer(9), true, NOW);
        l.flush().unwrap();
        let l2 = Ledger::open(cfg(), path).unwrap();
        assert_eq!(l2.standing(&peer(9), NOW).served_to_peer, 1234);
        assert_eq!(l2.peers(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn shaper_spaces_out_uploads_and_throttles_limited_peers() {
        let s = Shaper::new(1_000_000, 100_000, 0.25);
        assert_eq!(s.reserve(Class::Standard, 0), Duration::ZERO);
        // 1 MB at 1 MB/s: first is free, second waits ~1 s
        let first = s.reserve(Class::Standard, 1_000_000);
        let second = s.reserve(Class::Standard, 1_000_000);
        assert_eq!(first, Duration::ZERO);
        assert!((second.as_secs_f64() - 1.0).abs() < 0.01, "{second:?}");
        tokio::time::advance(Duration::from_secs(10)).await;
        // limited peers are held to 100 kB/s
        let l1 = s.reserve(Class::Limited, 100_000);
        let l2 = s.reserve(Class::Limited, 100_000);
        assert_eq!(l1, Duration::ZERO);
        assert!((l2.as_secs_f64() - 1.0).abs() < 0.05, "{l2:?}");
        tokio::time::advance(Duration::from_secs(10)).await;
        // inference active: seeding drops to 25%
        s.set_inference_active(true);
        let _ = s.reserve(Class::Standard, 250_000);
        let slow = s.reserve(Class::Standard, 250_000);
        assert!((slow.as_secs_f64() - 1.0).abs() < 0.05, "{slow:?}");
        let t = std::time::Instant::now();
        Shaper::unlimited().wait(Class::Standard, 1 << 30).await;
        assert!(t.elapsed() < Duration::from_millis(50));
    }
}
