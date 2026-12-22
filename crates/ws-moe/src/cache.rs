//! A byte-budgeted expert cache using GreedyDual-Size-Frequency (GDSF).
//!
//! Priority of an entry is `H = L + freq × cost / bytes`, where `cost` is the
//! time a miss would stall (so slow-tier experts are worth more to keep) and
//! `L` is an inflation clock raised to the priority of each victim, which
//! ages out formerly-hot entries. It is the classic proven policy for
//! variable-size, variable-cost objects. A new entry is *admitted* only if
//! it out-ranks what it would displace, so one-off experts cannot pollute
//! the cache.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};

use serde::Serialize;

use crate::ExpertKey;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Prio(f64);
impl Eq for Prio {}
impl PartialOrd for Prio {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Prio {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

struct Entry<V> {
    value: V,
    bytes: u64,
    freq: f64,
    cost: f64,
    prio: f64,
    /// Last-touch sequence number: breaks priority ties towards recency.
    seq: u64,
    pins: u32,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub admitted: u64,
    pub rejected: u64,
    pub evictions: u64,
    pub used_bytes: u64,
}

impl CacheStats {
    pub fn hit_rate(&self) -> f64 {
        let t = self.hits + self.misses;
        if t == 0 {
            0.0
        } else {
            self.hits as f64 / t as f64
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Insert<V> {
    /// Inserted; lists the entries evicted to make room.
    Admitted(Vec<(ExpertKey, V)>),
    /// Not worth displacing what is cached (or cannot fit at all).
    Rejected(V),
    AlreadyPresent,
}

pub struct ExpertCache<V> {
    budget: u64,
    used: u64,
    inflation: f64,
    map: HashMap<ExpertKey, Entry<V>>,
    order: BTreeSet<(Prio, u64, ExpertKey)>,
    stats: CacheStats,
    seq: u64,
    ops_since_aging: usize,
}

impl<V> ExpertCache<V> {
    pub fn new(budget: u64) -> Self {
        ExpertCache {
            budget,
            used: 0,
            inflation: 0.0,
            map: HashMap::new(),
            order: BTreeSet::new(),
            stats: CacheStats::default(),
            seq: 0,
            ops_since_aging: 0,
        }
    }

    pub fn contains(&self, k: &ExpertKey) -> bool {
        self.map.contains_key(k)
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
    pub fn used_bytes(&self) -> u64 {
        self.used
    }
    pub fn budget(&self) -> u64 {
        self.budget
    }
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            used_bytes: self.used,
            ..self.stats
        }
    }

    fn reprioritise(&mut self, k: ExpertKey, freq: f64) {
        self.seq += 1;
        let Some(e) = self.map.get_mut(&k) else {
            return;
        };
        self.order.remove(&(Prio(e.prio), e.seq, k));
        e.freq = freq;
        e.seq = self.seq;
        e.prio = self.inflation + e.freq * e.cost / e.bytes.max(1) as f64;
        self.order.insert((Prio(e.prio), e.seq, k));
    }

    /// Frequencies are halved periodically so an entry that was hot long
    /// ago cannot hold its place against current demand (as in TinyLFU).
    fn maybe_age(&mut self) {
        self.ops_since_aging += 1;
        if self.ops_since_aging < (self.map.len() * 4).max(64) {
            return;
        }
        self.ops_since_aging = 0;
        let keys: Vec<ExpertKey> = self.map.keys().copied().collect();
        for k in keys {
            let f = (self.map[&k].freq * 0.5).max(1.0);
            let (prio, seq) = (self.map[&k].prio, self.map[&k].seq);
            self.order.remove(&(Prio(prio), seq, k));
            let e = self.map.get_mut(&k).expect("key present");
            e.freq = f;
            e.prio = self.inflation + e.freq * e.cost / e.bytes.max(1) as f64;
            self.order.insert((Prio(e.prio), e.seq, k));
        }
    }

    /// A hit refreshes the entry's frequency and priority.
    pub fn get(&mut self, k: &ExpertKey) -> Option<&V> {
        if let Some(f) = self.map.get(k).map(|e| e.freq + 1.0) {
            self.stats.hits += 1;
            self.reprioritise(*k, f);
            return self.map.get(k).map(|e| &e.value);
        }
        self.stats.misses += 1;
        None
    }

    pub fn peek(&self, k: &ExpertKey) -> Option<&V> {
        self.map.get(k).map(|e| &e.value)
    }

    /// Inserts `value` of `bytes`, whose miss would cost `cost` seconds.
    /// `freq_hint` seeds the frequency (e.g. a predictor's confidence).
    pub fn insert(
        &mut self,
        k: ExpertKey,
        value: V,
        bytes: u64,
        cost: f64,
        freq_hint: f64,
    ) -> Insert<V> {
        self.maybe_age();
        if self.map.contains_key(&k) {
            return Insert::AlreadyPresent;
        }
        if bytes > self.budget {
            self.stats.rejected += 1;
            return Insert::Rejected(value);
        }
        let freq = freq_hint.max(1.0);
        let prio = self.inflation + freq * cost / bytes.max(1) as f64;
        // choose victims first; commit only if the newcomer wins
        let mut victims = Vec::new();
        let mut freed = 0u64;
        if self.used + bytes > self.budget {
            for (p, _, vk) in &self.order {
                if self.map[vk].pins > 0 {
                    continue;
                }
                if p.0 > prio {
                    break; // everything left strictly outranks the newcomer
                }
                victims.push((*vk, p.0));
                freed += self.map[vk].bytes;
                if self.used - freed + bytes <= self.budget {
                    break;
                }
            }
            if self.used - freed + bytes > self.budget {
                self.stats.rejected += 1;
                return Insert::Rejected(value);
            }
        }
        let mut evicted = Vec::new();
        for (vk, vp) in victims {
            let e = self.map.remove(&vk).expect("victim present");
            self.order.remove(&(Prio(e.prio), e.seq, vk));
            self.used -= e.bytes;
            self.inflation = self.inflation.max(vp);
            self.stats.evictions += 1;
            evicted.push((vk, e.value));
        }
        // inflation may have risen: recompute the newcomer's priority
        let prio = self.inflation + freq * cost / bytes.max(1) as f64;
        self.used += bytes;
        self.seq += 1;
        self.order.insert((Prio(prio), self.seq, k));
        self.map.insert(
            k,
            Entry {
                value,
                bytes,
                freq,
                cost,
                prio,
                seq: self.seq,
                pins: 0,
            },
        );
        self.stats.admitted += 1;
        Insert::Admitted(evicted)
    }

    /// Pinned entries are never evicted (an expert in use by a kernel).
    pub fn pin(&mut self, k: &ExpertKey) -> bool {
        match self.map.get_mut(k) {
            Some(e) => {
                e.pins += 1;
                true
            }
            None => false,
        }
    }

    pub fn unpin(&mut self, k: &ExpertKey) {
        if let Some(e) = self.map.get_mut(k) {
            e.pins = e.pins.saturating_sub(1);
        }
    }

    pub fn remove(&mut self, k: &ExpertKey) -> Option<V> {
        let e = self.map.remove(k)?;
        self.order.remove(&(Prio(e.prio), e.seq, *k));
        self.used -= e.bytes;
        Some(e.value)
    }

    pub fn keys(&self) -> impl Iterator<Item = &ExpertKey> {
        self.map.keys()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(l: usize, e: usize) -> ExpertKey {
        ExpertKey::new(l, e)
    }

    #[test]
    fn respects_the_byte_budget_and_evicts_the_cheapest_to_lose() {
        let mut c: ExpertCache<u32> = ExpertCache::new(300);
        assert!(matches!(c.insert(k(0, 0), 0, 100, 1.0, 1.0), Insert::Admitted(v) if v.is_empty()));
        c.insert(k(0, 1), 1, 100, 1.0, 1.0);
        c.insert(k(0, 2), 2, 100, 1.0, 1.0);
        for _ in 0..5 {
            c.get(&k(0, 0));
            c.get(&k(0, 2));
        }
        // a high-value newcomer displaces the lone cold entry (0,1)
        match c.insert(k(0, 3), 3, 100, 5.0, 3.0) {
            Insert::Admitted(ev) => {
                assert_eq!(ev.iter().map(|e| e.0).collect::<Vec<_>>(), vec![k(0, 1)])
            }
            other => panic!("{other:?}"),
        }
        assert!(c.used_bytes() <= 300);
        assert!(c.contains(&k(0, 0)) && c.contains(&k(0, 2)) && c.contains(&k(0, 3)));
    }

    #[test]
    fn low_value_newcomers_are_rejected_not_admitted() {
        let mut c: ExpertCache<()> = ExpertCache::new(200);
        c.insert(k(0, 0), (), 100, 10.0, 5.0);
        c.insert(k(0, 1), (), 100, 10.0, 5.0);
        let before = c.stats();
        assert!(matches!(
            c.insert(k(1, 0), (), 100, 0.01, 1.0),
            Insert::Rejected(())
        ));
        assert_eq!(c.stats().rejected, before.rejected + 1);
        assert!(
            c.contains(&k(0, 0)) && c.contains(&k(0, 1)),
            "rejection must not evict anything"
        );
        assert!(matches!(
            c.insert(k(0, 0), (), 100, 1.0, 1.0),
            Insert::AlreadyPresent
        ));
        assert!(
            matches!(c.insert(k(9, 9), (), 1000, 1.0, 1.0), Insert::Rejected(())),
            "bigger than the whole cache"
        );
    }

    #[test]
    fn pinned_entries_survive_and_unpin_releases_them() {
        let mut c: ExpertCache<()> = ExpertCache::new(200);
        c.insert(k(0, 0), (), 100, 0.1, 1.0);
        c.insert(k(0, 1), (), 100, 5.0, 4.0);
        assert!(c.pin(&k(0, 0)));
        assert!(!c.pin(&k(5, 5)));
        // (0,0) is the obvious victim but is pinned, and (0,1) outranks the newcomer
        assert!(matches!(
            c.insert(k(1, 0), (), 100, 1.0, 1.0),
            Insert::Rejected(())
        ));
        assert!(c.contains(&k(0, 0)));
        c.unpin(&k(0, 0));
        assert!(matches!(
            c.insert(k(1, 0), (), 100, 1.0, 1.0),
            Insert::Admitted(_)
        ));
        assert!(!c.contains(&k(0, 0)));
    }

    #[test]
    fn inflation_ages_out_formerly_hot_entries() {
        let mut c: ExpertCache<()> = ExpertCache::new(100);
        c.insert(k(0, 0), (), 100, 1.0, 1.0);
        for _ in 0..20 {
            c.get(&k(0, 0)); // very hot… in the past
        }
        // a long stream of new, equally-sized experts with rising inflation
        // must eventually be able to displace it
        let mut displaced = false;
        for i in 1..2000usize {
            c.insert(k(1, i), (), 100, 1.0, 1.0);
            if !c.contains(&k(0, 0)) {
                displaced = true;
                break;
            }
            c.get(&k(1, i)); // keep the newcomer warm so inflation climbs
        }
        assert!(displaced, "stale hot entries must age out");
    }

    #[test]
    fn remove_and_stats_are_consistent() {
        let mut c: ExpertCache<u8> = ExpertCache::new(500);
        c.insert(k(0, 0), 7, 100, 1.0, 1.0);
        assert_eq!(c.peek(&k(0, 0)), Some(&7));
        assert_eq!(c.get(&k(0, 0)), Some(&7));
        assert!(c.get(&k(0, 1)).is_none());
        assert_eq!(c.remove(&k(0, 0)), Some(7));
        assert_eq!(c.used_bytes(), 0);
        let s = c.stats();
        assert_eq!((s.hits, s.misses, s.admitted), (1, 1, 1));
        assert_eq!(s.hit_rate(), 0.5);
        assert!(c.is_empty());
    }
}
