//! The L2 tier: a byte-budgeted LRU cache with pinning.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use bytes::Bytes;
use serde::Serialize;
use ws_core::ObjectId;

struct Entry {
    data: Bytes,
    tick: u64,
    pins: u32,
}

#[derive(Default)]
struct Inner {
    map: HashMap<ObjectId, Entry>,
    lru: BTreeMap<u64, ObjectId>,
    bytes: u64,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

pub struct RamCache {
    budget: u64,
    inner: Mutex<Inner>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct RamStats {
    pub entries: usize,
    pub bytes: u64,
    pub budget: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl RamCache {
    pub fn new(budget: u64) -> Self {
        RamCache {
            budget,
            inner: Mutex::new(Inner::default()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn get(&self, id: &ObjectId) -> Option<Bytes> {
        let mut g = self.lock();
        g.tick += 1;
        let tick = g.tick;
        let Some(e) = g.map.get_mut(id) else {
            g.misses += 1;
            return None;
        };
        let old = std::mem::replace(&mut e.tick, tick);
        let data = e.data.clone();
        g.lru.remove(&old);
        g.lru.insert(tick, *id);
        g.hits += 1;
        Some(data)
    }

    pub fn contains(&self, id: &ObjectId) -> bool {
        self.lock().map.contains_key(id)
    }

    pub fn insert(&self, id: ObjectId, data: Bytes) {
        let mut g = self.lock();
        g.tick += 1;
        let tick = g.tick;
        if let Some(e) = g.map.get_mut(&id) {
            let old = std::mem::replace(&mut e.tick, tick);
            g.lru.remove(&old);
            g.lru.insert(tick, id);
            return;
        }
        if data.len() as u64 > self.budget {
            return; // can never fit; do not flush the cache for it
        }
        g.bytes += data.len() as u64;
        g.map.insert(
            id,
            Entry {
                data,
                tick,
                pins: 0,
            },
        );
        g.lru.insert(tick, id);
        self.evict(&mut g);
    }

    fn evict(&self, g: &mut Inner) {
        if g.bytes <= self.budget {
            return;
        }
        let victims: Vec<(u64, ObjectId)> = g.lru.iter().map(|(t, i)| (*t, *i)).collect();
        for (tick, id) in victims {
            if g.bytes <= self.budget {
                break;
            }
            if g.map.get(&id).is_some_and(|e| e.pins > 0) {
                continue;
            }
            if let Some(e) = g.map.remove(&id) {
                g.bytes -= e.data.len() as u64;
                g.evictions += 1;
            }
            g.lru.remove(&tick);
        }
    }

    /// Pins an entry (returns false when it is not resident). Pinned entries
    /// are never evicted and may therefore exceed the budget.
    pub fn pin(&self, id: &ObjectId) -> bool {
        match self.lock().map.get_mut(id) {
            Some(e) => {
                e.pins += 1;
                true
            }
            None => false,
        }
    }

    pub fn unpin(&self, id: &ObjectId) {
        let mut g = self.lock();
        if let Some(e) = g.map.get_mut(id) {
            e.pins = e.pins.saturating_sub(1);
        }
        self.evict(&mut g);
    }

    pub fn stats(&self) -> RamStats {
        let g = self.lock();
        RamStats {
            entries: g.map.len(),
            bytes: g.bytes,
            budget: self.budget,
            hits: g.hits,
            misses: g.misses,
            evictions: g.evictions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obj(n: u8, len: usize) -> (ObjectId, Bytes) {
        let d = vec![n; len];
        (ObjectId::of(&d), Bytes::from(d))
    }

    #[test]
    fn lru_evicts_oldest() {
        let c = RamCache::new(250);
        let (a, ad) = obj(1, 100);
        let (b, bd) = obj(2, 100);
        let (d, dd) = obj(3, 100);
        c.insert(a, ad);
        c.insert(b, bd);
        assert!(c.get(&a).is_some()); // a becomes most recent
        c.insert(d, dd); // evicts b
        assert!(c.contains(&a) && c.contains(&d) && !c.contains(&b));
        assert!(c.stats().bytes <= 250);
        assert_eq!(c.stats().evictions, 1);
    }

    #[test]
    fn pinned_entries_survive() {
        let c = RamCache::new(150);
        let (a, ad) = obj(1, 100);
        let (b, bd) = obj(2, 100);
        c.insert(a, ad);
        assert!(c.pin(&a));
        c.insert(b, bd);
        assert!(c.contains(&a));
        assert!(
            !c.contains(&b),
            "unpinned newcomer is the only evictable entry"
        );
        c.unpin(&a);
        let (e, ed) = obj(5, 100);
        c.insert(e, ed);
        assert!(!c.contains(&a));
    }

    #[test]
    fn oversized_entry_is_not_cached_and_does_not_flush() {
        let c = RamCache::new(100);
        let (a, ad) = obj(1, 60);
        c.insert(a, ad);
        let (big, bigd) = obj(9, 500);
        c.insert(big, bigd);
        assert!(c.contains(&a));
        assert!(!c.contains(&big));
    }
}
