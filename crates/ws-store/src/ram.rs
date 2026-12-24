//! The L2 tier: a byte-budgeted LRU cache with pinning, and optionally a second budget where evicted entries are kept
//! compressed. Unpacking costs CPU time, so the compressed part pays when what lies below it is slow (a network, a hard
//! disk) and is off unless asked for.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, mpsc};

use bytes::Bytes;
use serde::Serialize;
use ws_compress::{Dtype, compress_tensor, decompress_tensor_limited};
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
    cold: Option<Cold>,
}

/// Evicted entries, compressed on a thread of their own.
struct Cold {
    shared: Arc<ColdShared>,
    /// Bounded: when packing falls behind, further victims are simply dropped.
    victims: mpsc::SyncSender<(ObjectId, Bytes)>,
}

struct ColdShared {
    budget: u64,
    inner: Mutex<ColdInner>,
}

#[derive(Default)]
struct ColdInner {
    /// Packed bytes, original length, age.
    map: HashMap<ObjectId, (Vec<u8>, usize, u64)>,
    lru: BTreeMap<u64, ObjectId>,
    tick: u64,
    stats: ColdStats,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ColdStats {
    pub entries: usize,
    pub bytes: u64,
    /// What the entries would take uncompressed.
    pub unpacked_bytes: u64,
    pub budget: u64,
    pub hits: u64,
    /// Victims that would not shrink enough to be worth keeping.
    pub incompressible: u64,
}

/// Packs `data` if that saves at least a tenth. The byte layout is not known at this level, so a sample decides whether
/// the bytes compress best as plain bytes or as 16- or 32-bit floats.
fn pack(data: &[u8]) -> Option<Vec<u8>> {
    const SAMPLE: usize = 16 << 10;
    let small = |blob: &Vec<u8>, of: usize| blob.len() * 10 <= of * 9;
    let whole = data.len() & !3;
    let head = &data[..whole.min(SAMPLE)];
    let best = [Dtype::Bytes, Dtype::F16, Dtype::Bf16, Dtype::F32]
        .into_iter()
        .filter(|d| data.len().is_multiple_of(d.elem_size()))
        .filter_map(|d| compress_tensor(d, head).ok().map(|b| (d, b)))
        .min_by_key(|(_, b)| b.len())?;
    if !small(&best.1, head.len()) {
        return None;
    }
    compress_tensor(best.0, data)
        .ok()
        .filter(|b| small(b, data.len()))
}

impl Cold {
    fn new(budget: u64) -> Option<Cold> {
        let shared = Arc::new(ColdShared {
            budget,
            inner: Mutex::new(ColdInner::default()),
        });
        let (victims, rx) = mpsc::sync_channel::<(ObjectId, Bytes)>(64);
        let to = shared.clone();
        std::thread::Builder::new()
            .name("ws-cold-ram".into())
            .spawn(move || {
                // ends when the cache, and with it the sender, is dropped
                for (id, data) in rx {
                    let packed = pack(&data);
                    to.keep(id, packed, data.len());
                }
            })
            .ok()?;
        Some(Cold { shared, victims })
    }

    fn take(&self, id: &ObjectId) -> Option<Bytes> {
        let (blob, len) = {
            let mut g = self.shared.lock();
            let (blob, len, tick) = g.map.remove(id)?;
            g.lru.remove(&tick);
            g.stats.bytes -= blob.len() as u64;
            g.stats.unpacked_bytes -= len as u64;
            g.stats.hits += 1;
            (blob, len)
        };
        decompress_tensor_limited(&blob, len)
            .ok()
            .filter(|d| d.len() == len)
            .map(Bytes::from)
    }
}

impl ColdShared {
    fn lock(&self) -> std::sync::MutexGuard<'_, ColdInner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn keep(&self, id: ObjectId, packed: Option<Vec<u8>>, len: usize) {
        let mut g = self.lock();
        let Some(blob) = packed else {
            g.stats.incompressible += 1;
            return;
        };
        if blob.len() as u64 > self.budget || g.map.contains_key(&id) {
            return;
        }
        g.tick += 1;
        let tick = g.tick;
        g.stats.bytes += blob.len() as u64;
        g.stats.unpacked_bytes += len as u64;
        g.map.insert(id, (blob, len, tick));
        g.lru.insert(tick, id);
        while g.stats.bytes > self.budget {
            let Some((_, old)) = g.lru.pop_first() else {
                break;
            };
            if let Some((b, l, _)) = g.map.remove(&old) {
                g.stats.bytes -= b.len() as u64;
                g.stats.unpacked_bytes -= l as u64;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct RamStats {
    pub entries: usize,
    pub bytes: u64,
    pub budget: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// The compressed tier, when there is one.
    pub compressed: Option<ColdStats>,
}

impl RamCache {
    pub fn new(budget: u64) -> Self {
        RamCache {
            budget,
            inner: Mutex::new(Inner::default()),
            cold: None,
        }
    }

    /// A cache that keeps evicted entries compressed in another `compressed` bytes.
    pub fn with_compressed(budget: u64, compressed: u64) -> Self {
        RamCache {
            cold: if compressed > 0 {
                Cold::new(compressed)
            } else {
                None
            },
            ..RamCache::new(budget)
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn get(&self, id: &ObjectId) -> Option<Bytes> {
        if let Some(b) = self.get_plain(id) {
            return Some(b);
        }
        let data = self.cold.as_ref()?.take(id)?;
        self.insert(*id, data.clone());
        Some(data)
    }

    fn get_plain(&self, id: &ObjectId) -> Option<Bytes> {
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
            || self
                .cold
                .as_ref()
                .is_some_and(|c| c.shared.lock().map.contains_key(id))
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
                if let Some(c) = &self.cold {
                    let _ = c.victims.try_send((id, e.data));
                }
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
            compressed: self.cold.as_ref().map(|c| {
                let i = c.shared.lock();
                ColdStats {
                    entries: i.map.len(),
                    budget: c.shared.budget,
                    ..i.stats
                }
            }),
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
    fn evicted_entries_come_back_from_the_compressed_tier_bit_for_bit() {
        let c = RamCache::with_compressed(100_000, 200_000);
        // half-precision weights of one magnitude: the exponent byte repeats, the mantissa byte does not
        let mut s = 1u64;
        let mut weights = |seed: u64| {
            let d: Vec<u8> = (0..40_000)
                .flat_map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(seed | 1);
                    [(s >> 40) as u8, 0x2c | ((s >> 50) & 0x81) as u8]
                })
                .collect();
            (ObjectId::of(&d), Bytes::from(d))
        };
        let mut noise = 7u64;
        let random: Vec<u8> = (0..80_000)
            .map(|_| {
                noise ^= noise << 13;
                noise ^= noise >> 7;
                noise ^= noise << 17;
                (noise >> 30) as u8
            })
            .collect();
        let (a, b) = (weights(3), weights(5));
        let r = (ObjectId::of(&random), Bytes::from(random));
        c.insert(a.0, a.1.clone());
        c.insert(r.0, r.1); // evicts a
        c.insert(b.0, b.1); // evicts r, which does not compress
        let settled = |c: &RamCache| {
            let s = c.stats().compressed.unwrap();
            s.entries == 1 && s.incompressible == 1
        };
        for _ in 0..500 {
            if settled(&c) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let s = c.stats().compressed.unwrap();
        assert!(settled(&c) && s.bytes * 10 < s.unpacked_bytes * 9, "{s:?}");
        assert!(c.contains(&a.0) && !c.contains(&r.0));
        assert_eq!(c.get(&a.0).unwrap(), a.1);
        assert_eq!(c.stats().compressed.unwrap().hits, 1);
        assert!(c.get(&r.0).is_none());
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
