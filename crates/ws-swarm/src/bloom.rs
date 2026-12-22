//! Compact availability summaries. A node that holds thousands of chunks
//! can advertise them as a Bloom filter in a few KiB; a requester tests the
//! summary before spending a round-trip on a peer that almost certainly
//! does not have the chunk. False positives cost one wasted request; there
//! are no false negatives, so a summary never hides a chunk a peer holds.
//! The filter size is chosen from the item count and a target error rate.

use serde::{Deserialize, Serialize};
use ws_core::ObjectId;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Summary {
    bits: Vec<u8>,
    hashes: u8,
    items: u32,
}

const MAX_BITS: usize = 1 << 26; // 8 MiB

impl Summary {
    /// A filter sized for `expected` items at false-positive rate `fpr`.
    pub fn with_capacity(expected: usize, fpr: f64) -> Summary {
        let n = expected.max(1) as f64;
        let fpr = fpr.clamp(1e-9, 0.5);
        let m = (-(n * fpr.ln()) / (std::f64::consts::LN_2.powi(2))).ceil() as usize;
        let m = m.clamp(64, MAX_BITS).next_multiple_of(8);
        let k = ((m as f64 / n) * std::f64::consts::LN_2)
            .round()
            .clamp(1.0, 16.0) as u8;
        Summary {
            bits: vec![0; m / 8],
            hashes: k,
            items: 0,
        }
    }

    pub fn from_ids<'a>(ids: impl ExactSizeIterator<Item = &'a ObjectId>, fpr: f64) -> Summary {
        let mut s = Summary::with_capacity(ids.len(), fpr);
        for id in ids {
            s.insert(id);
        }
        s
    }

    fn positions(&self, id: &ObjectId) -> impl Iterator<Item = usize> + use<> {
        // double hashing from two independent 64-bit words of the (already uniform) id
        let b = id.as_bytes();
        let h1 = u64::from_le_bytes(b[0..8].try_into().expect("8 bytes"));
        let h2 = u64::from_le_bytes(b[8..16].try_into().expect("8 bytes")) | 1;
        let m = (self.bits.len() * 8) as u64;
        (0..self.hashes as u64).map(move |i| (h1.wrapping_add(i.wrapping_mul(h2)) % m) as usize)
    }

    pub fn insert(&mut self, id: &ObjectId) {
        let pos: Vec<usize> = self.positions(id).collect();
        for p in pos {
            self.bits[p / 8] |= 1 << (p % 8);
        }
        self.items += 1;
    }

    pub fn may_contain(&self, id: &ObjectId) -> bool {
        self.positions(id)
            .all(|p| self.bits[p / 8] >> (p % 8) & 1 == 1)
    }

    pub fn len_bytes(&self) -> usize {
        self.bits.len()
    }

    pub fn items(&self) -> u32 {
        self.items
    }

    /// Estimated false-positive rate at the current fill.
    pub fn estimated_fpr(&self) -> f64 {
        let set = self.bits.iter().map(|b| b.count_ones() as f64).sum::<f64>();
        (set / (self.bits.len() * 8) as f64).powi(self.hashes as i32)
    }

    /// Validates a summary received from a peer (never trust the wire).
    pub fn validate(&self) -> bool {
        !self.bits.is_empty() && self.bits.len() <= MAX_BITS / 8 && (1..=16).contains(&self.hashes)
    }

    /// Union of two same-shape summaries (e.g. combining a node's tiers).
    pub fn merge(&mut self, other: &Summary) -> bool {
        if self.bits.len() != other.bits.len() || self.hashes != other.hashes {
            return false;
        }
        for (a, b) in self.bits.iter_mut().zip(&other.bits) {
            *a |= b;
        }
        self.items += other.items;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(range: std::ops::Range<u32>) -> Vec<ObjectId> {
        range.map(|i| ObjectId::of(&i.to_le_bytes())).collect()
    }

    #[test]
    fn there_are_no_false_negatives_and_false_positives_stay_near_the_target() {
        let held = ids(0..5000);
        let s = Summary::from_ids(held.iter(), 0.01);
        assert!(
            held.iter().all(|i| s.may_contain(i)),
            "a held chunk must never be hidden"
        );
        let absent = ids(1_000_000..1_020_000);
        let fp = absent.iter().filter(|i| s.may_contain(i)).count() as f64 / absent.len() as f64;
        assert!(fp < 0.02, "measured false-positive rate {fp}");
        assert!(s.estimated_fpr() < 0.02);
        // ~9.6 bits per item at 1% → ~6 KB for 5000 chunks, versus 160 KB of raw ids
        assert!(s.len_bytes() < 7_000, "{}", s.len_bytes());
        assert_eq!(s.items(), 5000);
    }

    #[test]
    fn tighter_targets_cost_more_space() {
        let a = Summary::with_capacity(10_000, 0.05);
        let b = Summary::with_capacity(10_000, 0.0001);
        assert!(b.len_bytes() > a.len_bytes() * 2);
        let tiny = Summary::with_capacity(0, 0.0);
        assert!(tiny.validate() && tiny.len_bytes() >= 8);
    }

    #[test]
    fn merging_and_wire_validation() {
        let (x, y) = (ids(0..100), ids(100..200));
        let mut a = Summary::with_capacity(200, 0.01);
        let mut b = Summary::with_capacity(200, 0.01);
        x.iter().for_each(|i| a.insert(i));
        y.iter().for_each(|i| b.insert(i));
        assert!(a.merge(&b));
        assert!(x.iter().chain(&y).all(|i| a.may_contain(i)));
        assert!(
            !a.merge(&Summary::with_capacity(5000, 0.01)),
            "different shapes cannot merge"
        );
        let bytes = postcard::to_allocvec(&a).unwrap();
        let back: Summary = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back, a);
        let mut evil = a.clone();
        evil.hashes = 200;
        assert!(!evil.validate());
        let empty = Summary {
            bits: vec![],
            hashes: 3,
            items: 0,
        };
        assert!(!empty.validate());
    }
}
