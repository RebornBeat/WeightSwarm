//! A tiered prefix cache with prefix-aware eviction.
//!
//! Blocks form a forest (each block's parent is the previous block of the
//! same prefix). Evicting a *middle* block would strand its descendants, so
//! only **leaves** are eviction candidates; among leaves the one least worth
//! keeping (few hits, long idle) goes first. Evicted blocks from a fast tier
//! are demoted to the next tier with room before being dropped.

use std::collections::HashMap;

use crate::blocks::{BlockHash, chain_hashes};
use crate::scope::CacheScope;

#[derive(Clone, Debug)]
pub struct TierSpec {
    pub name: String,
    pub capacity_bytes: u64,
}

struct Block<H> {
    parent: Option<BlockHash>,
    depth: u32,
    children: u32,
    tier: usize,
    bytes: u64,
    handle: H,
    leases: u32,
    hits: u64,
    last_used: u64,
    /// Expected chance this prefix is revisited (agent loops), 0..1.
    revisit: f64,
}

pub struct PrefixCache<H> {
    block_size: usize,
    tiers: Vec<TierSpec>,
    used: Vec<u64>,
    blocks: HashMap<BlockHash, Block<H>>,
    clock: u64,
    stats: Stats,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub lookups: u64,
    pub hit_tokens: u64,
    pub queried_tokens: u64,
    pub inserted_blocks: u64,
    pub demotions: u64,
    pub drops: u64,
}

/// Blocks that may be reused, with where each currently lives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Match {
    pub hashes: Vec<BlockHash>,
    /// Tokens covered (`hashes.len() * block_size`).
    pub tokens: usize,
    /// Tier index of each matched block (0 = fastest).
    pub tiers: Vec<usize>,
}

/// Pins matched blocks while a request uses them; release when done.
#[derive(Debug)]
pub struct Lease {
    hashes: Vec<BlockHash>,
}

impl<H: Clone> PrefixCache<H> {
    pub fn new(block_size: usize, tiers: Vec<TierSpec>) -> Self {
        assert!(!tiers.is_empty() && block_size > 0);
        PrefixCache {
            block_size,
            used: vec![0; tiers.len()],
            tiers,
            blocks: HashMap::new(),
            clock: 0,
            stats: Stats::default(),
        }
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }
    pub fn len(&self) -> usize {
        self.blocks.len()
    }
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
    pub fn used_bytes(&self, tier: usize) -> u64 {
        self.used[tier]
    }

    /// Longest cached prefix of `tokens`.
    pub fn lookup(&mut self, scope: &CacheScope, tokens: &[u32]) -> Match {
        self.clock += 1;
        self.stats.lookups += 1;
        self.stats.queried_tokens += tokens.len() as u64;
        let mut hashes = Vec::new();
        let mut tiers = Vec::new();
        for h in chain_hashes(scope, tokens, self.block_size) {
            let Some(b) = self.blocks.get_mut(&h) else {
                break;
            };
            b.hits += 1;
            b.last_used = self.clock;
            hashes.push(h);
            tiers.push(b.tier);
        }
        let covered = hashes.len() * self.block_size;
        self.stats.hit_tokens += covered as u64;
        Match {
            tokens: covered,
            hashes,
            tiers,
        }
    }

    /// Every block's handle with the tier it belongs in, so that the owner of the data can move it there.
    pub fn placement(&self) -> impl Iterator<Item = (&H, usize)> {
        self.blocks.values().map(|b| (&b.handle, b.tier))
    }

    pub fn get(&self, h: &BlockHash) -> Option<&H> {
        self.blocks.get(h).map(|b| &b.handle)
    }

    /// Handles for a match, in prefix order.
    pub fn handles(&self, m: &Match) -> Vec<H> {
        m.hashes
            .iter()
            .filter_map(|h| self.blocks.get(h).map(|b| b.handle.clone()))
            .collect()
    }

    /// Protects the matched blocks from eviction until released.
    pub fn lease(&mut self, m: &Match) -> Lease {
        for h in &m.hashes {
            if let Some(b) = self.blocks.get_mut(h) {
                b.leases += 1;
            }
        }
        Lease {
            hashes: m.hashes.clone(),
        }
    }

    pub fn release(&mut self, lease: Lease) {
        for h in lease.hashes {
            if let Some(b) = self.blocks.get_mut(&h) {
                b.leases = b.leases.saturating_sub(1);
            }
        }
    }

    /// Adds the blocks of `tokens` beyond the already-cached prefix.
    /// `make(i)` yields the handle and size of block `i` (only called for
    /// new blocks). Returns how many blocks were added; stops early if the
    /// fastest tier cannot be made to fit.
    pub fn insert(
        &mut self,
        scope: &CacheScope,
        tokens: &[u32],
        mut make: impl FnMut(usize) -> (H, u64),
    ) -> usize {
        self.clock += 1;
        let hashes = chain_hashes(scope, tokens, self.block_size);
        let mut added = 0;
        let mut parent: Option<BlockHash> = None;
        // The chain being built is protected while it is built: otherwise the
        // block just inserted (a leaf with no hits yet) is the cheapest
        // victim and would be evicted to make room for its own child.
        let mut protected: Vec<BlockHash> = Vec::new();
        for (i, h) in hashes.iter().enumerate() {
            if let Some(b) = self.blocks.get_mut(h) {
                b.last_used = self.clock;
                b.leases += 1;
                protected.push(*h);
                parent = Some(*h);
                continue;
            }
            let (handle, bytes) = make(i);
            if !self.make_room(0, bytes) {
                break;
            }
            self.used[0] += bytes;
            let depth = match parent.and_then(|p| self.blocks.get_mut(&p)) {
                Some(p) => {
                    p.children += 1;
                    p.depth + 1
                }
                None => 0,
            };
            self.blocks.insert(
                *h,
                Block {
                    parent,
                    depth,
                    children: 0,
                    tier: 0,
                    bytes,
                    handle,
                    leases: 1,
                    hits: 0,
                    last_used: self.clock,
                    revisit: 0.0,
                },
            );
            protected.push(*h);
            self.stats.inserted_blocks += 1;
            parent = Some(*h);
            added += 1;
        }
        for h in protected {
            if let Some(b) = self.blocks.get_mut(&h) {
                b.leases -= 1;
            }
        }
        added
    }

    /// Marks a prefix as likely to be reused soon (e.g. an agent loop's
    /// shared system prompt), making its blocks costlier to evict.
    pub fn hint_revisit(&mut self, scope: &CacheScope, tokens: &[u32], probability: f64) {
        for h in chain_hashes(scope, tokens, self.block_size) {
            if let Some(b) = self.blocks.get_mut(&h) {
                b.revisit = probability.clamp(0.0, 1.0);
            }
        }
    }

    /// Drops block `from_block` of this prefix and everything after it (the
    /// prompt was edited from there on).
    pub fn invalidate_from(
        &mut self,
        scope: &CacheScope,
        tokens: &[u32],
        from_block: usize,
    ) -> usize {
        let hs = chain_hashes(scope, tokens, self.block_size);
        let mut removed = 0;
        if let Some(first) = hs.get(from_block) {
            removed += self.remove_subtree(first);
        }
        removed
    }

    fn remove_subtree(&mut self, root: &BlockHash) -> usize {
        // depth-first over children (found by scanning parents: caches are
        // small enough in block count that this stays cheap)
        let mut stack = vec![*root];
        let mut victims = Vec::new();
        while let Some(h) = stack.pop() {
            victims.push(h);
            stack.extend(
                self.blocks
                    .iter()
                    .filter(|(_, b)| b.parent == Some(h))
                    .map(|(k, _)| *k),
            );
        }
        let mut n = 0;
        for h in victims.into_iter().rev() {
            if self.blocks.get(&h).is_some_and(|b| b.leases > 0) {
                continue; // in use: leave it, and therefore its ancestors
            }
            if self.remove_block(&h) {
                n += 1;
            }
        }
        n
    }

    fn remove_block(&mut self, h: &BlockHash) -> bool {
        let Some(b) = self.blocks.get(h) else {
            return false;
        };
        if b.children > 0 {
            return false;
        }
        let b = self.blocks.remove(h).expect("present");
        self.used[b.tier] -= b.bytes;
        if let Some(p) = b.parent.and_then(|p| self.blocks.get_mut(&p)) {
            p.children -= 1;
        }
        true
    }

    fn keep_score(&self, b: &Block<H>) -> f64 {
        let age = (self.clock - b.last_used) as f64;
        (1.0 + b.hits as f64 + 4.0 * b.revisit) / (1.0 + age / 8.0)
    }

    /// Frees at least `bytes` in `tier`, demoting or dropping leaf blocks.
    fn make_room(&mut self, tier: usize, bytes: u64) -> bool {
        if bytes > self.tiers[tier].capacity_bytes {
            return false;
        }
        let has_slower = tier + 1 < self.tiers.len();
        while self.used[tier] + bytes > self.tiers[tier].capacity_bytes {
            // Demotion keeps the data (and every descendant stays reachable),
            // so any idle block may move down; dropping must take a leaf so
            // no descendant is stranded. Deeper blocks go first on ties.
            let victim = self
                .blocks
                .iter()
                .filter(|(_, b)| b.tier == tier && b.leases == 0 && (has_slower || b.children == 0))
                .min_by(|a, b| {
                    self.keep_score(a.1)
                        .total_cmp(&self.keep_score(b.1))
                        .then(b.1.depth.cmp(&a.1.depth))
                        .then(a.0.cmp(b.0))
                })
                .map(|(h, _)| *h);
            let Some(h) = victim else { return false };
            let (vb, can_demote) = {
                let b = &self.blocks[&h];
                (b.bytes, has_slower)
            };
            if can_demote && self.make_room(tier + 1, vb) {
                let b = self.blocks.get_mut(&h).expect("victim present");
                b.tier = tier + 1;
                self.used[tier] -= vb;
                self.used[tier + 1] += vb;
                self.stats.demotions += 1;
            } else if self.remove_block(&h) {
                self.stats.drops += 1;
            } else {
                return false;
            }
        }
        true
    }

    /// Moves a matched block to the fastest tier (after the runtime has
    /// reloaded its data), making room by demoting colder leaves.
    pub fn promote(&mut self, h: &BlockHash) -> bool {
        let Some(b) = self.blocks.get(h) else {
            return false;
        };
        if b.tier == 0 {
            return true;
        }
        let (bytes, from) = (b.bytes, b.tier);
        // never evict the block we are promoting while making room
        self.blocks.get_mut(h).expect("present").leases += 1;
        let ok = self.make_room(0, bytes);
        let b = self.blocks.get_mut(h).expect("present");
        b.leases -= 1;
        if !ok {
            return false;
        }
        b.tier = 0;
        self.used[from] -= bytes;
        self.used[0] += bytes;
        true
    }

    pub fn hit_rate(&self) -> f64 {
        if self.stats.queried_tokens == 0 {
            0.0
        } else {
            self.stats.hit_tokens as f64 / self.stats.queried_tokens as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_core::ObjectId;

    const BS: usize = 16;

    fn scope(salt: u8) -> CacheScope {
        CacheScope {
            model: ObjectId::of(b"m"),
            tokenizer: ObjectId::of(b"t"),
            adapter: None,
            positional: "rope".into(),
            template: "chatml".into(),
            kv_format: "f16".into(),
            security_salt: [salt; 16],
        }
    }

    fn cache(gpu_blocks: u64, ram_blocks: u64) -> PrefixCache<u32> {
        PrefixCache::new(
            BS,
            vec![
                TierSpec {
                    name: "gpu".into(),
                    capacity_bytes: gpu_blocks * 100,
                },
                TierSpec {
                    name: "ram".into(),
                    capacity_bytes: ram_blocks * 100,
                },
            ],
        )
    }

    fn toks(prefix: u32, blocks: usize) -> Vec<u32> {
        (0..blocks * BS)
            .map(|i| prefix * 100_000 + i as u32)
            .collect()
    }

    fn fill(c: &mut PrefixCache<u32>, s: &CacheScope, t: &[u32]) -> usize {
        c.insert(s, t, |i| (i as u32, 100))
    }

    #[test]
    fn longest_prefix_is_reused_across_requests() {
        let mut c = cache(32, 0);
        let s = scope(0);
        let system = toks(1, 4);
        let mut a = system.clone();
        a.extend(toks(2, 3));
        assert_eq!(fill(&mut c, &s, &a), 7);
        // a new request sharing only the system prompt
        let mut b = system.clone();
        b.extend(toks(3, 2));
        let m = c.lookup(&s, &b);
        assert_eq!(m.tokens, 4 * BS);
        assert_eq!(m.tiers, vec![0; 4]);
        assert_eq!(c.handles(&m), vec![0, 1, 2, 3]);
        assert_eq!(fill(&mut c, &s, &b), 2, "only the new suffix is stored");
        // an identical repeat hits everything
        assert_eq!(c.lookup(&s, &a).tokens, 7 * BS);
        assert!(c.hit_rate() > 0.5);
    }

    #[test]
    fn contexts_never_leak_across_scopes() {
        let mut c = cache(32, 0);
        let alice = scope(1);
        let bob = scope(2);
        let t = toks(1, 5);
        fill(&mut c, &alice, &t);
        assert_eq!(c.lookup(&alice, &t).tokens, 5 * BS);
        assert_eq!(
            c.lookup(&bob, &t).tokens,
            0,
            "a different security salt shares nothing"
        );
        let other_model = CacheScope {
            model: ObjectId::of(b"other"),
            ..alice.clone()
        };
        assert_eq!(c.lookup(&other_model, &t).tokens, 0);
    }

    #[test]
    fn eviction_takes_leaves_so_prefixes_stay_usable() {
        let mut c = cache(6, 0);
        let s = scope(0);
        let hot = toks(1, 3);
        fill(&mut c, &s, &hot);
        for _ in 0..5 {
            c.lookup(&s, &hot); // make it hot
        }
        // a stream of one-off 3-block prompts overflows the 6-block tier
        for p in 10..30 {
            fill(&mut c, &s, &toks(p, 3));
        }
        let m = c.lookup(&s, &hot);
        assert_eq!(m.tokens, 3 * BS, "the hot prefix survived");
        // the survivors of the one-off prompts are *prefixes* (never orphaned
        // tails): any cached block's ancestors are all cached
        for p in 10..30 {
            let hs = chain_hashes(&s, &toks(p, 3), BS);
            let present: Vec<bool> = hs.iter().map(|h| c.blocks.contains_key(h)).collect();
            assert!(
                present.windows(2).all(|w| w[0] || !w[1]),
                "orphaned descendant for prompt {p}: {present:?}"
            );
        }
        assert!(c.used_bytes(0) <= 600);
    }

    #[test]
    fn evicted_blocks_are_demoted_then_promoted_back_on_reuse() {
        let mut c = cache(3, 8);
        let s = scope(0);
        let a = toks(1, 3);
        fill(&mut c, &s, &a);
        fill(&mut c, &s, &toks(2, 3)); // pushes `a` out of the fast tier
        assert!(c.stats().demotions >= 3);
        let m = c.lookup(&s, &a);
        assert_eq!(m.tokens, 3 * BS, "demoted, not lost");
        assert!(m.tiers.iter().all(|t| *t == 1), "{:?}", m.tiers);
        // the runtime reloads each block, then promotes it
        for h in &m.hashes {
            assert!(c.promote(h));
        }
        let m = c.lookup(&s, &a);
        assert_eq!(m.tiers, vec![0, 0, 0]);
        assert!(c.used_bytes(0) <= 300 && c.used_bytes(1) <= 800);
    }

    #[test]
    fn leased_blocks_are_not_evicted_while_in_use() {
        let mut c = cache(3, 0);
        let s = scope(0);
        let a = toks(1, 3);
        fill(&mut c, &s, &a);
        let m = c.lookup(&s, &a);
        let lease = c.lease(&m);
        assert_eq!(
            fill(&mut c, &s, &toks(2, 3)),
            0,
            "nothing can be evicted, so nothing new fits"
        );
        assert_eq!(c.lookup(&s, &a).tokens, 3 * BS);
        c.release(lease);
        assert_eq!(fill(&mut c, &s, &toks(2, 3)), 3);
        assert_eq!(
            c.lookup(&s, &a).tokens,
            0,
            "released blocks become evictable"
        );
    }

    #[test]
    fn revisit_hints_protect_agent_prefixes() {
        let mut c = cache(6, 0);
        let s = scope(0);
        let sys = toks(1, 3);
        fill(&mut c, &s, &sys);
        c.hint_revisit(&s, &sys, 1.0);
        for p in 10..14 {
            fill(&mut c, &s, &toks(p, 3));
        }
        assert_eq!(c.lookup(&s, &sys).tokens, 3 * BS);
    }

    #[test]
    fn invalidation_drops_a_block_and_everything_after_it() {
        let mut c = cache(32, 0);
        let s = scope(0);
        let t = toks(1, 6);
        fill(&mut c, &s, &t);
        assert_eq!(c.invalidate_from(&s, &t, 3), 3);
        assert_eq!(c.lookup(&s, &t).tokens, 3 * BS);
        assert_eq!(c.invalidate_from(&s, &t, 0), 3);
        assert!(c.is_empty());
        assert_eq!(c.invalidate_from(&s, &t, 9), 0);
        assert_eq!(c.used_bytes(0), 0);
    }

    #[test]
    fn oversized_blocks_and_tiny_inputs_are_handled() {
        let mut c = cache(1, 0);
        let s = scope(0);
        assert_eq!(
            c.insert(&s, &toks(1, 2), |_| (0, 10_000)),
            0,
            "a block larger than the tier cannot be stored"
        );
        assert_eq!(c.lookup(&s, &[1, 2, 3]).tokens, 0);
        assert_eq!(c.insert(&s, &[1, 2, 3], |_| (0, 1)), 0);
        assert!(c.is_empty());
    }
}
