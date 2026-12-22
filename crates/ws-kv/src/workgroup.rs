//! KV residency across a private workgroup (a few machines on one LAN that
//! trust each other). Each member advertises the chained block hashes it
//! holds; a member about to prefill a long prompt asks the directory which
//! peer already holds the longest matching prefix and whether pulling those
//! blocks over the LAN beats recomputing them. Chained hashes embed the
//! whole [`CacheScope`](crate::CacheScope), so a match implies identical
//! model, adapter and salt — nothing is shared across scopes.
//!
//! This is *not* the public swarm: the directory is built from explicit
//! advertisements by named peers and entries expire.

use crate::blocks::BlockHash;
use std::collections::HashMap;
use std::time::{Duration, Instant};

pub type PeerName = String;

pub struct Directory {
    ttl: Duration,
    holders: HashMap<BlockHash, HashMap<PeerName, Instant>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub peer: PeerName,
    /// Leading blocks of the chain the peer holds contiguously.
    pub blocks: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Costs {
    pub block_tokens: usize,
    /// Bytes of KV per token (all layers, K and V, at the stored precision).
    pub kv_bytes_per_token: u64,
    pub link_bytes_per_s: f64,
    pub link_rtt_s: f64,
    /// Local prefill speed.
    pub prefill_tokens_per_s: f64,
}

impl Directory {
    pub fn new(ttl: Duration) -> Self {
        Directory {
            ttl,
            holders: HashMap::new(),
        }
    }

    /// Records (or refreshes) the blocks `peer` currently holds.
    pub fn advertise(&mut self, peer: &str, hashes: &[BlockHash]) {
        let now = Instant::now();
        for h in hashes {
            self.holders
                .entry(*h)
                .or_default()
                .insert(peer.to_string(), now);
        }
    }

    /// A peer announces it dropped everything (left the group or restarted).
    pub fn forget_peer(&mut self, peer: &str) {
        self.holders.retain(|_, m| {
            m.remove(peer);
            !m.is_empty()
        });
    }

    pub fn purge_expired(&mut self) -> usize {
        let ttl = self.ttl;
        let before = self.holders.len();
        self.holders.retain(|_, m| {
            m.retain(|_, t| t.elapsed() <= ttl);
            !m.is_empty()
        });
        before - self.holders.len()
    }

    fn live(&self, h: &BlockHash, peer: &str) -> bool {
        self.holders
            .get(h)
            .and_then(|m| m.get(peer))
            .is_some_and(|t| t.elapsed() <= self.ttl)
    }

    /// The peer holding the longest unbroken prefix of `chain`, excluding
    /// `me`. Ties go to the lexicographically first name for determinism.
    pub fn longest_prefix(&self, chain: &[BlockHash], me: &str) -> Option<Found> {
        let first = chain.first()?;
        let mut best: Option<Found> = None;
        let mut candidates: Vec<&PeerName> = self
            .holders
            .get(first)?
            .keys()
            .filter(|p| p.as_str() != me)
            .collect();
        candidates.sort();
        for peer in candidates {
            let blocks = chain.iter().take_while(|h| self.live(h, peer)).count();
            if blocks > 0 && best.as_ref().is_none_or(|b| blocks > b.blocks) {
                best = Some(Found {
                    peer: peer.clone(),
                    blocks,
                });
            }
        }
        best
    }
}

/// Whether pulling `blocks` over the LAN is faster than prefilling them.
pub fn worth_fetching(blocks: usize, c: &Costs) -> bool {
    if blocks == 0 {
        return false;
    }
    let tokens = (blocks * c.block_tokens) as f64;
    let transfer = c.link_rtt_s + tokens * c.kv_bytes_per_token as f64 / c.link_bytes_per_s;
    let recompute = tokens / c.prefill_tokens_per_s;
    transfer < recompute
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CacheScope, chain_hashes};

    fn chain(scope_salt: &str, n_tokens: u32) -> Vec<BlockHash> {
        let mut salt = [0u8; 16];
        salt[..scope_salt.len().min(16)]
            .copy_from_slice(&scope_salt.as_bytes()[..scope_salt.len().min(16)]);
        let scope = CacheScope {
            model: ws_core::ObjectId::of(b"m"),
            tokenizer: ws_core::ObjectId::of(b"t"),
            adapter: None,
            positional: "rope".into(),
            template: "chatml".into(),
            kv_format: "f16".into(),
            security_salt: salt,
        };
        chain_hashes(&scope, &(0..n_tokens).collect::<Vec<_>>(), 16)
    }

    const LAN: Costs = Costs {
        block_tokens: 16,
        kv_bytes_per_token: 130_000,
        link_bytes_per_s: 1.25e9,
        link_rtt_s: 0.001,
        prefill_tokens_per_s: 2_000.0,
    };

    #[test]
    fn the_longest_contiguous_prefix_wins_and_gaps_end_it() {
        let full = chain("s", 160); // 10 blocks
        let mut d = Directory::new(Duration::from_secs(60));
        d.advertise("alice", &full[..4]);
        d.advertise("bob", &full[..7]);
        let mut gappy: Vec<BlockHash> = full[..3].to_vec();
        gappy.extend_from_slice(&full[4..9]); // missing block 3
        d.advertise("carol", &gappy);
        assert_eq!(
            d.longest_prefix(&full, "me"),
            Some(Found {
                peer: "bob".into(),
                blocks: 7
            })
        );
        assert_eq!(
            d.longest_prefix(&full, "bob"),
            Some(Found {
                peer: "alice".into(),
                blocks: 4
            }),
            "never answers with ourselves"
        );
        d.forget_peer("bob");
        d.forget_peer("alice");
        assert_eq!(
            d.longest_prefix(&full, "me").unwrap().blocks,
            3,
            "carol's gap at block 3 stops her prefix"
        );
        assert!(d.longest_prefix(&[], "me").is_none());
        assert!(
            Directory::new(Duration::from_secs(1))
                .longest_prefix(&full, "me")
                .is_none()
        );
    }

    #[test]
    fn a_different_security_scope_never_matches() {
        let mut d = Directory::new(Duration::from_secs(60));
        d.advertise("alice", &chain("alice-session", 64));
        assert!(
            d.longest_prefix(&chain("bob-session", 64), "me").is_none(),
            "scope is part of every hash"
        );
        assert!(
            d.longest_prefix(&chain("alice-session", 64), "me")
                .is_some()
        );
    }

    #[test]
    fn entries_expire() {
        let mut d = Directory::new(Duration::from_millis(30));
        let c = chain("s", 32);
        d.advertise("alice", &c);
        assert!(d.longest_prefix(&c, "me").is_some());
        std::thread::sleep(Duration::from_millis(60));
        assert!(
            d.longest_prefix(&c, "me").is_none(),
            "stale advertisements are ignored even before purging"
        );
        assert_eq!(d.purge_expired(), 2);
    }

    #[test]
    fn fetching_over_the_lan_is_chosen_only_when_it_actually_wins() {
        // 130 KB/token of KV over 10 Gb/s ≈ 9.6k tok/s, far above a 2k tok/s prefill
        assert!(worth_fetching(8, &LAN));
        // over a slow link (100 Mb/s) recomputing is faster
        assert!(!worth_fetching(
            8,
            &Costs {
                link_bytes_per_s: 12.5e6,
                ..LAN
            }
        ));
        // a very fast GPU prefilling 50k tok/s beats even the LAN
        assert!(!worth_fetching(
            8,
            &Costs {
                prefill_tokens_per_s: 50_000.0,
                ..LAN
            }
        ));
        assert!(!worth_fetching(0, &LAN));
    }
}
