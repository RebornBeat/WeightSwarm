//! Chained block hashes: block `i`'s hash commits to every token before and
//! inside it, so equal hashes imply equal full prefixes.

use crate::scope::CacheScope;

pub type BlockHash = [u8; 32];

/// Hashes of the *complete* blocks of `tokens` (a partial tail is not
/// cacheable: its KV will change as tokens are appended).
pub fn chain_hashes(scope: &CacheScope, tokens: &[u32], block_size: usize) -> Vec<BlockHash> {
    assert!(block_size > 0);
    let mut prev = scope.hash();
    tokens
        .chunks_exact(block_size)
        .map(|block| {
            let mut h = blake3::Hasher::new();
            h.update(b"weightswarm.kv.block.v1\0");
            h.update(&prev);
            for t in block {
                h.update(&t.to_le_bytes());
            }
            prev = *h.finalize().as_bytes();
            prev
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_core::ObjectId;

    pub(crate) fn scope(salt: u8) -> CacheScope {
        CacheScope {
            model: ObjectId::of(b"m"),
            tokenizer: ObjectId::of(b"t"),
            adapter: None,
            positional: "rope:10000".into(),
            template: "chatml".into(),
            kv_format: "f16".into(),
            security_salt: [salt; 16],
        }
    }

    #[test]
    fn prefix_sharing_and_divergence() {
        let s = scope(0);
        let a: Vec<u32> = (0..80).collect();
        let mut b = a.clone();
        b[40] = 9999; // diverges in block 2 (blocks of 16)
        let (ha, hb) = (chain_hashes(&s, &a, 16), chain_hashes(&s, &b, 16));
        assert_eq!(ha.len(), 5);
        assert_eq!(ha[..2], hb[..2], "shared prefix shares hashes");
        assert_ne!(ha[2], hb[2]);
        assert_ne!(ha[3], hb[3], "divergence propagates to every later block");
        assert_ne!(ha[4], hb[4]);
        assert_eq!(
            chain_hashes(&s, &a[..70], 16).len(),
            4,
            "partial tail ignored"
        );
        assert!(chain_hashes(&s, &a[..15], 16).is_empty());
    }

    #[test]
    fn same_tokens_in_different_blocks_do_not_collide() {
        let s = scope(0);
        let rep: Vec<u32> = vec![7; 48];
        let h = chain_hashes(&s, &rep, 16);
        assert_eq!(
            h.iter().collect::<std::collections::HashSet<_>>().len(),
            3,
            "position is part of the identity"
        );
    }

    #[test]
    fn every_scope_field_changes_the_hash() {
        let base = scope(0);
        let toks: Vec<u32> = (0..16).collect();
        let h0 = chain_hashes(&base, &toks, 16);
        let variants = [
            CacheScope {
                model: ObjectId::of(b"other"),
                ..base.clone()
            },
            CacheScope {
                tokenizer: ObjectId::of(b"other"),
                ..base.clone()
            },
            CacheScope {
                adapter: Some(ObjectId::of(b"lora")),
                ..base.clone()
            },
            CacheScope {
                positional: "rope:500000".into(),
                ..base.clone()
            },
            CacheScope {
                template: "llama3".into(),
                ..base.clone()
            },
            CacheScope {
                kv_format: "q8".into(),
                ..base.clone()
            },
            scope(1),
        ];
        for v in variants {
            assert_ne!(chain_hashes(&v, &toks, 16), h0, "{v:?}");
        }
    }
}
