//! Local prefix/KV cache bridge.
//!
//! This is deliberately *not* part of the public swarm: prompts and KV state
//! are private. A cached block is only ever reused by a request whose
//! [`scope::CacheScope`] hashes identically — same model, tokenizer,
//! adapter, positional config, chat template **and security salt** — so one
//! user's context can never be served to another.

pub mod blocks;
pub mod cache;
pub mod quant;
pub mod scope;
pub mod workgroup;

pub use blocks::{BlockHash, chain_hashes};
pub use cache::{Lease, Match, PrefixCache, TierSpec};
pub use scope::CacheScope;
