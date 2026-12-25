//! WeightSwarm local tiers: object store (L3), RAM cache (L2), zero-copy link
//! index, and the [`ObjectSource`] abstraction that feeds the provider.

pub mod activity;
pub mod fsutil;
pub mod link;
pub mod object_store;
pub mod places;
pub mod ram;
pub mod reader;
pub mod source;
#[cfg(target_os = "linux")]
pub mod uring;
pub mod web;

pub use link::LinkIndex;
pub use object_store::{GcReport, LinkFile, LinkRecord, ObjectStore, StoreSink, StoreStats};
pub use ram::{RamCache, RamStats};
pub use reader::PackageReader;
pub use source::{LinkSource, MappedChunk, ObjectSource, StoreSource, Tier};

use std::sync::Arc;

use ws_core::{ObjectId, Result};

/// Builds the standard source chain for a store: the copied object store
/// first, then every zero-copy linked file set.
pub fn local_sources(store: &ObjectStore) -> Result<Vec<Arc<dyn ObjectSource>>> {
    let index = Arc::new(LinkIndex::new());
    for rec in store.load_links()? {
        match store.load_envelope(&rec.manifest) {
            Ok(env) => index.add(&env.manifest, &rec),
            Err(e) => {
                tracing::warn!(manifest = %rec.manifest, error = %e, "link record without manifest")
            }
        }
    }
    Ok(vec![
        Arc::new(StoreSource::new(store.clone())),
        Arc::new(LinkSource::new(index)),
    ])
}

/// Convenience used by tools: the set of chunk ids of a stored manifest that
/// no local source can currently provide.
pub fn missing_locally(store: &ObjectStore, root: &ObjectId) -> Result<usize> {
    let env = store.load_envelope(root)?;
    let sources = local_sources(store)?;
    Ok(env
        .manifest
        .unique_chunk_ids()
        .iter()
        .filter(|id| !sources.iter().any(|s| s.contains(id)))
        .count())
}
