//! Where chunk bytes come from. Sources return *unverified* bytes; the
//! provider hashes everything before use, so a source can never inject data.

use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use serde::Serialize;
use ws_core::{ObjectId, Result};

use crate::link::LinkIndex;
use crate::object_store::ObjectStore;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    Ram,
    LocalDisk,
    Lan,
    Swarm,
}

/// A chunk's bytes in place inside a shared read-only file mapping. Unverified.
#[derive(Clone)]
pub struct MappedChunk {
    pub map: Arc<dyn AsRef<[u8]> + Send + Sync>,
    pub offset: usize,
    pub len: usize,
}

impl MappedChunk {
    pub fn bytes(&self) -> &[u8] {
        &(*self.map).as_ref()[self.offset..self.offset + self.len]
    }
}

#[async_trait]
pub trait ObjectSource: Send + Sync {
    fn name(&self) -> &str;
    fn tier(&self) -> Tier;
    /// Cheap, non-blocking hint that the object is likely available here.
    fn contains(&self, id: &ObjectId) -> bool;
    async fn fetch(&self, id: &ObjectId, len: u32) -> Result<Option<Bytes>>;
    /// Whether it was fetched already, together with something else, and only has to be handed over.
    fn at_hand(&self, _id: &ObjectId) -> bool {
        false
    }
    /// The chunk in place inside a file mapping, for sources that are local files. Unverified.
    fn map_chunk(&self, _id: &ObjectId) -> Option<MappedChunk> {
        None
    }
    /// Called when this source returned bytes that failed verification.
    async fn report_corrupt(&self, _id: &ObjectId) {}
    /// Whether objects fetched from here should be written through to the
    /// local object store. Local sources are already local.
    fn admit_to_l3(&self) -> bool {
        self.tier() != Tier::LocalDisk
    }
}

/// The local content-addressed object store as a source.
pub struct StoreSource {
    store: ObjectStore,
}

impl StoreSource {
    pub fn new(store: ObjectStore) -> Self {
        StoreSource { store }
    }
}

#[async_trait]
impl ObjectSource for StoreSource {
    fn name(&self) -> &str {
        "object-store"
    }
    fn tier(&self) -> Tier {
        Tier::LocalDisk
    }
    fn contains(&self, id: &ObjectId) -> bool {
        self.store.contains(id)
    }
    async fn fetch(&self, id: &ObjectId, _len: u32) -> Result<Option<Bytes>> {
        let store = self.store.clone();
        let id = *id;
        let data = tokio::task::spawn_blocking(move || store.get_unverified(&id))
            .await
            .map_err(|e| ws_core::Error::Store(format!("blocking task failed: {e}")))??;
        Ok(data.map(Bytes::from))
    }
    async fn report_corrupt(&self, id: &ObjectId) {
        let store = self.store.clone();
        let id = *id;
        let _ = tokio::task::spawn_blocking(move || store.remove(&id)).await;
    }
}

/// Chunks served in place from the user's own model files.
pub struct LinkSource {
    index: Arc<LinkIndex>,
}

impl LinkSource {
    pub fn new(index: Arc<LinkIndex>) -> Self {
        LinkSource { index }
    }
}

#[async_trait]
impl ObjectSource for LinkSource {
    fn name(&self) -> &str {
        "linked-files"
    }
    fn map_chunk(&self, id: &ObjectId) -> Option<MappedChunk> {
        self.index.map_chunk(id)
    }
    fn tier(&self) -> Tier {
        Tier::LocalDisk
    }
    fn contains(&self, id: &ObjectId) -> bool {
        self.index.contains(id)
    }
    async fn fetch(&self, id: &ObjectId, _len: u32) -> Result<Option<Bytes>> {
        let index = self.index.clone();
        let id = *id;
        let data = tokio::task::spawn_blocking(move || index.read(&id))
            .await
            .map_err(|e| ws_core::Error::Store(format!("blocking task failed: {e}")))??;
        Ok(data.map(Bytes::from))
    }
}
