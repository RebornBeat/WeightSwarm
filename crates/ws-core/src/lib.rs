//! WeightSwarm core: content addressing, chunking, manifests, signatures,
//! model-format parsing and import.

pub mod builder;
pub mod chunker;
pub mod error;
pub mod format;
pub mod id;
pub mod manifest;
pub mod memtier;
pub mod metrics;
pub mod origin;
pub mod signing;

pub use error::{Error, Result};
pub use id::ObjectId;
pub use manifest::{ChunkRef, ChunkSpan, Manifest, ManifestIndex};
pub use signing::{Envelope, Keypair, PublicKey};
