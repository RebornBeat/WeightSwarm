//! Wire protocol: one request per QUIC bidirectional stream, postcard-encoded.

use std::net::SocketAddr;

use serde::{Deserialize, Serialize};
use ws_core::ObjectId;
use ws_erasure::Fragment;

use crate::identity::NodeId;
use crate::{Error, Result};

pub const PROTOCOL_VERSION: u32 = 1;
/// Largest accepted frame: a 1 MiB chunk plus generous envelope slack.
pub const MAX_FRAME: usize = 2 * 1024 * 1024 + 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Contact {
    pub id: NodeId,
    pub addr: SocketAddr,
}

/// What a provider can serve for a key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProviderKind {
    /// The whole chunk.
    Whole,
    /// These erasure fragment indexes of the chunk.
    Fragments(Vec<u16>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderRecord {
    pub node: NodeId,
    pub addr: SocketAddr,
    pub kind: ProviderKind,
    pub expires_unix: u64,
}

/// One anonymous measurement. `key` is the seven profile-key fields
/// (family, model_core, target, capsule, hardware, runtime, workload).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TelemetryReport {
    pub key: [String; 7],
    pub metric: String,
    pub value: f64,
}

/// A published population prior.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PriorReply {
    /// How many key fields had to be dropped to reach a large-enough cohort.
    pub level: u8,
    pub reporters: u32,
    pub median: f64,
    pub p25: f64,
    pub p75: f64,
    pub rejected_outliers: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Request {
    Ping {
        nonce: u64,
    },
    /// "What address do you see me at?" (NAT discovery).
    WhoAmI,
    FindNode {
        target: [u8; 32],
    },
    FindProviders {
        key: ObjectId,
    },
    /// The sender announces that it can serve `key`. The provider identity is
    /// the authenticated sender, never a claimed field.
    AddProvider {
        key: ObjectId,
        kind: ProviderKind,
        ttl_secs: u32,
    },
    GetChunk {
        id: ObjectId,
    },
    GetFragment {
        chunk: ObjectId,
        index: u16,
    },
    Have {
        ids: Vec<ObjectId>,
    },
    GetManifest {
        root: ObjectId,
    },
    /// Proof-of-storage: return fragment `index` of `chunk` with its proof.
    Challenge {
        chunk: ObjectId,
        index: u16,
        nonce: [u8; 16],
    },
    /// Ask for a compact summary of the chunks this node holds (opaque
    /// bytes; the swarm layer defines the encoding).
    GetSummary,
    /// Replicate a whole chunk onto this node (hot-object replication). The
    /// receiver verifies the hash and decides whether it has room.
    PutChunk {
        id: ObjectId,
        data: Vec<u8>,
    },
    /// Contribute anonymous measurements to the aggregator that owns this key.
    SubmitReports {
        reports: Vec<TelemetryReport>,
    },
    /// Ask for the population prior of one metric.
    GetPrior {
        key: [String; 7],
        metric: String,
    },
    /// Push a fragment this node should store (diffusion / repair).
    PutFragment {
        fragment: Box<Fragment>,
    },
    /// Fetch the signed erasure plan (JSON) for a manifest.
    GetPlan {
        manifest: ObjectId,
    },
    /// Push a signed erasure plan (JSON) so the receiver can verify fragments.
    PutPlan {
        plan: Vec<u8>,
    },
    /// Present an invite-tree credential (postcard bytes).
    Present {
        credential: Vec<u8>,
    },
    /// Ask a relay to tell `target` to dial `requester` (hole punching).
    Punch {
        target: NodeId,
        requester: Contact,
    },
    /// Relay → target: dial this contact now.
    PunchNotify {
        requester: Contact,
    },
    /// Contribute how often the experts of a model were used (each layer's shares in units of 1/65535).
    SubmitUsage {
        model: ObjectId,
        usage: Vec<Vec<u16>>,
    },
    /// Ask how often they are used by others.
    GetUsage {
        model: ObjectId,
    },
    /// Where else can you be reached? For further paths of the same connection.
    Addresses,
    /// What is known about a package, a place or a file: signed statements (JSON).
    GetStatements {
        key: ObjectId,
    },
    /// Keep these signed statements (JSON) under `key`.
    PutStatements {
        key: ObjectId,
        body: Vec<u8>,
    },
    /// Which packages do you keep statements about? A part of them, from `after` on.
    GetCatalogue {
        after: ObjectId,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Response {
    Pong {
        nonce: u64,
    },
    YouAre {
        addr: SocketAddr,
    },
    Nodes(Vec<Contact>),
    Providers {
        records: Vec<ProviderRecord>,
        closer: Vec<Contact>,
    },
    Ok,
    Chunk(Vec<u8>),
    Summary(Vec<u8>),
    Fragment(Box<Fragment>),
    Have(Vec<bool>),
    Manifest(Vec<u8>),
    /// Challenge answer: the fragment plus the echoed nonce.
    Proof {
        fragment: Box<Fragment>,
        nonce: [u8; 16],
    },
    Plan(Vec<u8>),
    Prior(Option<PriorReply>),
    NotFound,
    /// Overloaded or rate-limited; retry later.
    Busy {
        retry_ms: u32,
    },
    /// The service refused (e.g. share-ratio gate).
    Denied(String),
    Error(String),
    /// Reporters and typical use; `None` when too few reported.
    Usage(Option<(u32, Vec<Vec<u16>>)>),
    Addresses(Vec<SocketAddr>),
    Statements(Vec<u8>),
    Catalogue(Vec<ObjectId>),
}

pub fn encode<T: Serialize>(v: &T) -> Result<Vec<u8>> {
    postcard::to_stdvec(v).map_err(|e| Error::Protocol(format!("encode: {e}")))
}

pub fn decode<'a, T: Deserialize<'a>>(b: &'a [u8]) -> Result<T> {
    postcard::from_bytes(b).map_err(|e| Error::Protocol(format!("decode: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips() {
        let id = ObjectId::of(b"x");
        let reqs = vec![
            Request::Ping { nonce: 7 },
            Request::GetChunk { id },
            Request::Have { ids: vec![id; 3] },
            Request::AddProvider {
                key: id,
                kind: ProviderKind::Fragments(vec![1, 2, 3]),
                ttl_secs: 60,
            },
        ];
        for r in reqs {
            let b = encode(&r).unwrap();
            let back: Request = decode(&b).unwrap();
            assert_eq!(format!("{r:?}"), format!("{back:?}"));
        }
        let big = Response::Chunk(vec![9u8; 1 << 20]);
        let b = encode(&big).unwrap();
        assert!(b.len() < MAX_FRAME);
        assert!(
            matches!(decode::<Response>(&b).unwrap(), Response::Chunk(v) if v.len() == 1 << 20)
        );
    }

    #[test]
    fn garbage_is_a_protocol_error_not_a_panic() {
        for junk in [&b""[..], &[0xFF; 64][..], &[1, 2, 3][..]] {
            let _ = decode::<Request>(junk); // must not panic
        }
        assert!(decode::<Request>(&[0xFF; 64]).is_err());
    }
}
