//! WeightSwarm transport layer.

pub mod dht;
pub mod identity;
pub mod node;
pub mod peers;
pub mod proto;

pub use identity::{Identity, NodeId};
pub use node::{Handler, Node, NodeConfig, Peer};
pub use peers::{PeerBook, PeerStats};
pub use proto::{
    Contact, PriorReply, ProviderKind, ProviderRecord, Request, Response, TelemetryReport,
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("identity error: {0}")]
    Identity(String),
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("could not connect to {addr}: {reason}")]
    Connect {
        addr: std::net::SocketAddr,
        reason: String,
    },
    #[error("request timed out")]
    Timeout,
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("peer reported: {0}")]
    Remote(String),
    #[error("node is shut down")]
    Closed,
}

pub type Result<T> = std::result::Result<T, Error>;
