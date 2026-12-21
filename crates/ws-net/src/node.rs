//! A QUIC node: accepts authenticated connections, dispatches requests to a
//! [`Handler`], and issues requests to peers over cached connections.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use rustls::pki_types::CertificateDer;
use tokio::task::JoinHandle;

use crate::identity::{AnyClient, Identity, NodeId, PeerVerifier, node_id_of_cert, provider};
use crate::peers::PeerBook;
use crate::proto::{self, Contact, MAX_FRAME, Request, Response};
use crate::{Error, Result};

/// The authenticated remote side of a request.
#[derive(Clone, Copy, Debug)]
pub struct Peer {
    pub id: NodeId,
    pub addr: SocketAddr,
}

#[async_trait]
pub trait Handler: Send + Sync + 'static {
    async fn handle(&self, peer: Peer, request: Request) -> Response;
}

#[derive(Clone, Debug)]
pub struct NodeConfig {
    pub listen: SocketAddr,
    pub idle_timeout: Duration,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
    pub max_concurrent_streams: u32,
}

impl Default for NodeConfig {
    fn default() -> Self {
        NodeConfig {
            listen: "0.0.0.0:0".parse().unwrap(),
            idle_timeout: Duration::from_secs(60),
            connect_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(20),
            max_concurrent_streams: 256,
        }
    }
}

pub struct Node {
    endpoint: quinn::Endpoint,
    identity: Identity,
    cfg: NodeConfig,
    handler: Arc<dyn Handler>,
    conns: Mutex<HashMap<NodeId, quinn::Connection>>,
    peers: PeerBook,
    accept_task: Mutex<Option<JoinHandle<()>>>,
}

fn transport(cfg: &NodeConfig) -> Arc<quinn::TransportConfig> {
    let mut t = quinn::TransportConfig::default();
    t.max_concurrent_bidi_streams(cfg.max_concurrent_streams.into());
    t.max_concurrent_uni_streams(0u8.into());
    t.keep_alive_interval(Some(cfg.idle_timeout / 3));
    t.max_idle_timeout(Some(cfg.idle_timeout.try_into().expect("idle timeout fits")));
    // Bulk transfers over consumer links: generous windows.
    t.stream_receive_window((8u32 << 20).into());
    t.receive_window((64u32 << 20).into());
    Arc::new(t)
}

fn client_config(id: &Identity, expected: Option<NodeId>, cfg: &NodeConfig) -> Result<quinn::ClientConfig> {
    let tls = rustls::ClientConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| Error::Identity(e.to_string()))?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(PeerVerifier { expected }))
        .with_client_auth_cert(id.cert_chain(), id.private_key())
        .map_err(|e| Error::Identity(e.to_string()))?;
    let quic = QuicClientConfig::try_from(tls).map_err(|e| Error::Identity(e.to_string()))?;
    let mut c = quinn::ClientConfig::new(Arc::new(quic));
    c.transport_config(transport(cfg));
    Ok(c)
}

fn server_config(id: &Identity, cfg: &NodeConfig) -> Result<quinn::ServerConfig> {
    let tls = rustls::ServerConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| Error::Identity(e.to_string()))?
        .with_client_cert_verifier(Arc::new(AnyClient))
        .with_single_cert(id.cert_chain(), id.private_key())
        .map_err(|e| Error::Identity(e.to_string()))?;
    let quic = QuicServerConfig::try_from(tls).map_err(|e| Error::Identity(e.to_string()))?;
    let mut s = quinn::ServerConfig::with_crypto(Arc::new(quic));
    s.transport_config(transport(cfg));
    Ok(s)
}

fn peer_id_of(conn: &quinn::Connection) -> Option<NodeId> {
    let certs = conn.peer_identity()?.downcast::<Vec<CertificateDer<'static>>>().ok()?;
    node_id_of_cert(certs.first()?).ok()
}

impl Node {
    pub async fn start(identity: Identity, cfg: NodeConfig, handler: Arc<dyn Handler>) -> Result<Arc<Node>> {
        let server = server_config(&identity, &cfg)?;
        let mut endpoint = quinn::Endpoint::server(server, cfg.listen)?;
        // Default client config is replaced per dial (expected identity differs).
        endpoint.set_default_client_config(client_config(&identity, None, &cfg)?);
        let node = Arc::new(Node { endpoint, identity, cfg, handler: handler.clone(), conns: Mutex::new(HashMap::new()), peers: PeerBook::new(), accept_task: Mutex::new(None) });
        let task = tokio::spawn(accept_loop(Arc::downgrade(&node), node.endpoint.clone(), handler));
        *node.accept_task.lock().unwrap_or_else(|p| p.into_inner()) = Some(task);
        Ok(node)
    }

    pub fn id(&self) -> NodeId {
        self.identity.id
    }

    pub fn identity(&self) -> &Identity {
        &self.identity
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.endpoint.local_addr().expect("endpoint is bound")
    }

    pub fn peers(&self) -> &PeerBook {
        &self.peers
    }

    pub fn contact(&self) -> Contact {
        Contact { id: self.id(), addr: self.local_addr() }
    }

    fn cached(&self, id: &NodeId) -> Option<quinn::Connection> {
        let mut conns = self.conns.lock().unwrap_or_else(|p| p.into_inner());
        match conns.get(id) {
            Some(c) if c.close_reason().is_none() => Some(c.clone()),
            Some(_) => {
                conns.remove(id);
                None
            }
            None => None,
        }
    }

    fn remember(&self, id: NodeId, conn: quinn::Connection) {
        self.conns.lock().unwrap_or_else(|p| p.into_inner()).insert(id, conn);
    }

    /// A contact for a peer we currently hold a live connection to.
    pub fn known_contact(&self, id: &NodeId) -> Option<Contact> {
        self.cached(id).map(|c| Contact { id: *id, addr: c.remote_address() })
    }

    fn forget(&self, id: &NodeId) {
        self.conns.lock().unwrap_or_else(|p| p.into_inner()).remove(id);
    }

    async fn connect(&self, to: &Contact) -> Result<quinn::Connection> {
        if let Some(c) = self.cached(&to.id) {
            return Ok(c);
        }
        let cc = client_config(&self.identity, Some(to.id), &self.cfg)?;
        let connecting = self
            .endpoint
            .connect_with(cc, to.addr, "weightswarm.node")
            .map_err(|e| Error::Connect { addr: to.addr, reason: e.to_string() })?;
        let conn = tokio::time::timeout(self.cfg.connect_timeout, connecting)
            .await
            .map_err(|_| Error::Connect { addr: to.addr, reason: "handshake timed out".into() })?
            .map_err(|e| Error::Connect { addr: to.addr, reason: e.to_string() })?;
        // The verifier already pinned the identity; double-check defensively.
        if peer_id_of(&conn) != Some(to.id) {
            conn.close(1u32.into(), b"identity mismatch");
            return Err(Error::Connect { addr: to.addr, reason: "identity mismatch".into() });
        }
        self.remember(to.id, conn.clone());
        // The peer may open streams towards us over this same connection
        // (e.g. a NAT'd peer that only ever dials out).
        tokio::spawn(serve_connection(self.handler.clone(), Peer { id: to.id, addr: to.addr }, conn.clone()));
        Ok(conn)
    }

    async fn exchange(&self, conn: &quinn::Connection, payload: &[u8]) -> Result<Vec<u8>> {
        let (mut send, mut recv) = conn.open_bi().await.map_err(|e| Error::Protocol(format!("open stream: {e}")))?;
        send.write_all(payload).await.map_err(|e| Error::Protocol(format!("send: {e}")))?;
        send.finish().map_err(|e| Error::Protocol(format!("finish: {e}")))?;
        recv.read_to_end(MAX_FRAME).await.map_err(|e| Error::Protocol(format!("recv: {e}")))
    }

    /// Sends `req` to `to` and returns its response. Reuses a live
    /// connection, redialling once if the cached one died.
    pub async fn request(&self, to: &Contact, req: &Request) -> Result<Response> {
        let payload = proto::encode(req)?;
        let started = Instant::now();
        let mut last_err = Error::Closed;
        for attempt in 0..2 {
            let result = tokio::time::timeout(self.cfg.request_timeout, async {
                let conn = self.connect(to).await?;
                self.exchange(&conn, &payload).await
            })
            .await;
            match result {
                Ok(Ok(bytes)) => {
                    let resp: Response = proto::decode(&bytes)?;
                    self.peers.record_success(to.id, to.addr, started.elapsed(), bytes.len() as u64);
                    return Ok(resp);
                }
                Ok(Err(e)) => {
                    self.forget(&to.id);
                    last_err = e;
                    if attempt == 0 && matches!(last_err, Error::Protocol(_)) {
                        continue; // stale cached connection
                    }
                    break;
                }
                Err(_) => {
                    self.forget(&to.id);
                    last_err = Error::Timeout;
                    break;
                }
            }
        }
        self.peers.record_failure(to.id, to.addr);
        Err(last_err)
    }

    pub async fn shutdown(&self) {
        if let Some(t) = self.accept_task.lock().unwrap_or_else(|p| p.into_inner()).take() {
            t.abort();
        }
        self.endpoint.close(0u32.into(), b"shutdown");
        self.endpoint.wait_idle().await;
    }
}

async fn accept_loop(node: std::sync::Weak<Node>, endpoint: quinn::Endpoint, handler: Arc<dyn Handler>) {
    while let Some(incoming) = endpoint.accept().await {
        let handler = handler.clone();
        let node = node.clone();
        tokio::spawn(async move {
            let Ok(conn) = incoming.await else { return };
            let Some(id) = peer_id_of(&conn) else {
                conn.close(2u32.into(), b"no identity");
                return;
            };
            let addr = conn.remote_address();
            if let Some(n) = node.upgrade() {
                n.peers.touch(id, addr);
                n.remember(id, conn.clone());
            }
            serve_connection(handler, Peer { id, addr }, conn.clone()).await;
            if let Some(n) = node.upgrade() {
                let mut conns = n.conns.lock().unwrap_or_else(|p| p.into_inner());
                if conns.get(&id).is_some_and(|c| c.stable_id() == conn.stable_id()) {
                    conns.remove(&id);
                }
            }
        });
    }
}

async fn serve_connection(handler: Arc<dyn Handler>, peer: Peer, conn: quinn::Connection) {
    while let Ok((send, recv)) = conn.accept_bi().await {
        tokio::spawn(serve_stream(handler.clone(), peer, send, recv));
    }
}

async fn serve_stream(handler: Arc<dyn Handler>, peer: Peer, mut send: quinn::SendStream, mut recv: quinn::RecvStream) {
    let Ok(bytes) = recv.read_to_end(MAX_FRAME).await else { return };
    let resp = match proto::decode::<Request>(&bytes) {
        Ok(req) => handler.handle(peer, req).await,
        Err(e) => Response::Error(e.to_string()),
    };
    let Ok(out) = proto::encode(&resp) else { return };
    if send.write_all(&out).await.is_ok() {
        let _ = send.finish();
        // let the peer read everything before the stream is dropped
        let _ = send.stopped().await;
    }
}

/// A handler that answers only the transport-level basics.
pub struct BasicHandler;

#[async_trait]
impl Handler for BasicHandler {
    async fn handle(&self, peer: Peer, request: Request) -> Response {
        match request {
            Request::Ping { nonce } => Response::Pong { nonce },
            Request::WhoAmI => Response::YouAre { addr: peer.addr },
            _ => Response::Error("unsupported".into()),
        }
    }
}
