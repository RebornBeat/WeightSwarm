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
    /// Most connections kept to one peer. Streams on one QUIC connection share a congestion window, so a
    /// single connection cannot use more of a lossy or long path than that window allows; extra
    /// connections add independent windows. 1 (the default) keeps the single shared connection.
    pub connections_per_peer: usize,
    /// A further connection to a peer is opened only while every existing one already carries at least this
    /// many requests in flight (and fewer than `connections_per_peer` exist).
    pub streams_per_connection: usize,
}

impl Default for NodeConfig {
    fn default() -> Self {
        NodeConfig {
            listen: "0.0.0.0:0".parse().unwrap(),
            idle_timeout: Duration::from_secs(60),
            connect_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(20),
            max_concurrent_streams: 256,
            connections_per_peer: 1,
            streams_per_connection: 8,
        }
    }
}

/// A pooled connection and the number of requests currently using it.
#[derive(Clone)]
struct Pooled {
    conn: quinn::Connection,
    inflight: Arc<std::sync::atomic::AtomicUsize>,
}

/// Counts a request against its connection for as long as it runs.
struct InFlight(Arc<std::sync::atomic::AtomicUsize>);

impl InFlight {
    fn new(p: &Pooled) -> InFlight {
        p.inflight
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        InFlight(p.inflight.clone())
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub struct Node {
    local_ip: std::sync::OnceLock<std::net::IpAddr>,
    endpoint: quinn::Endpoint,
    identity: Identity,
    cfg: NodeConfig,
    handler: Arc<dyn Handler>,
    conns: Mutex<HashMap<NodeId, Vec<Pooled>>>,
    /// One lock per peer being dialled, so a burst of first requests shares one handshake.
    dialing: Mutex<HashMap<NodeId, Arc<tokio::sync::Mutex<()>>>>,
    peers: PeerBook,
    /// Connections accepted from peers since start (each one a completed handshake).
    accepted: std::sync::atomic::AtomicU64,
    accept_task: Mutex<Option<JoinHandle<()>>>,
}

fn transport(cfg: &NodeConfig) -> Arc<quinn::TransportConfig> {
    let mut t = quinn::TransportConfig::default();
    t.max_concurrent_bidi_streams(cfg.max_concurrent_streams.into());
    t.max_concurrent_uni_streams(0u8.into());
    t.keep_alive_interval(Some(cfg.idle_timeout / 3));
    t.max_idle_timeout(Some(
        cfg.idle_timeout.try_into().expect("idle timeout fits"),
    ));
    // Bulk transfers over consumer links: generous windows.
    t.stream_receive_window((8u32 << 20).into());
    t.receive_window((64u32 << 20).into());
    Arc::new(t)
}

fn client_config(
    id: &Identity,
    expected: Option<NodeId>,
    cfg: &NodeConfig,
) -> Result<quinn::ClientConfig> {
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
    let certs = conn
        .peer_identity()?
        .downcast::<Vec<CertificateDer<'static>>>()
        .ok()?;
    node_id_of_cert(certs.first()?).ok()
}

impl Node {
    pub async fn start(
        identity: Identity,
        cfg: NodeConfig,
        handler: Arc<dyn Handler>,
    ) -> Result<Arc<Node>> {
        let server = server_config(&identity, &cfg)?;
        let mut endpoint = quinn::Endpoint::server(server, cfg.listen)?;
        // Default client config is replaced per dial (expected identity differs).
        endpoint.set_default_client_config(client_config(&identity, None, &cfg)?);
        let node = Arc::new(Node {
            local_ip: Default::default(),
            endpoint,
            identity,
            cfg,
            handler: handler.clone(),
            conns: Mutex::new(HashMap::new()),
            dialing: Mutex::new(HashMap::new()),
            accepted: Default::default(),
            peers: PeerBook::new(),
            accept_task: Mutex::new(None),
        });
        let task = tokio::spawn(accept_loop(
            Arc::downgrade(&node),
            node.endpoint.clone(),
            handler,
        ));
        *node.accept_task.lock().unwrap_or_else(|p| p.into_inner()) = Some(task);
        Ok(node)
    }

    pub fn id(&self) -> NodeId {
        self.identity.id
    }

    pub fn identity(&self) -> &Identity {
        &self.identity
    }

    /// The address this machine reaches others from: the one it listens on, or, when it listens on every interface, the
    /// one the system would route from. Used to prefer nearby peers.
    pub fn local_ip(&self) -> std::net::IpAddr {
        *self.local_ip.get_or_init(|| {
            let ip = self.local_addr().ip();
            if !ip.is_unspecified() {
                return ip;
            }
            // connecting a UDP socket sends nothing; it only asks the routing table
            std::net::UdpSocket::bind("0.0.0.0:0")
                .and_then(|s| {
                    s.connect("192.0.2.1:9")?;
                    s.local_addr()
                })
                .map_or(ip, |a| a.ip())
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.endpoint.local_addr().expect("endpoint is bound")
    }

    /// Connections accepted from peers since this node started.
    pub fn accepted_connections(&self) -> u64 {
        self.accepted.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn peers(&self) -> &PeerBook {
        &self.peers
    }

    pub fn contact(&self) -> Contact {
        Contact {
            id: self.id(),
            addr: self.local_addr(),
        }
    }

    /// The least busy live connection to `id` (dead ones are dropped on the way).
    fn cached(&self, id: &NodeId) -> Option<Pooled> {
        let mut conns = self.conns.lock().unwrap_or_else(|p| p.into_inner());
        let list = conns.get_mut(id)?;
        list.retain(|p| p.conn.close_reason().is_none());
        if list.is_empty() {
            conns.remove(id);
            return None;
        }
        list.iter()
            .min_by_key(|p| p.inflight.load(std::sync::atomic::Ordering::Relaxed))
            .cloned()
    }

    /// A live connection with room for another request, or `None` when the pool should grow (or is empty).
    fn usable(&self, id: &NodeId) -> Option<Pooled> {
        let best = self.cached(id)?;
        let size = self
            .conns
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
            .map_or(0, |l| l.len());
        let busy = best.inflight.load(std::sync::atomic::Ordering::Relaxed)
            >= self.cfg.streams_per_connection.max(1);
        if busy && size < self.cfg.connections_per_peer.max(1) {
            None
        } else {
            Some(best)
        }
    }

    fn remember(&self, id: NodeId, conn: quinn::Connection) -> Pooled {
        let p = Pooled {
            conn,
            inflight: Arc::new(Default::default()),
        };
        self.conns
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(id)
            .or_default()
            .push(p.clone());
        p
    }

    /// A contact for a peer we currently hold a live connection to.
    pub fn known_contact(&self, id: &NodeId) -> Option<Contact> {
        self.cached(id).map(|c| Contact {
            id: *id,
            addr: c.conn.remote_address(),
        })
    }

    /// Drops one connection (the one that failed); the others to the same peer stay.
    fn forget(&self, id: &NodeId, stable_id: Option<usize>) {
        let mut conns = self.conns.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(list) = conns.get_mut(id) {
            list.retain(|p| Some(p.conn.stable_id()) != stable_id);
            if list.is_empty() {
                conns.remove(id);
            }
        }
    }

    /// Closes one pooled connection to `id`, as a network failure would (for tests of pool resilience).
    #[doc(hidden)]
    pub fn drop_one_connection_for_test(&self, id: &NodeId) {
        let victim = self
            .conns
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
            .and_then(|l| l.first().cloned());
        if let Some(v) = victim {
            v.conn.close(9u32.into(), b"test");
            self.forget(id, Some(v.conn.stable_id()));
        }
    }

    /// Live connections currently pooled to `id`.
    pub fn pooled_connections(&self, id: &NodeId) -> usize {
        self.conns
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
            .map_or(0, |l| {
                l.iter().filter(|p| p.conn.close_reason().is_none()).count()
            })
    }

    async fn connect(&self, to: &Contact) -> Result<Pooled> {
        if let Some(c) = self.usable(&to.id) {
            return Ok(c);
        }
        // Single flight: whoever holds the peer's dial lock dials; the others wait and then find the
        // connection it made. Without this a burst of first requests opens one connection each.
        let lock = self
            .dialing
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(to.id)
            .or_default()
            .clone();
        let _dialing = lock.lock().await;
        let result = self.dial(to).await;
        drop(_dialing);
        let mut dialing = self.dialing.lock().unwrap_or_else(|p| p.into_inner());
        if dialing
            .get(&to.id)
            .is_some_and(|l| Arc::strong_count(l) == 2)
        {
            dialing.remove(&to.id); // nobody else is waiting on this peer
        }
        result
    }

    async fn dial(&self, to: &Contact) -> Result<Pooled> {
        // another request may have grown the pool while this one waited for the dial lock
        if let Some(c) = self.usable(&to.id) {
            return Ok(c);
        }
        let cc = client_config(&self.identity, Some(to.id), &self.cfg)?;
        let connecting = self
            .endpoint
            .connect_with(cc, to.addr, "weightswarm.node")
            .map_err(|e| Error::Connect {
                addr: to.addr,
                reason: e.to_string(),
            })?;
        let conn = tokio::time::timeout(self.cfg.connect_timeout, connecting)
            .await
            .map_err(|_| Error::Connect {
                addr: to.addr,
                reason: "handshake timed out".into(),
            })?
            .map_err(|e| Error::Connect {
                addr: to.addr,
                reason: e.to_string(),
            })?;
        // The verifier already pinned the identity; double-check defensively.
        if peer_id_of(&conn) != Some(to.id) {
            conn.close(1u32.into(), b"identity mismatch");
            return Err(Error::Connect {
                addr: to.addr,
                reason: "identity mismatch".into(),
            });
        }
        let pooled = self.remember(to.id, conn.clone());
        // The peer may open streams towards us over this same connection
        // (e.g. a NAT'd peer that only ever dials out).
        tokio::spawn(serve_connection(
            self.handler.clone(),
            Peer {
                id: to.id,
                addr: to.addr,
            },
            conn,
        ));
        Ok(pooled)
    }

    async fn exchange(&self, conn: &quinn::Connection, payload: &[u8]) -> Result<Vec<u8>> {
        let (mut send, mut recv) = conn
            .open_bi()
            .await
            .map_err(|e| Error::Protocol(format!("open stream: {e}")))?;
        send.write_all(payload)
            .await
            .map_err(|e| Error::Protocol(format!("send: {e}")))?;
        send.finish()
            .map_err(|e| Error::Protocol(format!("finish: {e}")))?;
        recv.read_to_end(MAX_FRAME)
            .await
            .map_err(|e| Error::Protocol(format!("recv: {e}")))
    }

    /// Sends `req` to `to` and returns its response. Reuses a live
    /// connection, redialling once if the cached one died.
    pub async fn request(&self, to: &Contact, req: &Request) -> Result<Response> {
        let payload = proto::encode(req)?;
        let started = Instant::now();
        let mut last_err = Error::Closed;
        for attempt in 0..2 {
            let mut used = None;
            let result = tokio::time::timeout(self.cfg.request_timeout, async {
                let pooled = self.connect(to).await?;
                used = Some(pooled.conn.stable_id());
                let _busy = InFlight::new(&pooled);
                self.exchange(&pooled.conn, &payload).await
            })
            .await;
            match result {
                Ok(Ok(bytes)) => {
                    let resp: Response = proto::decode(&bytes)?;
                    self.peers.record_success(
                        to.id,
                        to.addr,
                        started.elapsed(),
                        bytes.len() as u64,
                    );
                    return Ok(resp);
                }
                Ok(Err(e)) => {
                    self.forget(&to.id, used);
                    last_err = e;
                    if attempt == 0 && matches!(last_err, Error::Protocol(_)) {
                        continue; // stale cached connection
                    }
                    break;
                }
                Err(_) => {
                    self.forget(&to.id, used);
                    last_err = Error::Timeout;
                    break;
                }
            }
        }
        self.peers.record_failure(to.id, to.addr);
        Err(last_err)
    }

    pub async fn shutdown(&self) {
        if let Some(t) = self
            .accept_task
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            t.abort();
        }
        self.endpoint.close(0u32.into(), b"shutdown");
        self.endpoint.wait_idle().await;
    }
}

async fn accept_loop(
    node: std::sync::Weak<Node>,
    endpoint: quinn::Endpoint,
    handler: Arc<dyn Handler>,
) {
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
                n.accepted
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                n.peers.touch(id, addr);
                n.remember(id, conn.clone());
            }
            serve_connection(handler, Peer { id, addr }, conn.clone()).await;
            if let Some(n) = node.upgrade() {
                n.forget(&id, Some(conn.stable_id()));
            }
        });
    }
}

async fn serve_connection(handler: Arc<dyn Handler>, peer: Peer, conn: quinn::Connection) {
    while let Ok((send, recv)) = conn.accept_bi().await {
        tokio::spawn(serve_stream(handler.clone(), peer, send, recv));
    }
}

async fn serve_stream(
    handler: Arc<dyn Handler>,
    peer: Peer,
    mut send: quinn::SendStream,
    mut recv: quinn::RecvStream,
) {
    let Ok(bytes) = recv.read_to_end(MAX_FRAME).await else {
        return;
    };
    let resp = match proto::decode::<Request>(&bytes) {
        Ok(req) => handler.handle(peer, req).await,
        Err(e) => Response::Error(e.to_string()),
    };
    let Ok(out) = proto::encode(&resp) else {
        return;
    };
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
