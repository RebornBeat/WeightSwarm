//! A QUIC node: accepts authenticated connections, dispatches requests to a
//! [`Handler`], and issues requests to peers over cached connections.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use noq::crypto::rustls::{QuicClientConfig, QuicServerConfig};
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
    /// Most network paths one connection uses at the same time (QUIC multipath): Wi-Fi and cable, or a home network and
    /// the internet. Data goes over whichever has room, and a path that dies takes nothing with it. 1 turns it off.
    pub max_paths: u32,
    /// Further addresses this node can be reached at, for example a forwarded port. Told to peers that ask for paths.
    pub also_at: Vec<SocketAddr>,
    /// When a peer has not answered a dial for this long, connected peers are asked to have it dial back at the same moment,
    /// which opens the way through most home routers.
    pub punch_after: Duration,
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
            max_paths: 4,
            also_at: Vec::new(),
            punch_after: Duration::from_millis(700),
        }
    }
}

/// A pooled connection and the number of requests currently using it.
#[derive(Clone)]
struct Pooled {
    conn: noq::Connection,
    addr: SocketAddr,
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
    endpoint: noq::Endpoint,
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
    me: std::sync::Weak<Node>,
    punched: std::sync::atomic::AtomicU64,
    /// Further addresses peers have told us, for when the usual one stops answering.
    elsewhere: Mutex<HashMap<NodeId, Vec<SocketAddr>>>,
    /// Peers that could not be reached: until when they are left alone, and how often in a row it failed.
    unreachable: Mutex<HashMap<(NodeId, SocketAddr), (Instant, u32)>>,
}

/// How much a request is worth to its sender.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Effort {
    /// Help from other peers to get through, and a second try over a new connection.
    Full,
    /// One quick question to somebody who may well not exist.
    Probe,
}

fn transport(cfg: &NodeConfig) -> Arc<noq::TransportConfig> {
    let mut t = noq::TransportConfig::default();
    t.max_concurrent_bidi_streams(cfg.max_concurrent_streams.into());
    t.max_concurrent_uni_streams(0u8.into());
    t.keep_alive_interval(Some(cfg.idle_timeout / 3));
    t.max_idle_timeout(Some(
        cfg.idle_timeout.try_into().expect("idle timeout fits"),
    ));
    if cfg.max_paths > 1 {
        // no idle timer per path: the library counts a path as idle when nothing arrives on it, and the acknowledgements of a
        // one-way transfer may all come back on another path. `watch_paths` does it instead.
        t.max_concurrent_multipath_paths(cfg.max_paths);
    }
    // Bulk transfers over consumer links: generous windows.
    t.stream_receive_window((8u32 << 20).into());
    t.receive_window((64u32 << 20).into());
    Arc::new(t)
}

fn client_config(
    id: &Identity,
    expected: Option<NodeId>,
    cfg: &NodeConfig,
) -> Result<noq::ClientConfig> {
    let tls = rustls::ClientConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| Error::Identity(e.to_string()))?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(PeerVerifier { expected }))
        .with_client_auth_cert(id.cert_chain(), id.private_key())
        .map_err(|e| Error::Identity(e.to_string()))?;
    let quic = QuicClientConfig::try_from(tls).map_err(|e| Error::Identity(e.to_string()))?;
    let mut c = noq::ClientConfig::new(Arc::new(quic));
    c.transport_config(transport(cfg));
    Ok(c)
}

fn server_config(id: &Identity, cfg: &NodeConfig) -> Result<noq::ServerConfig> {
    let tls = rustls::ServerConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| Error::Identity(e.to_string()))?
        .with_client_cert_verifier(Arc::new(AnyClient))
        .with_single_cert(id.cert_chain(), id.private_key())
        .map_err(|e| Error::Identity(e.to_string()))?;
    let quic = QuicServerConfig::try_from(tls).map_err(|e| Error::Identity(e.to_string()))?;
    let mut s = noq::ServerConfig::with_crypto(Arc::new(quic));
    s.transport_config(transport(cfg));
    Ok(s)
}

fn peer_id_of(conn: &noq::Connection) -> Option<NodeId> {
    let certs = conn
        .peer_identity()?
        .downcast::<Vec<CertificateDer<'static>>>()
        .ok()?;
    node_id_of_cert(certs.first()?).ok()
}

/// The paths of a connection that are open, oldest first.
fn open_paths(conn: &noq::Connection) -> Vec<noq::Path> {
    // ids are never used again; a connection that has replaced a path 255 times makes do with those it has
    (0..=255u8)
        .filter_map(|i| conn.path(noq::PathId::from(i)))
        .filter(|p| p.remote_address().is_ok())
        .collect()
}

/// The address of the peer on the oldest path that is still open.
fn remote_of(conn: &noq::Connection) -> Option<SocketAddr> {
    open_paths(conn).first()?.remote_address().ok()
}

/// Looks after the paths of a connection for as long as it lives. Both ends ping every path once a second, so both see something
/// arrive on each; a path that has been silent for three seconds while another works is closed, and what was under way on it is
/// sent again over the others. The end that dialled looks for new paths now and then.
async fn watch_paths(node: std::sync::Weak<Node>, conn: noq::Connection, dialled: bool) {
    const EVERY: Duration = Duration::from_secs(1);
    const SILENT: u32 = 3;
    const LOOK: u32 = 30;
    let mut seen: HashMap<noq::PathId, (u64, u32)> = HashMap::new();
    let mut round = 0;
    loop {
        tokio::select! {
            _ = conn.closed() => return,
            _ = tokio::time::sleep(EVERY) => {}
        }
        round += 1;
        let paths = open_paths(&conn);
        if paths.len() > 1 {
            let mut silent = Vec::new();
            for p in &paths {
                let got = p.stats().udp_rx.datagrams;
                let last = seen.entry(p.id()).or_insert((got, 0));
                last.1 = if last.0 == got { last.1 + 1 } else { 0 };
                last.0 = got;
                if last.1 >= SILENT {
                    silent.push(p);
                } else {
                    let _ = p.ping();
                }
            }
            if silent.len() < paths.len() {
                for p in silent {
                    tracing::debug!(remote = ?p.remote_address(), "a path has gone silent");
                    let _ = p.close();
                    seen.remove(&p.id());
                }
            }
        }
        if dialled
            && round % LOOK == 0
            && let Some(n) = node.upgrade()
            && (paths.len() as u32) < n.cfg.max_paths
        {
            n.add_paths(&conn).await;
        }
    }
}

/// The addresses of this machine's working interfaces, loopback included, with their prefix lengths.
fn interfaces() -> Vec<(IpAddr, u8)> {
    let all = if_addrs::get_if_addrs().unwrap_or_default();
    all.into_iter()
        .filter(|i| !i.is_link_local())
        .map(|i| match i.addr {
            if_addrs::IfAddr::V4(a) => (IpAddr::V4(a.ip), a.prefixlen),
            if_addrs::IfAddr::V6(a) => (IpAddr::V6(a.ip), a.prefixlen),
        })
        .collect()
}

fn same_net(a: IpAddr, b: IpAddr, prefix: u8) -> bool {
    let bits = |ip: IpAddr| match ip {
        IpAddr::V4(v) => u128::from(u32::from(v)) << 96,
        IpAddr::V6(v) => u128::from(v),
    };
    a.is_ipv4() == b.is_ipv4()
        && (prefix == 0 || (bits(a) ^ bits(b)) >> (128 - u32::from(prefix.min(128))) == 0)
}

/// The address the system would send from to reach `to`.
fn source_for(to: SocketAddr) -> Option<IpAddr> {
    let any: SocketAddr = match to {
        SocketAddr::V4(_) => "0.0.0.0:0".parse().ok()?,
        SocketAddr::V6(_) => "[::]:0".parse().ok()?,
    };
    let s = std::net::UdpSocket::bind(any).ok()?;
    s.connect(to).ok()?; // sends nothing, only asks the routing table
    s.local_addr().ok().map(|a| a.ip())
}

/// Whether an address means anything outside the network it is used in.
pub(crate) fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let shared = v.octets()[0] == 100 && v.octets()[1] & 0xC0 == 64; // carrier-grade NAT
            !(v.is_private()
                || v.is_loopback()
                || v.is_link_local()
                || v.is_unspecified()
                || shared)
        }
        IpAddr::V6(v) => {
            !(v.is_loopback()
                || v.is_unspecified()
                || v.is_unique_local()
                || v.is_unicast_link_local())
        }
    }
}

/// Further routes worth trying to a peer first reached at `used` from `from`: `(its address, our address)`. An address in a network
/// we are attached to is reached from there; then every other interface of ours tries the address that is known to work.
fn routes(
    used: SocketAddr,
    from: Option<IpAddr>,
    theirs: &[SocketAddr],
    ours: &[(IpAddr, u8)],
) -> Vec<(SocketAddr, Option<IpAddr>)> {
    let mut out: Vec<(SocketAddr, Option<IpAddr>)> = Vec::new();
    let mut taken: Vec<IpAddr> = from.into_iter().collect();
    for a in theirs
        .iter()
        .filter(|a| **a != used && a.is_ipv4() == used.is_ipv4())
    {
        let near = ours
            .iter()
            .find(|(ip, n)| same_net(*ip, a.ip(), *n))
            .map(|(ip, _)| *ip);
        // the far end of a loopback device is this machine
        if a.ip().is_loopback() != used.ip().is_loopback() {
            continue;
        }
        taken.extend(near);
        out.push((*a, near));
    }
    for (ip, _) in ours {
        if ip.is_ipv4() == used.is_ipv4()
            && ip.is_loopback() == used.ip().is_loopback()
            && !taken.contains(ip)
        {
            taken.push(*ip);
            out.push((used, Some(*ip)));
        }
    }
    out
}

impl Node {
    pub async fn start(
        identity: Identity,
        cfg: NodeConfig,
        handler: Arc<dyn Handler>,
    ) -> Result<Arc<Node>> {
        let server = server_config(&identity, &cfg)?;
        let endpoint = noq::Endpoint::server(server, cfg.listen)?;
        // Default client config is replaced per dial (expected identity differs).
        endpoint.set_default_client_config(client_config(&identity, None, &cfg)?);
        let node = Arc::new_cyclic(|me| Node {
            me: me.clone(),
            punched: Default::default(),
            elsewhere: Default::default(),
            unreachable: Default::default(),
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

    fn remember(&self, id: NodeId, addr: SocketAddr, conn: noq::Connection) -> Pooled {
        let p = Pooled {
            conn,
            addr,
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
            addr: c.addr,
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

    async fn connect(&self, to: &Contact, effort: Effort) -> Result<Pooled> {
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
        let left_alone = {
            let held = self.unreachable.lock().unwrap_or_else(|p| p.into_inner());
            held.get(&(to.id, to.addr))
                .is_some_and(|(until, _)| Instant::now() < *until)
        };
        let result = if left_alone && self.usable(&to.id).is_none() {
            Err(Error::Connect {
                addr: to.addr,
                reason: "could not be reached a moment ago".into(),
            })
        } else {
            let r = match effort {
                Effort::Full => self.dial(to).await,
                Effort::Probe => match self.usable(&to.id) {
                    Some(c) => Ok(c),
                    None => self.dial_directly(to).await,
                },
            };
            self.reached(to, r.is_ok());
            r
        };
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

    /// Remembers whether a peer could be reached. After a failure it is left alone for 2 seconds, then 6, 18 and so on up to five
    /// minutes, so that peers that are gone, or were made up, cost one timeout and not one per request.
    fn reached(&self, to: &Contact, ok: bool) {
        let mut held = self.unreachable.lock().unwrap_or_else(|p| p.into_inner());
        if ok {
            held.remove(&(to.id, to.addr));
            return;
        }
        if held.len() >= 8192 {
            let now = Instant::now();
            held.retain(|_, (until, _)| *until > now);
            if held.len() >= 8192 {
                held.clear();
            }
        }
        let e = held.entry((to.id, to.addr)).or_insert((Instant::now(), 0));
        let wait = 2 * 3u64.pow(e.1.min(5));
        *e = (Instant::now() + Duration::from_secs(wait.min(300)), e.1 + 1);
    }

    async fn dial(&self, to: &Contact) -> Result<Pooled> {
        // another request may have grown the pool while this one waited for the dial lock
        if let Some(c) = self.usable(&to.id) {
            return Ok(c);
        }
        let direct = self.dial_somewhere(to);
        tokio::pin!(direct);
        // most peers answer at once; one behind a home router needs a hand
        let quick = tokio::time::timeout(self.cfg.punch_after, &mut direct).await;
        let failed = match quick {
            Ok(Ok(conn)) => return Ok(conn),
            Ok(Err(e)) => Some(e),
            Err(_) => None,
        };
        let punched = self.punch(to);
        tokio::pin!(punched);
        if let Some(e) = failed {
            return punched.await.ok_or(e);
        }
        tokio::select! {
            r = &mut direct => match r {
                Ok(conn) => Ok(conn),
                Err(e) => punched.await.ok_or(e),
            },
            p = &mut punched => match p {
                Some(conn) => Ok(conn),
                None => direct.await,
            },
        }
    }

    /// The given address first, then the others the peer has told us about earlier.
    async fn dial_somewhere(&self, to: &Contact) -> Result<Pooled> {
        let others: Vec<SocketAddr> = {
            let known = self.elsewhere.lock().unwrap_or_else(|p| p.into_inner());
            let known = known.get(&to.id).into_iter().flatten();
            known.copied().filter(|a| *a != to.addr).collect()
        };
        if others.is_empty() {
            return self.dial_directly(to).await;
        }
        let tries = std::iter::once(to.addr).chain(others).enumerate();
        let tries = tries.map(|(i, addr)| {
            Box::pin(async move {
                tokio::time::sleep(Duration::from_millis(250) * i as u32).await;
                self.dial_directly(&Contact { id: to.id, addr }).await
            })
        });
        futures::future::select_ok(tries).await.map(|(c, _)| c)
    }

    async fn dial_directly(&self, to: &Contact) -> Result<Pooled> {
        let cc = client_config(&self.identity, Some(to.id), &self.cfg)?;
        let refused = |reason: String| Error::Connect {
            addr: to.addr,
            reason,
        };
        let connecting = self
            .endpoint
            .connect_with(cc, to.addr, "weightswarm.node")
            .map_err(|e| refused(e.to_string()))?;
        let conn = tokio::time::timeout(self.cfg.connect_timeout, connecting)
            .await
            .map_err(|_| refused("handshake timed out".into()))?
            .map_err(|e| refused(e.to_string()))?;
        // The verifier already pinned the identity; double-check defensively.
        if peer_id_of(&conn) != Some(to.id) {
            conn.close(1u32.into(), b"identity mismatch");
            return Err(refused("identity mismatch".into()));
        }
        let pooled = self.remember(to.id, to.addr, conn.clone());
        // The peer may open streams towards us over this same connection
        // (e.g. a NAT'd peer that only ever dials out).
        let peer = Peer {
            id: to.id,
            addr: to.addr,
        };
        let me = self.me.clone();
        tokio::spawn(serve_connection(
            me,
            self.handler.clone(),
            peer,
            conn.clone(),
        ));
        if let Some(me) = self.me.upgrade()
            && self.cfg.max_paths > 1
        {
            tokio::spawn(async move {
                me.add_paths(&conn).await;
                let me = Arc::downgrade(&me);
                watch_paths(me, conn, true).await;
            });
        }
        Ok(pooled)
    }

    /// Asks peers we are connected to whether they are connected to `to` too; one that is has it dial us while we dial it, so that
    /// each router sees an outgoing packet first. Whoever gets through, the connection serves both. This cannot work when both
    /// sides are behind routers that give every destination another port ("symmetric" NAT).
    async fn punch(&self, to: &Contact) -> Option<Pooled> {
        const ASK: usize = 8;
        let helpers: Vec<(NodeId, Pooled)> = {
            let conns = self.conns.lock().unwrap_or_else(|p| p.into_inner());
            conns
                .iter()
                .filter(|(id, _)| **id != to.id)
                .filter_map(|(id, l)| {
                    let live = l.iter().find(|p| p.conn.close_reason().is_none())?;
                    Some((*id, live.clone()))
                })
                .take(ASK)
                .collect()
        };
        let ask = |helper: Pooled| async move {
            // our address as the world sees it
            let me = self.ask(&helper, &Request::WhoAmI).await;
            let Some(Response::YouAre { addr }) = me else {
                return false;
            };
            let requester = Contact {
                id: self.id(),
                addr,
            };
            let punch = Request::Punch {
                target: to.id,
                requester,
            };
            matches!(self.ask(&helper, &punch).await, Some(Response::Ok))
        };
        let mut asked: futures::stream::FuturesUnordered<_> =
            helpers.into_iter().map(|(_, h)| ask(h)).collect();
        let mut found = false;
        while let Some(ok) = futures::StreamExt::next(&mut asked).await {
            if ok {
                found = true;
                break;
            }
        }
        if !found {
            return None;
        }
        // its packets are on their way: send ours, and take whichever connection stands first
        let until = Instant::now() + self.cfg.connect_timeout;
        let ours = self.dial_directly(to);
        tokio::pin!(ours);
        let mut tick = tokio::time::interval(Duration::from_millis(25));
        let mut dialling = true;
        while Instant::now() < until {
            tokio::select! {
                r = &mut ours, if dialling => {
                    dialling = false;
                    if let Ok(conn) = r {
                        self.punched.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return Some(conn);
                    }
                }
                _ = tick.tick() => {
                    if let Some(conn) = self.cached(&to.id) {
                        self.punched.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return Some(conn);
                    }
                }
            }
        }
        None
    }

    /// One request over a given connection, for the node's own housekeeping.
    async fn ask(&self, over: &Pooled, req: &Request) -> Option<Response> {
        let payload = proto::encode(req).ok()?;
        let answer = self.exchange(&over.conn, &payload);
        let bytes = tokio::time::timeout(Duration::from_secs(2), answer)
            .await
            .ok()?
            .ok()?;
        proto::decode(&bytes).ok()
    }

    /// Connections that needed the help of another peer to come about.
    pub fn punched_connections(&self) -> u64 {
        self.punched.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Where `peer` can reach this node besides the address it used. Private addresses are told only to peers that are on a private
    /// network themselves as we see them, so nobody outside learns what a home network looks like.
    fn reachable_at(&self, peer: SocketAddr) -> Vec<SocketAddr> {
        let port = self.local_addr().port();
        let bound = self.local_addr().ip();
        let mut out = self.cfg.also_at.clone();
        if bound.is_unspecified() {
            out.extend(
                interfaces()
                    .into_iter()
                    .filter(|(ip, _)| is_public(*ip) || !is_public(peer.ip()))
                    .filter(|(ip, _)| ip.is_loopback() == peer.ip().is_loopback())
                    .map(|(ip, _)| SocketAddr::new(ip, port)),
            );
        }
        out.truncate(16);
        out
    }

    /// Opens further network paths for a connection this node dialled.
    async fn add_paths(&self, conn: &noq::Connection) {
        let Some(used) = remote_of(conn) else { return };
        if conn.handshake_confirmed().await.is_err() || !conn.is_multipath_enabled() {
            return;
        }
        let over = Pooled {
            conn: conn.clone(),
            addr: used,
            inflight: Default::default(),
        };
        let theirs = match self.ask(&over, &Request::Addresses).await {
            Some(Response::Addresses(a)) => a,
            _ => Vec::new(),
        };
        if let Some(id) = peer_id_of(conn)
            && !theirs.is_empty()
        {
            let mut known = self.elsewhere.lock().unwrap_or_else(|p| p.into_inner());
            if known.len() < 4096 || known.contains_key(&id) {
                known.insert(id, theirs.iter().copied().take(16).collect());
            }
        }
        let from = open_paths(conn)
            .first()
            .and_then(|p| p.local_ip().ok().flatten())
            .or_else(|| source_for(used));
        let ours = match self.local_addr().ip() {
            ip if ip.is_unspecified() => interfaces(),
            ip => vec![(ip, 32)],
        };
        let mut open = open_paths(conn).len() as u32;
        for (remote, local) in routes(used, from, &theirs, &ours) {
            if open >= self.cfg.max_paths {
                break;
            }
            let route = noq::FourTuple::new(remote, local);
            let opening = conn.open_path_ensure(route, noq::PathStatus::Available);
            match tokio::time::timeout(self.cfg.connect_timeout, opening).await {
                Ok(Ok(_)) => {
                    open += 1;
                    tracing::debug!(%remote, ?local, "another path is open");
                }
                Ok(Err(e)) => tracing::debug!(%remote, ?local, "no path: {e}"),
                Err(_) => tracing::debug!(%remote, ?local, "no path: no answer"),
            }
        }
    }

    /// For every open path to `id`: the peer's address, our address if known, and the bytes sent and received over it.
    pub fn paths(&self, id: &NodeId) -> Vec<(SocketAddr, Option<IpAddr>, u64, u64)> {
        let conns = self.conns.lock().unwrap_or_else(|p| p.into_inner());
        conns
            .get(id)
            .into_iter()
            .flatten()
            .flat_map(|p| {
                open_paths(&p.conn).into_iter().filter_map(|path| {
                    let st = path.stats();
                    Some((
                        path.remote_address().ok()?,
                        path.local_ip().ok()?,
                        st.udp_tx.bytes,
                        st.udp_rx.bytes,
                    ))
                })
            })
            .collect()
    }

    async fn exchange(&self, conn: &noq::Connection, payload: &[u8]) -> Result<Vec<u8>> {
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
        self.request_with(to, req, Effort::Full).await
    }

    /// [`request`](Self::request) to a peer known only from hearsay: one try, a short wait, no help from others.
    pub async fn probe(&self, to: &Contact, req: &Request) -> Result<Response> {
        self.request_with(to, req, Effort::Probe).await
    }

    /// [`probe`](Self::probe), and when the peer says that it is asked too much, again after the time it names, for as long as
    /// `patience` lasts.
    pub async fn probe_patiently(
        &self,
        to: &Contact,
        req: &Request,
        patience: Duration,
    ) -> Result<Response> {
        let started = Instant::now();
        loop {
            let r = self.probe(to, req).await;
            match r {
                Ok(Response::Busy { retry_ms }) => {
                    let wait = Duration::from_millis(u64::from(retry_ms).max(20));
                    if started.elapsed() + wait > patience {
                        return r;
                    }
                    tokio::time::sleep(wait).await;
                }
                _ => return r,
            }
        }
    }

    async fn request_with(&self, to: &Contact, req: &Request, effort: Effort) -> Result<Response> {
        let (tries, limit) = match effort {
            Effort::Full => (2, self.cfg.request_timeout),
            Effort::Probe => (1, self.cfg.request_timeout.min(Duration::from_secs(3))),
        };
        let payload = proto::encode(req)?;
        let started = Instant::now();
        let mut last_err = Error::Closed;
        for attempt in 0..tries {
            let mut used = None;
            let result = tokio::time::timeout(limit, async {
                let pooled = self.connect(to, effort).await?;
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
    endpoint: noq::Endpoint,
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
            let Some(addr) = remote_of(&conn) else { return };
            if let Some(n) = node.upgrade() {
                n.accepted
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                n.peers.touch(id, addr);
                n.reached(&Contact { id, addr }, true);
                n.remember(id, addr, conn.clone());
            }
            if conn.is_multipath_enabled() {
                tokio::spawn(watch_paths(node.clone(), conn.clone(), false));
            }
            serve_connection(node.clone(), handler, Peer { id, addr }, conn.clone()).await;
            if let Some(n) = node.upgrade() {
                n.forget(&id, Some(conn.stable_id()));
            }
        });
    }
}

async fn serve_connection(
    node: std::sync::Weak<Node>,
    handler: Arc<dyn Handler>,
    peer: Peer,
    conn: noq::Connection,
) {
    while let Ok((send, recv)) = conn.accept_bi().await {
        tokio::spawn(serve_stream(
            node.clone(),
            handler.clone(),
            peer,
            send,
            recv,
        ));
    }
}

async fn serve_stream(
    node: std::sync::Weak<Node>,
    handler: Arc<dyn Handler>,
    peer: Peer,
    mut send: noq::SendStream,
    mut recv: noq::RecvStream,
) {
    let Ok(bytes) = recv.read_to_end(MAX_FRAME).await else {
        return;
    };
    let resp = match proto::decode::<Request>(&bytes) {
        // about the connection itself, so not a matter for the handler
        Ok(Request::Addresses) => Response::Addresses(
            node.upgrade()
                .map_or(Vec::new(), |n| n.reachable_at(peer.addr)),
        ),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn at(s: &str) -> SocketAddr {
        s.parse().unwrap()
    }

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn further_routes_prefer_shared_networks_and_use_each_interface_once() {
        let ours = [
            (ip("127.0.0.1"), 8),
            (ip("192.168.1.5"), 24),
            (ip("10.0.0.5"), 24),
        ];
        // reached over the internet, but we share a network with it as well
        let got = routes(
            at("203.0.113.9:400"),
            Some(ip("192.168.1.5")),
            &[at("203.0.113.9:400"), at("10.0.0.7:400"), at("[::1]:400")],
            &ours,
        );
        assert_eq!(got, [(at("10.0.0.7:400"), Some(ip("10.0.0.5")))]);
        // nothing told: the second interface tries the known address
        let got = routes(at("203.0.113.9:400"), Some(ip("192.168.1.5")), &[], &ours);
        assert_eq!(got, [(at("203.0.113.9:400"), Some(ip("10.0.0.5")))]);
        // an address in no network of ours is tried from wherever the system sends it
        let got = routes(
            at("203.0.113.9:400"),
            None,
            &[at("198.51.100.1:7")],
            &ours[..1],
        );
        assert_eq!(got, [(at("198.51.100.1:7"), None)]);
    }

    #[test]
    fn private_shared_and_local_addresses_are_not_public() {
        for a in [
            "10.1.1.1",
            "192.168.0.1",
            "172.20.0.1",
            "100.64.0.1",
            "127.0.0.1",
            "169.254.1.1",
            "::1",
            "fe80::1",
            "fd00::1",
        ] {
            assert!(!is_public(ip(a)), "{a}");
        }
        for a in ["8.8.8.8", "100.128.0.1", "2606:4700::1"] {
            assert!(is_public(ip(a)), "{a}");
        }
        assert!(same_net(ip("10.0.0.1"), ip("10.0.0.200"), 24));
        assert!(!same_net(ip("10.0.0.1"), ip("10.0.1.1"), 24));
        assert!(same_net(ip("10.0.0.1"), ip("99.0.1.1"), 0));
        assert!(!same_net(ip("::1"), ip("0.0.0.1"), 0));
    }
}
