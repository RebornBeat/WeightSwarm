//! The serving side of a node: answers peers' requests, gated by
//! reciprocity and shaped by the upload budget.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use async_trait::async_trait;
use ws_core::{Error, ObjectId, Result};
use ws_net::dht::{Dht, now_unix};
use ws_net::{Handler, Node, NodeId, Peer, PriorReply, Request, Response, TelemetryReport};
use ws_store::{ObjectSource, ObjectStore};

use crate::fragstore::FragmentStore;
use crate::ledger::{Class, Ledger, Shaper};
use crate::plan::{CommitmentBook, SignedPlan, TrustPolicy};
use crate::trust::Credential;

/// Signed erasure plans on disk: `plans/<manifest>.json`.
pub struct PlanStore {
    dir: PathBuf,
}

impl PlanStore {
    pub fn open(home: &Path) -> Result<Self> {
        let dir = home.join("plans");
        std::fs::create_dir_all(&dir)?;
        Ok(PlanStore { dir })
    }

    pub fn save(&self, plan: &SignedPlan) -> Result<()> {
        let path = self.dir.join(format!("{}.json", plan.plan.manifest));
        let tmp = self.dir.join(format!(".{}.tmp", plan.plan.manifest));
        std::fs::write(&tmp, serde_json::to_vec(plan)?)?;
        std::fs::rename(tmp, path)?;
        Ok(())
    }

    pub fn load(&self, manifest: &ObjectId) -> Result<Option<SignedPlan>> {
        match std::fs::read(self.dir.join(format!("{manifest}.json"))) {
            Ok(b) => Ok(Some(serde_json::from_slice(&b)?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn load_all(&self) -> Result<Vec<SignedPlan>> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(&self.dir)?.flatten() {
            if e.path().extension().and_then(|x| x.to_str()) == Some("json")
                && let Ok(b) = std::fs::read(e.path())
                && let Ok(p) = serde_json::from_slice::<SignedPlan>(&b)
            {
                out.push(p);
            }
        }
        Ok(out)
    }
}

pub struct ServiceConfig {
    /// Minimum distinct reporters before a prior is published (k-anonymity).
    pub telemetry_min_reporters: usize,
    /// Reports accepted per peer per minute.
    pub telemetry_rate_per_min: u32,
    /// Total bytes of fragments this node agrees to store for others.
    pub fragment_budget: u64,
    /// Total bytes of replicated whole chunks this node accepts from peers.
    pub replica_budget: u64,
    /// Packages, places and files about which statements are kept for others.
    pub shelf_keys: usize,
    /// Per-peer request rate limit applied to every handler.
    pub rate: crate::ratelimit::RateConfig,
}

impl Default for ServiceConfig {
    fn default() -> Self {
        ServiceConfig {
            fragment_budget: 50 << 30,
            replica_budget: 20 << 30,
            shelf_keys: 50_000,
            telemetry_min_reporters: 5,
            telemetry_rate_per_min: 120,
            rate: Default::default(),
        }
    }
}

/// How often each chunk has been requested from this node: the signal for
/// replicating popular objects further.
#[derive(Default)]
pub struct DemandTracker {
    counts: Mutex<std::collections::HashMap<ObjectId, u64>>,
}

impl DemandTracker {
    pub fn record(&self, id: &ObjectId) {
        *self
            .counts
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(*id)
            .or_default() += 1;
    }

    /// The `n` most-requested chunks with at least `min` requests.
    pub fn hottest(&self, n: usize, min: u64) -> Vec<(ObjectId, u64)> {
        let mut v: Vec<(ObjectId, u64)> = self
            .counts
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter(|(_, c)| **c >= min)
            .map(|(k, c)| (*k, *c))
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(n);
        v
    }

    /// Halves every count so demand reflects the recent past, not history.
    pub fn decay(&self) {
        let mut m = self.counts.lock().unwrap_or_else(|p| p.into_inner());
        m.retain(|_, c| {
            *c /= 2;
            *c > 0
        });
    }
}

pub struct Service {
    pub dht: Arc<Dht>,
    pub store: ObjectStore,
    local: std::sync::RwLock<Vec<Arc<dyn ObjectSource>>>,
    pub shelf: crate::shelf::Shelf,
    pub frags: FragmentStore,
    pub plans: PlanStore,
    pub commitments: Arc<CommitmentBook>,
    pub trust: TrustPolicy,
    pub ledger: Arc<Ledger>,
    pub shaper: Arc<Shaper>,
    pub cfg: ServiceConfig,
    limiter: crate::ratelimit::RateLimiter,
    /// Requests answered, and requests refused by the rate limiter (for metrics).
    pub requests_handled: std::sync::atomic::AtomicU64,
    pub requests_limited: std::sync::atomic::AtomicU64,
    node: OnceLock<Weak<Node>>,
    announce_pending: Arc<std::sync::Mutex<std::collections::HashSet<ObjectId>>>,
    pub provider_ttl: u32,
    pub demand: DemandTracker,
    summary_cache: Mutex<Option<(std::time::Instant, Vec<u8>)>>,
    telemetry: Mutex<ws_telemetry::Aggregator>,
    usage: Mutex<ws_telemetry::UsageBook>,
    telemetry_rate: Mutex<std::collections::HashMap<NodeId, (std::time::Instant, u32)>>,
    /// Per-process salt so stored reporter tags are not raw node ids.
    telemetry_salt: [u8; 16],
    replica_bytes: std::sync::atomic::AtomicU64,
}

impl Service {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dht: Arc<Dht>,
        store: ObjectStore,
        local: Vec<Arc<dyn ObjectSource>>,
        frags: FragmentStore,
        plans: PlanStore,
        commitments: Arc<CommitmentBook>,
        trust: TrustPolicy,
        ledger: Arc<Ledger>,
        shaper: Arc<Shaper>,
        cfg: ServiceConfig,
    ) -> Result<Self> {
        let cfg_min = cfg.telemetry_min_reporters;
        let shelf = crate::shelf::Shelf::open(store.root(), dht.local().id, cfg.shelf_keys)?;
        Ok(Service {
            shelf,
            limiter: crate::ratelimit::RateLimiter::new(cfg.rate),
            requests_handled: Default::default(),
            requests_limited: Default::default(),
            dht,
            store,
            local: std::sync::RwLock::new(local),
            frags,
            plans,
            commitments,
            trust,
            ledger,
            shaper,
            cfg,
            node: OnceLock::new(),
            announce_pending: Default::default(),
            provider_ttl: 3600,
            demand: DemandTracker::default(),
            replica_bytes: Default::default(),
            summary_cache: Mutex::new(None),
            telemetry: Mutex::new(ws_telemetry::Aggregator::new(cfg_min)),
            usage: Mutex::new(ws_telemetry::UsageBook::new(cfg_min)),
            telemetry_rate: Default::default(),
            telemetry_salt: rand_salt(),
        })
    }

    /// The sources chunks are served from.
    pub fn local(&self) -> Vec<Arc<dyn ObjectSource>> {
        self.local.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Looks again at what is stored: models imported since the start, by this process or another, are then served as well.
    pub fn reload_local(&self) -> Result<()> {
        let now = ws_store::local_sources(&self.store)?;
        *self.local.write().unwrap_or_else(|p| p.into_inner()) = now;
        Ok(())
    }

    fn put_statements(&self, peer: Peer, key: ObjectId, body: &[u8]) -> Response {
        if body.len() > crate::shelf::MAX_DELIVERY {
            return Response::Error("too much at once".into());
        }
        if self.ledger.class_of(&peer.id, now_unix()) == Class::Denied {
            return Response::Denied("sender has been denied service".into());
        }
        let Ok(list) = serde_json::from_slice(body) else {
            return Response::Error("not statements".into());
        };
        match self.shelf.put(key, list) {
            Ok(_) => Response::Ok,
            Err(e) => Response::Denied(e.to_string()),
        }
    }

    pub fn attach(&self, node: &Arc<Node>) {
        let _ = self.node.set(Arc::downgrade(node));
    }

    /// Adds a verified plan to the commitment book and persists it.
    pub fn accept_plan(&self, plan: &SignedPlan) -> Result<usize> {
        let n = self.commitments.add(plan, &self.trust)?;
        self.plans.save(plan)?;
        Ok(n)
    }

    /// Reads a whole verified chunk from the local sources.
    pub async fn read_local_chunk(&self, id: &ObjectId, len_hint: u32) -> Option<bytes::Bytes> {
        for s in self.local() {
            if !s.contains(id) {
                continue;
            }
            if let Ok(Some(b)) = s.fetch(id, len_hint).await {
                if ObjectId::of(&b) == *id {
                    return Some(b);
                }
                s.report_corrupt(id).await;
            }
        }
        None
    }

    /// Advertises this node as a source of the signed plan for `manifest`,
    /// so the plan survives the publisher going offline.
    fn announce_plan_holder(&self, manifest: ObjectId) {
        let Some(node) = self.node.get().and_then(Weak::upgrade) else {
            return;
        };
        let (dht, ttl) = (self.dht.clone(), self.provider_ttl);
        tokio::spawn(async move {
            dht.announce(&node, &manifest, ws_net::ProviderKind::Whole, ttl)
                .await;
        });
    }

    /// Announces the fragments we hold for `chunk`, coalescing bursts of
    /// puts into one announcement.
    fn schedule_fragment_announce(&self, chunk: ObjectId) {
        if !self
            .announce_pending
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(chunk)
        {
            return;
        }
        let Some(node) = self.node.get().and_then(Weak::upgrade) else {
            return;
        };
        let (dht, frags, ttl) = (self.dht.clone(), self.frags.clone(), self.provider_ttl);
        let pending = self.announce_pending.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            pending
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&chunk);
            let idx = tokio::task::spawn_blocking(move || frags.indexes(&chunk)).await;
            if let Ok(Ok(idx)) = idx
                && !idx.is_empty()
            {
                dht.announce(&node, &chunk, ws_net::ProviderKind::Fragments(idx), ttl)
                    .await;
            }
        });
    }

    /// Admission for a transfer of about `estimate` bytes. The hold keeps
    /// concurrent requests from jointly overdrawing the peer's allowance.
    fn admit(
        &self,
        peer: &Peer,
        estimate: u64,
    ) -> std::result::Result<(Class, crate::ledger::Reservation<'_>), Response> {
        let hold = self.ledger.reserve(peer.id, estimate);
        match self.ledger.class_of(&peer.id, now_unix()) {
            Class::Denied => Err(Response::Denied(
                "share ratio exhausted; contribute storage/bandwidth to continue".into(),
            )),
            c => Ok((c, hold)),
        }
    }

    async fn serve_chunk(&self, peer: Peer, id: ObjectId) -> Response {
        let (class, _hold) = match self.admit(&peer, ws_core::chunker::AVG_CHUNK as u64) {
            Ok(c) => c,
            Err(r) => return r,
        };
        let Some(data) = self.read_local_chunk(&id, 0).await else {
            return Response::NotFound;
        };
        self.shaper.wait(class, data.len() as u64).await;
        self.ledger
            .record_served(peer.id, data.len() as u64, now_unix());
        self.demand.record(&id);
        Response::Chunk(data.to_vec())
    }

    async fn serve_fragment(&self, peer: Peer, chunk: ObjectId, index: u16) -> Response {
        let (class, _hold) = match self.admit(&peer, 16 * 1024) {
            Ok(c) => c,
            Err(r) => return r,
        };
        let frags = self.frags.clone();
        let got = tokio::task::spawn_blocking(move || frags.get(&chunk, index)).await;
        let Ok(Ok(Some(f))) = got else {
            return Response::NotFound;
        };
        self.shaper.wait(class, f.data.len() as u64).await;
        self.ledger
            .record_served(peer.id, f.data.len() as u64, now_unix());
        Response::Fragment(Box::new(f))
    }

    /// Our availability summary, rebuilt at most every 30 seconds.
    async fn summary(&self) -> Response {
        const TTL: std::time::Duration = std::time::Duration::from_secs(30);
        if let Some((at, bytes)) = self
            .summary_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            && at.elapsed() < TTL
        {
            return Response::Summary(bytes.clone());
        }
        let store = self.store.clone();
        let built = tokio::task::spawn_blocking(move || -> Option<Vec<u8>> {
            let ids: Vec<ObjectId> = store
                .list_objects()
                .ok()?
                .into_iter()
                .map(|(i, _, _)| i)
                .collect();
            let s = crate::bloom::Summary::from_ids(ids.iter(), 0.01);
            postcard::to_allocvec(&s).ok()
        })
        .await;
        match built {
            Ok(Some(bytes)) => {
                *self.summary_cache.lock().unwrap_or_else(|p| p.into_inner()) =
                    Some((std::time::Instant::now(), bytes.clone()));
                Response::Summary(bytes)
            }
            _ => Response::Error("could not build summary".into()),
        }
    }

    /// Counts `n` reports of a peer; false when that is more than it may send in a minute.
    fn within_rate(&self, peer: Peer, n: usize) -> bool {
        let mut rate = self
            .telemetry_rate
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let e = rate
            .entry(peer.id)
            .or_insert((std::time::Instant::now(), 0));
        if e.0.elapsed() > std::time::Duration::from_secs(60) {
            *e = (std::time::Instant::now(), 0);
        }
        if e.1 as usize + n > self.cfg.telemetry_rate_per_min as usize {
            return false;
        }
        e.1 += n as u32;
        true
    }

    /// One vote per authenticated node, under a name only this node can connect with it.
    fn pseudonym(&self, peer: Peer) -> String {
        let mut h = blake3::Hasher::new();
        h.update(&self.telemetry_salt);
        h.update(&peer.id.0);
        hex::encode(&h.finalize().as_bytes()[..12])
    }

    fn submit_usage(&self, peer: Peer, model: ObjectId, usage: ws_telemetry::Usage) -> Response {
        if !self.within_rate(peer, 1) {
            return Response::Busy { retry_ms: 60_000 };
        }
        let reporter = self.pseudonym(peer);
        let mut book = self.usage.lock().unwrap_or_else(|p| p.into_inner());
        if book.submit(*model.as_bytes(), reporter, usage) {
            Response::Ok
        } else {
            Response::Error("not taken".into())
        }
    }

    fn usage_of(&self, model: ObjectId) -> Response {
        // the noise is the same for everyone who asks, so asking often does not average it away
        let mut h = blake3::Hasher::new();
        h.update(&self.telemetry_salt);
        h.update(model.as_bytes());
        let seed = u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().expect("8 bytes"));
        let book = self.usage.lock().unwrap_or_else(|p| p.into_inner());
        Response::Usage(
            book.publish(model.as_bytes(), seed)
                .map(|(n, u)| (n as u32, u)),
        )
    }

    fn submit_reports(&self, peer: Peer, reports: Vec<TelemetryReport>) -> Response {
        const MAX_BATCH: usize = 64;
        if reports.len() > MAX_BATCH {
            return Response::Error(format!("at most {MAX_BATCH} reports per request"));
        }
        if !self.within_rate(peer, reports.len()) {
            return Response::Busy { retry_ms: 60_000 };
        }
        let reporter = self.pseudonym(peer);
        let mut agg = self.telemetry.lock().unwrap_or_else(|p| p.into_inner());
        let mut accepted = 0;
        for r in reports {
            if !ws_telemetry::Measurement::METRICS.contains(&r.metric.as_str())
                || !r.value.is_finite()
                || !(0.0..=1e12).contains(&r.value)
                || r.key.iter().any(|f| f.len() > 128)
            {
                continue;
            }
            let [
                family,
                model_core,
                target,
                capsule,
                hardware,
                runtime,
                workload,
            ] = r.key;
            agg.submit(ws_telemetry::Report {
                reporter: reporter.clone(),
                key: ws_telemetry::ProfileKey {
                    family,
                    model_core,
                    target,
                    capsule,
                    hardware,
                    runtime,
                    workload,
                },
                metric: r.metric,
                value: r.value,
            });
            accepted += 1;
        }
        if accepted == 0 {
            Response::Error("no valid reports".into())
        } else {
            Response::Ok
        }
    }

    fn prior(&self, key: [String; 7], metric: String) -> Response {
        let [
            family,
            model_core,
            target,
            capsule,
            hardware,
            runtime,
            workload,
        ] = key;
        let k = ws_telemetry::ProfileKey {
            family,
            model_core,
            target,
            capsule,
            hardware,
            runtime,
            workload,
        };
        let p = self
            .telemetry
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .publish(&k, &metric);
        Response::Prior(p.map(|p| PriorReply {
            level: p.level as u8,
            reporters: p.reporters as u32,
            median: p.median,
            p25: p.p25,
            p75: p.p75,
            rejected_outliers: p.rejected_outliers as u32,
        }))
    }

    async fn put_chunk(&self, peer: Peer, id: ObjectId, data: Vec<u8>) -> Response {
        if self.ledger.class_of(&peer.id, now_unix()) == Class::Denied {
            return Response::Denied("sender has been denied service".into());
        }
        if data.len() > ws_core::chunker::MAX_CHUNK || ObjectId::of(&data) != id {
            self.ledger.record_corrupt(peer.id, now_unix());
            return Response::Denied("data does not hash to the claimed id".into());
        }
        let len = data.len() as u64;
        let used = self
            .replica_bytes
            .load(std::sync::atomic::Ordering::Relaxed);
        if used + len > self.cfg.replica_budget {
            return Response::Busy { retry_ms: 60_000 };
        }
        let store = self.store.clone();
        match tokio::task::spawn_blocking(move || store.put_trusted(&id, &data)).await {
            Ok(Ok(new)) => {
                if new {
                    self.replica_bytes
                        .fetch_add(len, std::sync::atomic::Ordering::Relaxed);
                }
                if let Some(node) = self.node.get().and_then(Weak::upgrade) {
                    let (dht, ttl) = (self.dht.clone(), self.provider_ttl);
                    tokio::spawn(async move {
                        dht.announce(&node, &id, ws_net::ProviderKind::Whole, ttl)
                            .await;
                    });
                }
                Response::Ok
            }
            Ok(Err(e)) => Response::Error(e.to_string()),
            Err(e) => Response::Error(e.to_string()),
        }
    }

    async fn put_fragment(&self, peer: Peer, f: ws_erasure::Fragment) -> Response {
        // Only fragments covered by a trusted plan are stored: the plan is
        // the commitment that makes junk detectable.
        let chunk_of = f.chunk;
        let Some(c) = self.commitments.get(&f.chunk) else {
            return Response::Denied("no trusted plan covers this chunk".into());
        };
        if !f.verify(&c) {
            self.ledger.record_corrupt(peer.id, now_unix());
            return Response::Denied("fragment fails its commitment".into());
        }
        let frags = self.frags.clone();
        let budget = self.cfg.fragment_budget;
        let res = tokio::task::spawn_blocking(move || {
            if frags.bytes().unwrap_or(0) + f.data.len() as u64 > budget {
                return Err(Error::Store("fragment budget exhausted".into()));
            }
            frags.put(&f, Some(&c))
        })
        .await;
        match res {
            Ok(Ok(_)) => {
                self.schedule_fragment_announce(chunk_of);
                Response::Ok
            }
            Ok(Err(Error::Store(_))) => Response::Busy { retry_ms: 60_000 },
            Ok(Err(e)) => Response::Error(e.to_string()),
            Err(e) => Response::Error(e.to_string()),
        }
    }
}

#[async_trait]
impl Handler for Service {
    async fn handle(&self, peer: Peer, req: Request) -> Response {
        use std::sync::atomic::Ordering::Relaxed;
        if let Err(wait) = self.limiter.check(&peer.id, request_cost(&req)) {
            self.requests_limited.fetch_add(1, Relaxed);
            return Response::Busy {
                retry_ms: wait.as_millis().clamp(1, 60_000) as u32,
            };
        }
        self.requests_handled.fetch_add(1, Relaxed);
        if let Some(r) = self.dht.handle(peer, &req) {
            return r;
        }
        match req {
            Request::Ping { nonce } => Response::Pong { nonce },
            Request::WhoAmI => Response::YouAre { addr: peer.addr },
            Request::GetChunk { id } => self.serve_chunk(peer, id).await,
            Request::GetFragment { chunk, index } => self.serve_fragment(peer, chunk, index).await,
            Request::Have { ids } => {
                if ids.len() > 4096 {
                    return Response::Error("too many ids".into());
                }
                let local = self.local();
                Response::Have(
                    ids.iter()
                        .map(|id| local.iter().any(|s| s.contains(id)))
                        .collect(),
                )
            }
            Request::GetManifest { root } if self.store.is_private(&root) => Response::NotFound,
            Request::GetManifest { root } => {
                match self.store.load_envelope(&root).and_then(|e| e.to_json()) {
                    Ok(b) => Response::Manifest(b),
                    Err(_) => Response::NotFound,
                }
            }
            Request::GetPlan { manifest } => match self.plans.load(&manifest) {
                Ok(Some(p)) => serde_json::to_vec(&p)
                    .map_or_else(|e| Response::Error(e.to_string()), Response::Plan),
                _ => Response::NotFound,
            },
            Request::PutPlan { plan } => match serde_json::from_slice::<SignedPlan>(&plan) {
                Ok(p) => match self.accept_plan(&p) {
                    Ok(_) => {
                        // we can now serve this plan to others: say so
                        self.announce_plan_holder(p.plan.manifest);
                        Response::Ok
                    }
                    Err(e) => Response::Denied(e.to_string()),
                },
                Err(e) => Response::Error(e.to_string()),
            },
            // what this node believes itself is part of the answer: whoever has a package knows about it
            Request::GetStatements { key } => Response::Statements(self.shelf.answer(
                &key,
                if self.store.is_private(&key) {
                    Default::default()
                } else {
                    self.store.statements(&key)
                },
            )),
            Request::GetCatalogue { after } => {
                Response::Catalogue(self.shelf.packages(after, crate::shelf::CATALOGUE))
            }
            Request::PutStatements { key, body } => self.put_statements(peer, key, &body),
            Request::GetSummary => self.summary().await,
            Request::SubmitReports { reports } => self.submit_reports(peer, reports),
            Request::GetPrior { key, metric } => self.prior(key, metric),
            Request::SubmitUsage { model, usage } => self.submit_usage(peer, model, usage),
            Request::GetUsage { model } => self.usage_of(model),
            Request::PutChunk { id, data } => self.put_chunk(peer, id, data).await,
            Request::PutFragment { fragment } => self.put_fragment(peer, *fragment).await,
            Request::Present { credential } => match Credential::from_bytes(&credential) {
                Ok(c) => match self.ledger.present(peer.id, &c, now_unix()) {
                    Ok(_) => Response::Ok,
                    Err(e) => Response::Denied(e.to_string()),
                },
                Err(e) => Response::Error(e.to_string()),
            },
            Request::Challenge {
                chunk,
                index,
                nonce,
            } => {
                let frags = self.frags.clone();
                match tokio::task::spawn_blocking(move || frags.get(&chunk, index)).await {
                    Ok(Ok(Some(f))) => Response::Proof {
                        fragment: Box::new(f),
                        nonce,
                    },
                    _ => Response::NotFound,
                }
            }
            Request::Punch { target, requester } => {
                let Some(node) = self.node.get().and_then(Weak::upgrade) else {
                    return Response::Error("not ready".into());
                };
                // Only forward to nodes we hold a live connection to.
                match node.known_contact(&target) {
                    Some(t) => match node.request(&t, &Request::PunchNotify { requester }).await {
                        Ok(_) => Response::Ok,
                        Err(_) => Response::NotFound,
                    },
                    None => Response::NotFound,
                }
            }
            Request::PunchNotify { requester } => {
                let Some(node) = self.node.get().and_then(Weak::upgrade) else {
                    return Response::Error("not ready".into());
                };
                // Dial the requester immediately: simultaneous outbound
                // packets open the NAT pinhole in both directions.
                tokio::spawn(async move {
                    let _ = node.request(&requester, &Request::Ping { nonce: 0 }).await;
                });
                Response::Ok
            }
            _ => Response::Error("unsupported request".into()),
        }
    }
}

fn rand_salt() -> [u8; 16] {
    use rand_core::{OsRng, RngCore};
    let mut s = [0u8; 16];
    OsRng.fill_bytes(&mut s);
    s
}

/// Tokens a request spends from its sender's bucket: what it costs this node to answer it.
fn request_cost(req: &Request) -> f64 {
    match req {
        Request::Ping { .. } | Request::WhoAmI => 1.0,
        // looked up in memory, and needed for every chunk of a model by everybody who has it
        Request::FindNode { .. } | Request::FindProviders { .. } | Request::AddProvider { .. } => {
            1.0
        }
        // bulk transfers are also shaped by the upload shaper; this stops request floods
        // (kept cheap so a fast LAN peer can pull a model; the shaper and budgets bound the bytes)
        Request::GetChunk { .. } | Request::GetFragment { .. } => 1.0,
        Request::PutChunk { .. } | Request::PutFragment { .. } => 2.0,
        // each of these reads or writes a document, signs, hashes or fans out
        Request::GetManifest { .. }
        | Request::GetPlan { .. }
        | Request::PutPlan { .. }
        | Request::GetSummary
        | Request::Challenge { .. }
        | Request::Present { .. }
        | Request::SubmitReports { .. }
        | Request::GetPrior { .. }
        | Request::SubmitUsage { .. }
        | Request::GetUsage { .. }
        | Request::GetStatements { .. }
        | Request::GetCatalogue { .. }
        | Request::PutStatements { .. }
        | Request::Punch { .. } => 5.0,
        Request::Have { ids } => 1.0 + ids.len() as f64 / 256.0,
        // DHT traffic and anything else
        _ => 2.0,
    }
}
