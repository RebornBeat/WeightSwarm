//! The `Swarm` facade: one running node with its stores, DHT, service,
//! ledger and sources.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use futures::stream::StreamExt;
use tokio::task::JoinHandle;
use ws_core::signing::Envelope;
use ws_core::{Error, Manifest, ObjectId, Result};
use ws_erasure::{Fragment, Params};
use ws_net::dht::{Dht, LookupOptions, now_unix, reannounce_interval};
use ws_net::{Contact, Identity, Node, NodeConfig, ProviderKind, Request, Response};
use ws_store::{ObjectSource, ObjectStore};

use crate::fragstore::FragmentStore;
use crate::lan::{Lan, LanConfig};
use crate::ledger::{Ledger, LedgerConfig, Shaper};
use crate::placement::{assign_fragments, holders_of_whole};
use crate::plan::{CommitmentBook, SignedPlan, TrustPolicy, build_plan};
use crate::service::{PlanStore, Service, ServiceConfig};
use crate::source::{FetchConfig, SwarmSource};
use crate::trust::Credential;

pub struct SwarmConfig {
    pub listen: SocketAddr,
    pub home: PathBuf,
    pub trust: TrustPolicy,
    pub ledger: LedgerConfig,
    pub upload_bps: u64,
    pub limited_bps: u64,
    /// Fraction of upload bandwidth left while a local inference session runs.
    pub inference_fraction: f64,
    pub fetch: FetchConfig,
    pub service: ServiceConfig,
    pub provider_ttl: u32,
    pub lan: Option<LanConfig>,
    pub credential: Option<Credential>,
    pub node: NodeConfig,
    /// Strict-privacy mode turns this off: nothing is submitted or fetched.
    pub telemetry_enabled: bool,
}

impl SwarmConfig {
    pub fn new(home: PathBuf, trust: TrustPolicy) -> Self {
        SwarmConfig {
            listen: "0.0.0.0:0".parse().unwrap(),
            home,
            trust,
            ledger: LedgerConfig::default(),
            upload_bps: u64::MAX / 4,
            limited_bps: 2 << 20,
            inference_fraction: 0.25,
            fetch: FetchConfig::default(),
            service: ServiceConfig::default(),
            provider_ttl: 3600,
            lan: None,
            credential: None,
            node: NodeConfig::default(),
            telemetry_enabled: true,
        }
    }
}

pub struct Swarm {
    pub node: Arc<Node>,
    pub dht: Arc<Dht>,
    pub service: Arc<Service>,
    pub store: ObjectStore,
    pub frags: FragmentStore,
    pub commitments: Arc<CommitmentBook>,
    pub ledger: Arc<Ledger>,
    pub shaper: Arc<Shaper>,
    pub lan: Option<Arc<Lan>>,
    summaries: Arc<crate::source::SummaryBook>,
    /// Fetch-path measurements shared by every source this swarm hands out.
    pub fetch_stats: Arc<crate::source::FetchStats>,
    fetch_cfg: FetchConfig,
    credential: Option<Credential>,
    provider_ttl: u32,
    /// Which nodes answered lately.
    pub(crate) reachable:
        std::sync::Mutex<std::collections::HashMap<ws_net::NodeId, (std::time::Instant, bool)>>,
    telemetry_enabled: bool,
    routing_path: std::path::PathBuf,
}

/// How many nodes keep the statements about one key.
const KEEPERS: usize = 8;

/// What a node does for the network on its own, besides answering requests.
#[derive(Clone, Copy, Debug)]
pub struct Upkeep {
    pub every: std::time::Duration,
    /// Chunks audited per round. Rounds walk through everything the node knows a commitment for.
    pub audit: usize,
    /// Fragments beyond the `k` needed that an object should keep; fewer triggers a repair. In percent of `k`
    /// (README §15.5 asks for 20).
    pub margin_percent: u32,
    /// Holders asked to prove that they still have what they announced, per round.
    pub challenges: usize,
    /// Most-requested chunks to spread further, once asked for `hot_demand` times.
    pub hot: usize,
    pub hot_demand: u64,
    pub hot_replicas: usize,
    /// Peers whose availability summaries are refreshed.
    pub summaries: usize,
}

impl Default for Upkeep {
    fn default() -> Self {
        Upkeep {
            every: std::time::Duration::from_secs(600),
            audit: 64,
            margin_percent: 20,
            challenges: 4,
            hot: 32,
            hot_demand: 8,
            hot_replicas: 4,
            summaries: 16,
        }
    }
}

/// What one round of [`Swarm::upkeep_once`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UpkeepReport {
    pub summaries: usize,
    pub audited: usize,
    pub healthy: usize,
    pub repaired_chunks: usize,
    pub fragments_placed: usize,
    pub unrecoverable: usize,
    pub challenged: usize,
    pub failed_challenges: usize,
    pub hot_copies: usize,
}

impl Swarm {
    /// One round of upkeep: refresh summaries, audit and repair the next slice of known objects, challenge some
    /// holders, spread what is in demand. `cursor` says where in the list of objects to continue and is advanced.
    pub async fn upkeep_once(&self, u: &Upkeep, cursor: &mut usize) -> UpkeepReport {
        let mut rep = UpkeepReport {
            summaries: self.exchange_summaries(u.summaries).await,
            ..Default::default()
        };
        let known = self.commitments.chunks();
        let n = u.audit.min(known.len());
        let slice: Vec<ObjectId> = (0..n).map(|i| known[(*cursor + i) % known.len()]).collect();
        if !known.is_empty() {
            *cursor = (*cursor + n) % known.len();
        }
        for chunk in &slice {
            let Some(c) = self.commitments.get(chunk) else {
                continue;
            };
            let margin = (i64::from(c.params.k) * i64::from(u.margin_percent)).div_euclid(100);
            // a code with less redundancy than the target cannot reach it: ask for all it has
            let margin = margin.min(i64::from(c.params.n) - i64::from(c.params.k));
            let r = self.repair(std::slice::from_ref(chunk), margin).await;
            rep.audited += r.audited;
            rep.healthy += r.healthy;
            rep.repaired_chunks += r.repaired_chunks;
            rep.fragments_placed += r.fragments_placed;
            rep.unrecoverable += r.unrecoverable.len();
        }
        for chunk in slice.iter().take(u.challenges) {
            if let Some((_, ok)) = self.challenge_a_provider(chunk).await {
                rep.challenged += 1;
                rep.failed_challenges += usize::from(!ok);
            }
        }
        rep.hot_copies = self
            .replicate_hot(u.hot, u.hot_demand, u.hot_replicas)
            .await;
        rep
    }

    /// Runs [`Self::upkeep_once`] until the task is dropped. Nodes start at different times and places in the list, so
    /// they do not all look at the same object; a repair that two nodes start at once places the same fragments twice at
    /// worst.
    pub fn start_upkeep(self: &Arc<Self>, u: Upkeep) -> JoinHandle<()> {
        let this = self.clone();
        tokio::spawn(async move {
            let id = this.node.id().0;
            let seed = u64::from_le_bytes(id[..8].try_into().expect("8 bytes"));
            let mut cursor = (seed % (1 << 20)) as usize;
            let jitter = u.every.mul_f64((seed % 1000) as f64 / 1000.0);
            tokio::time::sleep(jitter).await;
            loop {
                let started = std::time::Instant::now();
                let rep = this.upkeep_once(&u, &mut cursor).await;
                if rep.repaired_chunks + rep.unrecoverable + rep.hot_copies + rep.failed_challenges
                    > 0
                {
                    tracing::info!(?rep, "upkeep");
                } else {
                    tracing::debug!(?rep, "upkeep");
                }
                tokio::time::sleep(u.every.saturating_sub(started.elapsed())).await;
            }
        })
    }

    /// Throttles seeding while an inference runs on this machine, as told by the marks inference processes leave in the
    /// store ([`ws_store::activity`]).
    pub fn watch_inference(self: &Arc<Self>, home: std::path::PathBuf) -> JoinHandle<()> {
        let this = self.clone();
        tokio::spawn(async move {
            let mut was = false;
            loop {
                let now = ws_store::activity::inference_running(&home);
                if now != was {
                    this.set_inference_active(now);
                    tracing::debug!(active = now, "local inference");
                    was = now;
                }
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            }
        })
    }

    pub async fn start(identity: Identity, mut cfg: SwarmConfig) -> Result<Arc<Swarm>> {
        let store = ObjectStore::open(&cfg.home)?;
        let frags = FragmentStore::open(&cfg.home)?;
        let plans = PlanStore::open(&cfg.home)?;
        let commitments = Arc::new(CommitmentBook::new());
        for p in plans.load_all()? {
            if let Err(e) = commitments.add(&p, &cfg.trust) {
                tracing::warn!(error = %e, "ignoring stored plan that no longer satisfies the trust policy");
            }
        }
        let ledger = Arc::new(Ledger::open(
            cfg.ledger.clone(),
            cfg.home.join("ledger.json"),
        )?);
        let shaper = Arc::new(Shaper::new(
            cfg.upload_bps,
            cfg.limited_bps,
            cfg.inference_fraction,
        ));
        let local = ws_store::local_sources(&store)?;
        cfg.node.listen = cfg.listen;
        let dht = Arc::new(Dht::new(Contact {
            id: identity.id,
            addr: cfg.listen,
        }));
        let mut service = Service::new(
            dht.clone(),
            store.clone(),
            local,
            frags.clone(),
            plans,
            commitments.clone(),
            cfg.trust.clone(),
            ledger.clone(),
            shaper.clone(),
            cfg.service,
        )?;
        service.provider_ttl = cfg.provider_ttl;
        let service = Arc::new(service);
        let node = Node::start(identity.clone(), cfg.node, service.clone())
            .await
            .map_err(|e| Error::Store(e.to_string()))?;
        service.attach(&node);
        dht.set_local_addr(node.local_addr());
        let lan = match cfg.lan {
            Some(l) => Some(Arc::new(
                Lan::start(identity, node.local_addr().port(), l).await?,
            )),
            None => None,
        };
        Ok(Arc::new(Swarm {
            node,
            dht,
            service,
            store,
            frags,
            commitments,
            ledger,
            shaper,
            lan,
            summaries: Arc::default(),
            fetch_stats: Arc::default(),
            fetch_cfg: cfg.fetch,
            credential: cfg.credential,
            provider_ttl: cfg.provider_ttl,
            reachable: Default::default(),
            telemetry_enabled: cfg.telemetry_enabled,
            routing_path: cfg.home.join("routing.bin"),
        }))
    }

    pub fn contact(&self) -> Contact {
        self.node.contact()
    }

    /// Joins the network and presents our credential to the seeds.
    pub async fn join(&self, seeds: &[Contact]) -> usize {
        // contacts remembered from the last run are only hints: bootstrap pings each one before trusting it
        let mut all: Vec<Contact> = seeds.to_vec();
        for c in ws_net::dht::load_routing_hints(&self.routing_path)
            .into_iter()
            .take(64)
        {
            if !all.contains(&c) {
                all.push(c);
            }
        }
        let n = self.dht.bootstrap(&self.node, &all).await;
        self.save_routing();
        if let Some(c) = &self.credential {
            for s in seeds {
                let _ = self
                    .node
                    .request(
                        s,
                        &Request::Present {
                            credential: c.to_bytes(),
                        },
                    )
                    .await;
            }
        }
        n
    }

    /// Asks up to `limit` known peers for their availability summaries so
    /// later fetches try the peers most likely to hold a chunk first.
    /// Returns how many summaries were learned.
    pub async fn exchange_summaries(&self, limit: usize) -> usize {
        let src = SwarmSource::wan(
            self.node.clone(),
            self.dht.clone(),
            self.commitments.clone(),
            self.ledger.clone(),
            self.fetch_cfg.clone(),
        )
        .with_summaries(self.summaries.clone())
        .with_stats(self.fetch_stats.clone());
        let mut learned = 0;
        let target = self.node.id().0;
        for c in self.dht.closest_known(&target, limit + 1) {
            if c.id != self.node.id() && src.learn_summary(&c).await {
                learned += 1;
            }
        }
        learned
    }

    /// The fetch sources this swarm offers a provider: LAN first, then WAN.
    pub fn sources(&self) -> Vec<Arc<dyn ObjectSource>> {
        self.sources_of(None)
    }

    pub(crate) fn sources_of(&self, package: Option<ObjectId>) -> Vec<Arc<dyn ObjectSource>> {
        let mut v: Vec<Arc<dyn ObjectSource>> = Vec::new();
        if let Some(lan) = &self.lan {
            v.push(Arc::new(
                SwarmSource::lan(
                    self.node.clone(),
                    lan.clone(),
                    self.commitments.clone(),
                    self.ledger.clone(),
                    self.fetch_cfg.clone(),
                )
                .with_summaries(self.summaries.clone())
                .with_fragments(self.frags.clone())
                .with_stats(self.fetch_stats.clone()),
            ));
        }
        let mut wan = SwarmSource::wan(
            self.node.clone(),
            self.dht.clone(),
            self.commitments.clone(),
            self.ledger.clone(),
            self.fetch_cfg.clone(),
        )
        .with_summaries(self.summaries.clone())
        .with_fragments(self.frags.clone())
        .with_stats(self.fetch_stats.clone());
        if let Some(p) = package {
            wan = wan.with_package(p);
        }
        v.push(Arc::new(wan));
        v
    }

    /// Local sources plus swarm sources, for a provider that reads through
    /// everything.
    pub fn all_sources(&self) -> Result<Vec<Arc<dyn ObjectSource>>> {
        let mut v = ws_store::local_sources(&self.store)?;
        v.extend(self.sources());
        Ok(v)
    }

    // ───────────────────────────── announcing ─────────────────────────────

    pub async fn announce(&self, keys: &[ObjectId], kind: ProviderKind) -> usize {
        let ttl = self.provider_ttl;
        futures::stream::iter(keys.iter().copied())
            .map(|k| {
                let kind = kind.clone();
                async move { self.dht.announce(&self.node, &k, kind, ttl).await.min(1) }
            })
            .buffer_unordered(16)
            .fold(0, |a, b| async move { a + b })
            .await
    }

    /// Takes back announcements before they lapse by themselves.
    pub async fn withdraw(&self, keys: &[ObjectId]) -> usize {
        futures::stream::iter(keys.iter().copied())
            .map(|k| async move {
                self.dht
                    .announce(&self.node, &k, ProviderKind::Whole, 0)
                    .await
                    .min(1)
            })
            .buffer_unordered(16)
            .fold(0, |a, b| async move { a + b })
            .await
    }

    /// Announces a stored manifest and every chunk of it we can serve.
    pub async fn announce_model(&self, root: &ObjectId) -> Result<usize> {
        if self.store.is_private(root) {
            return Ok(0);
        }
        let env = self.store.load_envelope(root)?;
        let sources = ws_store::local_sources(&self.store)?;
        let held: Vec<ObjectId> = env
            .manifest
            .unique_chunk_ids()
            .into_iter()
            .filter(|id| sources.iter().any(|s| s.contains(id)))
            .collect();
        // somebody without any of the data is of no use to those who look for it
        if held.is_empty() {
            return Ok(0);
        }
        let mut n = self.announce(&[*root], ProviderKind::Whole).await;
        n += self.announce(&held, ProviderKind::Whole).await;
        Ok(n)
    }

    /// Announces everything we hold: manifests, whole chunks, fragments.
    pub async fn announce_all(&self) -> Result<usize> {
        let mut n = 0;
        for (root, _) in self.store.list_manifests()? {
            n += self.announce_model(&root).await?;
        }
        // copies of single chunks taken in for others (see `replicate_hot`): not announced, they would be of no use to anybody
        let mut loose: Vec<ObjectId> = self
            .store
            .list_objects()?
            .into_iter()
            .map(|o| o.0)
            .collect();
        let mut known = std::collections::HashSet::new();
        for (_, env) in self.store.list_manifests()? {
            known.extend(env.manifest.unique_chunk_ids());
        }
        loose.retain(|id| !known.contains(id));
        n += self.announce(&loose, ProviderKind::Whole).await;
        for chunk in self.frags.chunks()? {
            let idx = self.frags.indexes(&chunk)?;
            if !idx.is_empty() {
                n += self.announce(&[chunk], ProviderKind::Fragments(idx)).await;
            }
        }
        Ok(n)
    }

    /// Persists the routing table so a restarted node can rejoin without its seeds.
    pub fn save_routing(&self) {
        if let Err(e) = self.dht.save_routing(&self.routing_path) {
            tracing::warn!(error = %e, "could not save the routing table");
        }
    }

    /// Re-announces holdings before their records lapse, persists the
    /// ledger and drops expired provider records.
    pub fn start_maintenance(self: &Arc<Self>) -> JoinHandle<()> {
        let this = self.clone();
        tokio::spawn(async move {
            let every = reannounce_interval(this.provider_ttl);
            loop {
                tokio::time::sleep(every).await;
                let _ = this.service.reload_local();
                let _ = this.service.shelf.expire();
                let _ = this.announce_all().await;
                this.dht.purge_expired();
                let _ = this.ledger.flush();
                this.save_routing();
            }
        })
    }

    // ─────────────────────────── pulling documents ───────────────────────────

    /// Fetches a manifest by root id from the swarm, verifying that it
    /// hashes to `root` (and, when `signers` is given, that enough trusted
    /// keys signed it), then stores it.
    pub async fn pull_manifest(
        &self,
        root: &ObjectId,
        signers: Option<(&[ws_core::PublicKey], usize)>,
    ) -> Result<Envelope> {
        if let Ok(env) = self.store.load_envelope(root) {
            return Ok(env);
        }
        // one lookup can be led astray or meet only holders that just left; another, over more paths, meets others
        for (round, paths) in [2, 3, 4].into_iter().enumerate() {
            if round > 0 {
                tokio::time::sleep(std::time::Duration::from_secs(round as u64)).await;
            }
            let recs = self
                .dht
                .find_providers(&self.node, root, &LookupOptions { paths })
                .await;
            let ids: Vec<ws_net::NodeId> = recs.iter().map(|r| r.node).collect();
            let at: std::collections::HashMap<_, _> =
                recs.iter().map(|r| (r.node, r.addr)).collect();
            let holders = self.node.peers().rank_near(&ids, self.node.local_ip());
            let holders = holders.into_iter().filter(|id| *id != self.node.id());
            let holders = holders.map(|id| Contact { id, addr: at[&id] });
            let patience = std::time::Duration::from_millis(300);
            let found = crate::source::first_of(holders, patience, |c| async move {
                let ask = Request::GetManifest { root: *root };
                let Ok(Response::Manifest(bytes)) = self.node.request(&c, &ask).await else {
                    return None;
                };
                let env = Envelope::from_json(&bytes).ok()?;
                if env.root_id().ok().as_ref() != Some(root) {
                    self.ledger.record_corrupt(c.id, now_unix());
                    return None;
                }
                if let Some((keys, threshold)) = signers {
                    env.verify_trusted(keys, threshold).ok()?;
                }
                Some(env)
            });
            if let Some(env) = found.await {
                self.store.save_envelope(&env)?;
                return Ok(env);
            }
        }
        Err(Error::Unavailable(*root))
    }

    /// Fetches the signed erasure plan for `manifest` and accepts it if it
    /// satisfies this node's trust policy.
    pub async fn pull_plan(&self, manifest: &ObjectId) -> Result<usize> {
        let recs = self
            .dht
            .find_providers(&self.node, manifest, &LookupOptions { paths: 2 })
            .await;
        for r in recs.into_iter().filter(|r| r.node != self.node.id()) {
            let c = Contact {
                id: r.node,
                addr: r.addr,
            };
            let Ok(Response::Plan(bytes)) = self
                .node
                .request(
                    &c,
                    &Request::GetPlan {
                        manifest: *manifest,
                    },
                )
                .await
            else {
                continue;
            };
            let Ok(plan) = serde_json::from_slice::<SignedPlan>(&bytes) else {
                continue;
            };
            if plan.plan.manifest != *manifest {
                continue;
            }
            if let Ok(n) = self.service.accept_plan(&plan) {
                return Ok(n);
            }
        }
        Err(Error::Unavailable(*manifest))
    }

    // ───────────────────────── fragments: diffusion ─────────────────────────

    /// A dialable contact for `id`: a live connection's address, else the
    /// DHT routing view.
    pub(crate) fn contact_of(&self, id: &ws_net::NodeId) -> Option<Contact> {
        self.node.known_contact(id).or_else(|| {
            self.dht
                .closest_known(&id.0, 64)
                .into_iter()
                .find(|c| c.id == *id)
        })
    }

    pub(crate) async fn place_fragment(&self, holder: &ws_net::NodeId, frag: &Fragment) -> bool {
        if *holder == self.node.id() {
            let c = self.commitments.get(&frag.chunk);
            let frags = self.frags.clone();
            let f = frag.clone();
            let ok = tokio::task::spawn_blocking(move || frags.put(&f, c.as_ref()))
                .await
                .is_ok_and(|r| r.is_ok());
            return ok;
        }
        let Some(contact) = self.contact_of(holder) else {
            return false;
        };
        matches!(
            self.node
                .request(
                    &contact,
                    &Request::PutFragment {
                        fragment: Box::new(frag.clone())
                    }
                )
                .await,
            Ok(Response::Ok)
        )
    }

    /// Erasure-codes every chunk of `manifest` (read from local sources),
    /// builds and signs the plan, and distributes fragments to the DHT
    /// neighbourhood of each chunk by rendezvous placement.
    pub async fn diffuse(
        &self,
        manifest: &Manifest,
        params: Params,
        replication: usize,
        signer: Option<&ws_core::Keypair>,
    ) -> Result<SignedPlan> {
        let handle = tokio::runtime::Handle::current();
        let sources = ws_store::local_sources(&self.store)?;
        let (tx, mut rx) = tokio::sync::mpsc::channel::<(ObjectId, Vec<Fragment>)>(8);
        let m = manifest.clone();
        let created = now_unix();
        let builder = tokio::task::spawn_blocking(move || {
            let read = |id: &ObjectId| -> Result<Vec<u8>> {
                handle.block_on(async {
                    for s in &sources {
                        if s.contains(id)
                            && let Ok(Some(b)) = s.fetch(id, 0).await
                            && ObjectId::of(&b) == *id
                        {
                            return Ok(b.to_vec());
                        }
                    }
                    Err(Error::Unavailable(*id))
                })
            };
            build_plan(&m, params, created, &read, |id, frags| {
                tx.blocking_send((*id, frags)).map_err(|_| Error::Cancelled)
            })
        });
        // Trust must cover the plan before holders will accept fragments, but
        // the plan is only complete after every chunk is encoded. Holders
        // therefore receive the plan first (below) via `accept_plan` once it
        // is built; fragments wait in this queue until then.
        let mut queued: Vec<(ObjectId, Vec<Fragment>)> = Vec::new();
        while let Some(item) = rx.recv().await {
            queued.push(item);
        }
        let plan = builder.await.map_err(|e| Error::Store(e.to_string()))??;
        let mut signed = SignedPlan::unsigned(plan);
        if let Some(k) = signer {
            signed.sign(k)?;
        }
        self.service.accept_plan(&signed)?;
        self.announce(&[signed.plan.manifest], ProviderKind::Whole)
            .await;

        // Holders only accept fragments covered by a plan they trust, so
        // each one receives the signed plan before its first fragment.
        let plan_bytes = serde_json::to_vec(&signed)?;
        let informed: std::sync::Mutex<std::collections::HashSet<ws_net::NodeId>> =
            Default::default();
        let results: Vec<usize> = futures::stream::iter(queued)
            .map(|(chunk, frags)| {
                let (plan_bytes, informed) = (&plan_bytes, &informed);
                async move {
                    let candidates = self.neighbourhood(&chunk).await;
                    for cand in &candidates {
                        let fresh = cand.id != self.node.id()
                            && informed
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .insert(cand.id);
                        if fresh && let Some(c) = self.contact_of(&cand.id) {
                            let _ = self
                                .node
                                .request(
                                    &c,
                                    &Request::PutPlan {
                                        plan: plan_bytes.clone(),
                                    },
                                )
                                .await;
                        }
                    }
                    let assignment = assign_fragments(
                        &chunk,
                        params,
                        &candidates,
                        replication,
                        (params.k as usize).saturating_sub(1),
                    );
                    let mut placed = 0;
                    for f in &frags {
                        for h in &assignment[f.index as usize] {
                            if self.place_fragment(h, f).await {
                                placed += 1;
                            }
                        }
                    }
                    placed
                }
            })
            .buffer_unordered(8)
            .collect()
            .await;
        tracing::info!(
            fragments = results.iter().sum::<usize>(),
            "diffusion complete"
        );
        Ok(signed)
    }

    /// Reconstructs a chunk from whatever is reachable: local sources, then
    /// swarm sources.
    pub async fn fetch_chunk_bytes(&self, chunk: &ObjectId) -> Result<Option<Vec<u8>>> {
        for s in self.all_sources()? {
            if let Ok(Some(b)) = s.fetch(chunk, 0).await
                && ObjectId::of(&b) == *chunk
            {
                return Ok(Some(b.to_vec()));
            }
        }
        Ok(None)
    }

    /// Replicates the most-requested chunks we hold onto more peers, so
    /// popular objects gain providers as demand for them grows. Returns the
    /// number of new copies placed.
    pub async fn replicate_hot(
        &self,
        top_n: usize,
        min_demand: u64,
        target_replicas: usize,
    ) -> usize {
        let hot = self.service.demand.hottest(top_n, min_demand);
        let mut placed = 0;
        for (chunk, _) in hot {
            let Some(data) = self.service.read_local_chunk(&chunk, 0).await else {
                continue;
            };
            let providers: std::collections::HashSet<ws_net::NodeId> = self
                .dht
                .find_providers(&self.node, &chunk, &LookupOptions { paths: 2 })
                .await
                .into_iter()
                .filter(|r| r.kind == ProviderKind::Whole)
                .map(|r| r.node)
                .collect();
            if providers.len() >= target_replicas {
                continue;
            }
            let need = target_replicas - providers.len();
            let candidates: Vec<_> = self
                .neighbourhood(&chunk)
                .await
                .into_iter()
                .filter(|c| c.id != self.node.id() && !providers.contains(&c.id))
                .collect();
            for target in holders_of_whole(&chunk, &candidates, need) {
                let Some(contact) = self.contact_of(&target) else {
                    continue;
                };
                if matches!(
                    self.node
                        .request(
                            &contact,
                            &Request::PutChunk {
                                id: chunk,
                                data: data.to_vec()
                            }
                        )
                        .await,
                    Ok(Response::Ok)
                ) {
                    placed += 1;
                }
            }
        }
        self.service.demand.decay();
        placed
    }

    /// The nodes that aggregate measurements for a profile key: the DHT
    /// neighbourhood of the key's hash, so every participant agrees on them.
    async fn aggregators(&self, key: &ws_telemetry::ProfileKey) -> Vec<Contact> {
        self.aggregators_at(ObjectId::of(key.id().as_bytes())).await
    }

    async fn aggregators_at(&self, target: ObjectId) -> Vec<Contact> {
        self.dht
            .lookup_nodes(&self.node, *target.as_bytes(), &LookupOptions { paths: 1 })
            .await
            .into_iter()
            .take(3)
            .collect()
    }

    fn wire_key(k: &ws_telemetry::ProfileKey) -> [String; 7] {
        [
            k.family.clone(),
            k.model_core.clone(),
            k.target.clone(),
            k.capsule.clone(),
            k.hardware.clone(),
            k.runtime.clone(),
            k.workload.clone(),
        ]
    }

    /// Contributes anonymous measurements. Returns how many aggregators
    /// accepted them.
    pub async fn submit_telemetry(
        &self,
        key: &ws_telemetry::ProfileKey,
        m: &ws_telemetry::Measurement,
    ) -> Result<usize> {
        if !self.telemetry_enabled {
            return Err(Error::Store(
                "telemetry is disabled (strict privacy mode)".into(),
            ));
        }
        let reports: Vec<ws_net::TelemetryReport> = ws_telemetry::Measurement::METRICS
            .iter()
            .filter_map(|name| {
                m.get(name).map(|v| ws_net::TelemetryReport {
                    key: Self::wire_key(key),
                    metric: name.to_string(),
                    value: v,
                })
            })
            .collect();
        if reports.is_empty() {
            return Err(Error::Store("measurement has no values".into()));
        }
        let mut ok = 0;
        for a in self.aggregators(key).await {
            if a.id == self.node.id() {
                continue;
            }
            if matches!(
                self.node
                    .request(
                        &a,
                        &Request::SubmitReports {
                            reports: reports.clone()
                        }
                    )
                    .await,
                Ok(Response::Ok)
            ) {
                ok += 1;
            }
        }
        Ok(ok)
    }

    /// The population prior for `metric`, or `None` when no aggregator has a
    /// large-enough cohort. A prior is a starting point: blend it with local
    /// measurements.
    pub async fn fetch_prior(
        &self,
        key: &ws_telemetry::ProfileKey,
        metric: &str,
    ) -> Result<Option<ws_net::PriorReply>> {
        if !self.telemetry_enabled {
            return Err(Error::Store(
                "telemetry is disabled (strict privacy mode)".into(),
            ));
        }
        let mut best: Option<ws_net::PriorReply> = None;
        for a in self.aggregators(key).await {
            if let Ok(Response::Prior(Some(p))) = self
                .node
                .request(
                    &a,
                    &Request::GetPrior {
                        key: Self::wire_key(key),
                        metric: metric.to_string(),
                    },
                )
                .await
                && best.as_ref().is_none_or(|b| {
                    (p.level, std::cmp::Reverse(p.reporters))
                        < (b.level, std::cmp::Reverse(b.reporters))
                })
            {
                best = Some(p);
            }
        }
        Ok(best)
    }

    fn usage_key(model: &ObjectId) -> ObjectId {
        ObjectId::of(&[b"expert usage ".as_slice(), model.as_bytes()].concat())
    }

    fn telemetry_on(&self) -> Result<()> {
        if self.telemetry_enabled {
            Ok(())
        } else {
            Err(Error::Store(
                "telemetry is disabled (strict privacy mode)".into(),
            ))
        }
    }

    /// Contributes how often the experts of `model` are used here. Returns how many aggregators took it.
    pub async fn submit_usage(
        &self,
        model: &ObjectId,
        usage: ws_telemetry::Usage,
    ) -> Result<usize> {
        self.telemetry_on()?;
        let mut ok = 0;
        for a in self.aggregators_at(Self::usage_key(model)).await {
            let q = Request::SubmitUsage {
                model: *model,
                usage: usage.clone(),
            };
            if a.id != self.node.id() && matches!(self.node.request(&a, &q).await, Ok(Response::Ok))
            {
                ok += 1;
            }
        }
        Ok(ok)
    }

    /// How often the experts of `model` are typically used, from the aggregator with the most reporters.
    pub async fn fetch_usage(
        &self,
        model: &ObjectId,
    ) -> Result<Option<(u32, ws_telemetry::Usage)>> {
        self.telemetry_on()?;
        let mut best: Option<(u32, ws_telemetry::Usage)> = None;
        for a in self.aggregators_at(Self::usage_key(model)).await {
            if let Ok(Response::Usage(Some((n, u)))) = self
                .node
                .request(&a, &Request::GetUsage { model: *model })
                .await
                && ws_telemetry::UsageBook::valid(&u)
                && best.as_ref().is_none_or(|b| n > b.0)
            {
                best = Some((n, u));
            }
        }
        Ok(best)
    }

    // ───────────────────────────── statements ─────────────────────────────

    /// The nodes nearest to `key`, this one among them if it is.
    async fn keepers(&self, key: &ObjectId) -> Vec<Contact> {
        let near = self
            .dht
            .lookup_nodes(&self.node, *key.as_bytes(), &LookupOptions { paths: 2 })
            .await;
        near.into_iter().take(KEEPERS).collect()
    }

    /// Sends what this machine knows about `root` to the nodes that keep such knowledge. Returns how many deliveries were taken.
    pub async fn publish_statements(&self, root: &ObjectId) -> Result<usize> {
        let mut by_key: std::collections::BTreeMap<ObjectId, Vec<ws_core::origin::Signed>> =
            Default::default();
        for s in self.store.statements(root).all() {
            if s.statement.is_public() {
                for k in s.statement.keys() {
                    by_key.entry(k).or_default().push(s.clone());
                }
            }
        }
        let deliver = |(key, list): (ObjectId, Vec<ws_core::origin::Signed>)| async move {
            let _ = self.service.shelf.put(key, list.clone());
            let mut taken = 0;
            let mut bodies: Vec<Vec<u8>> = Vec::new();
            for s in &list {
                // one by one where all together would be too much
                bodies.push(serde_json::to_vec(std::slice::from_ref(s)).unwrap_or_default());
            }
            let together = serde_json::to_vec(&list).unwrap_or_default();
            if together.len() <= crate::shelf::MAX_DELIVERY {
                bodies = vec![together];
            }
            for c in self.keepers(&key).await {
                for body in &bodies {
                    let q = Request::PutStatements {
                        key,
                        body: body.clone(),
                    };
                    let ok = c.id != self.node.id()
                        && matches!(self.node.request(&c, &q).await, Ok(Response::Ok));
                    taken += usize::from(ok);
                }
            }
            taken
        };
        let n = futures::stream::iter(by_key)
            .map(deliver)
            .buffer_unordered(8);
        Ok(n.fold(0, |a, b| async move { a + b }).await)
    }

    /// What the network says about a package, a place or a file (see [`ws_core::origin`] for the keys). Everything is checked for
    /// valid signatures and for belonging to the key; who may be believed is for the caller to say.
    pub async fn find_statements(&self, key: &ObjectId) -> ws_core::origin::Statements {
        let mut all = self.service.shelf.get(key);
        let mut ask = self.keepers(key).await;
        // whoever has the package itself knows about it too
        let have = self
            .dht
            .find_providers(&self.node, key, &LookupOptions { paths: 2 })
            .await;
        for r in have.into_iter().take(KEEPERS) {
            if !ask.iter().any(|c| c.id == r.node) {
                ask.push(Contact {
                    id: r.node,
                    addr: r.addr,
                });
            }
        }
        let answers = futures::stream::iter(ask.into_iter().filter(|c| c.id != self.node.id()))
            .map(|c| async move {
                self.node
                    .request(&c, &Request::GetStatements { key: *key })
                    .await
            })
            .buffer_unordered(8);
        let mut answers = std::pin::pin!(answers);
        while let Some(a) = answers.next().await {
            let Ok(Response::Statements(b)) = a else {
                continue;
            };
            let list: Vec<ws_core::origin::Signed> = serde_json::from_slice(&b).unwrap_or_default();
            for s in list.into_iter().take(ws_core::origin::MAX_STATEMENTS) {
                if s.statement.is_public() && s.statement.keys().contains(key) {
                    let _ = all.add(s);
                }
            }
        }
        all
    }

    /// Exchanges statements about everything stored here, once soon and then every `every`: others learn where it comes from, and this
    /// node learns of other places to fall back on. What its licence does not let anyone pass on is not talked about.
    pub fn start_statements(self: &Arc<Self>, every: std::time::Duration) -> JoinHandle<()> {
        let this = self.clone();
        tokio::spawn(async move {
            loop {
                for (root, _) in this.store.list_manifests().unwrap_or_default() {
                    let _ = this.learn_about(&root).await;
                    if this.may_be_shared(&root) {
                        let _ = this.publish_statements(&root).await;
                    }
                }
                tokio::time::sleep(every).await;
            }
        })
    }

    /// Asks the network about a package and keeps the answer beside it. Returns how many statements were new.
    pub async fn learn_about(&self, root: &ObjectId) -> Result<usize> {
        let found = self.find_statements(root).await;
        self.store.add_statements(root, found.all().iter().cloned())
    }

    /// Says that this node is fetching `root`, and returns who else is, so that they can divide it (`WeightProvider::fill`).
    pub async fn join_filling(&self, root: &ObjectId) -> Vec<Vec<u8>> {
        let key = crate::source::filling_key(root);
        self.dht
            .announce(&self.node, &key, ProviderKind::Whole, 600)
            .await;
        let all = self
            .dht
            .find_providers(&self.node, &key, &LookupOptions { paths: 2 })
            .await;
        let others = all.into_iter().filter(|r| r.node != self.node.id());
        others.map(|r| r.node.0.to_vec()).collect()
    }

    pub fn set_inference_active(&self, active: bool) {
        self.shaper.set_inference_active(active);
    }

    pub async fn shutdown(&self) {
        let _ = self.ledger.flush();
        self.save_routing();
        self.node.shutdown().await;
    }
}
