//! `SwarmSource`: an [`ObjectSource`] that fetches chunks from other peers.
//!
//! Strategy per chunk:
//! 1. discover providers (DHT, cached briefly; or LAN beacons);
//! 2. if peers hold the whole chunk, ask the best-ranked one and *hedge* to
//!    the next after a delay derived from its measured RTT and goodput,
//!    taking the first verified answer and dropping the stragglers;
//! 3. otherwise, if a trusted erasure plan covers the chunk, collect `k`
//!    verified fragments from distinct peers in parallel and decode.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::{FuturesUnordered, StreamExt};
use ws_core::{ObjectId, Result};
use ws_net::dht::{Dht, LookupOptions, now_unix};
use ws_net::{Contact, Node, NodeId, ProviderKind, ProviderRecord, Request, Response};
use ws_store::{ObjectSource, Tier};

use crate::lan::Lan;
use crate::ledger::Ledger;
use crate::plan::CommitmentBook;

#[derive(Clone, Debug)]
pub struct FetchConfig {
    /// Maximum peers asked concurrently for one whole chunk.
    pub max_hedge: usize,
    /// Lower bound on the hedge delay.
    pub hedge_floor: Duration,
    /// Upper bound on the hedge delay.
    pub hedge_ceiling: Duration,
    pub provider_cache_ttl: Duration,
    pub lookup_paths: usize,
    /// Fragments requested beyond `k` to ride out stragglers.
    pub fragment_extra: usize,
}

impl Default for FetchConfig {
    fn default() -> Self {
        FetchConfig {
            max_hedge: 3,
            hedge_floor: Duration::from_millis(40),
            hedge_ceiling: Duration::from_secs(2),
            provider_cache_ttl: Duration::from_secs(30),
            lookup_paths: 2,
            fragment_extra: 2,
        }
    }
}

pub enum Scope {
    /// Providers found through the DHT.
    Wan { dht: Arc<Dht> },
    /// Peers seen on the local network.
    Lan { lan: Arc<Lan> },
}

/// Peer availability summaries, shared by every source a swarm hands out.
pub type SummaryBook = Mutex<HashMap<NodeId, (Instant, crate::bloom::Summary)>>;

/// What the fetch path measured (Roadmap 6.1, "Distribution"). Shared by every source a swarm hands out.
#[derive(Default)]
pub struct FetchStats {
    /// Provider lookups through the DHT, how long they took, and how many providers they found.
    pub lookups: std::sync::atomic::AtomicU64,
    pub providers_found: std::sync::atomic::AtomicU64,
    pub lookup_time: ws_core::metrics::Histogram,
    /// Whole-chunk and fragment fetches that completed, how long each took, and the bytes they delivered.
    pub fetches: std::sync::atomic::AtomicU64,
    pub fetch_failures: std::sync::atomic::AtomicU64,
    pub fetch_time: ws_core::metrics::Histogram,
    pub bytes_received: std::sync::atomic::AtomicU64,
    /// Time spent decoding erasure fragments back into a chunk.
    pub reconstruct_time: ws_core::metrics::Histogram,
    /// Extra requests launched because an earlier one was slow or failed, and requests still in flight
    /// (wasted) when another one won.
    pub hedged_requests: std::sync::atomic::AtomicU64,
    pub wasted_requests: std::sync::atomic::AtomicU64,
    /// Chunks or fragments that failed verification.
    pub integrity_failures: std::sync::atomic::AtomicU64,
}

impl FetchStats {
    fn add(counter: &std::sync::atomic::AtomicU64, n: u64) {
        counter.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// Prometheus text for these measurements.
    pub fn render(&self, out: &mut String) {
        use std::sync::atomic::Ordering::Relaxed;
        for (name, help, v) in [
            (
                "weightswarm_fetch_lookups_total",
                "Provider lookups through the DHT.",
                self.lookups.load(Relaxed),
            ),
            (
                "weightswarm_fetch_providers_found_total",
                "Providers returned by those lookups (divide by lookups for the mean source count).",
                self.providers_found.load(Relaxed),
            ),
            (
                "weightswarm_fetches_total",
                "Chunks fetched from peers.",
                self.fetches.load(Relaxed),
            ),
            (
                "weightswarm_fetch_failures_total",
                "Fetches that no peer could serve.",
                self.fetch_failures.load(Relaxed),
            ),
            (
                "weightswarm_fetch_bytes_received_total",
                "Verified chunk and fragment bytes received from peers.",
                self.bytes_received.load(Relaxed),
            ),
            (
                "weightswarm_fetch_hedged_requests_total",
                "Extra requests launched because an earlier one was slow or failed.",
                self.hedged_requests.load(Relaxed),
            ),
            (
                "weightswarm_fetch_wasted_requests_total",
                "Requests still in flight when another one won (hedge waste).",
                self.wasted_requests.load(Relaxed),
            ),
            (
                "weightswarm_fetch_integrity_failures_total",
                "Chunks or fragments that failed verification.",
                self.integrity_failures.load(Relaxed),
            ),
        ] {
            out.push_str(&format!(
                "# HELP {name} {help}\n# TYPE {name} counter\n{name} {v}\n"
            ));
        }
        self.lookup_time.render(
            "weightswarm_fetch_lookup_seconds",
            "Time to find the providers of a chunk.",
            out,
        );
        self.fetch_time.render(
            "weightswarm_fetch_seconds",
            "Time to fetch one chunk from the swarm, lookup included.",
            out,
        );
        self.reconstruct_time.render(
            "weightswarm_fragment_reconstruct_seconds",
            "Time to decode erasure fragments into a chunk.",
            out,
        );
    }
}

pub struct SwarmSource {
    pub stats: Arc<FetchStats>,
    node: Arc<Node>,
    scope: Scope,
    commitments: Arc<CommitmentBook>,
    ledger: Arc<Ledger>,
    cfg: FetchConfig,
    cache: Mutex<HashMap<ObjectId, (Instant, Vec<ProviderRecord>)>>,
    summaries: Arc<SummaryBook>,
    /// This node's own fragments: they count towards the `k` a chunk needs.
    fragments: Option<crate::fragstore::FragmentStore>,
    /// The package that is being read: who has it can be asked for a chunk nobody is known to have.
    package: Option<ObjectId>,
    name: &'static str,
}

fn is_hot_failure(r: &Response) -> bool {
    matches!(
        r,
        Response::Denied(_) | Response::Busy { .. } | Response::Error(_)
    )
}

impl SwarmSource {
    pub fn wan(
        node: Arc<Node>,
        dht: Arc<Dht>,
        commitments: Arc<CommitmentBook>,
        ledger: Arc<Ledger>,
        cfg: FetchConfig,
    ) -> Self {
        SwarmSource {
            stats: Arc::default(),
            node,
            scope: Scope::Wan { dht },
            commitments,
            ledger,
            cfg,
            cache: Mutex::new(HashMap::new()),
            summaries: Arc::default(),
            fragments: None,
            package: None,
            name: "swarm",
        }
    }

    pub fn lan(
        node: Arc<Node>,
        lan: Arc<Lan>,
        commitments: Arc<CommitmentBook>,
        ledger: Arc<Ledger>,
        cfg: FetchConfig,
    ) -> Self {
        SwarmSource {
            stats: Arc::default(),
            node,
            scope: Scope::Lan { lan },
            commitments,
            ledger,
            cfg,
            cache: Mutex::new(HashMap::new()),
            summaries: Arc::default(),
            fragments: None,
            package: None,
            name: "lan",
        }
    }

    async fn providers(&self, id: &ObjectId) -> Vec<ProviderRecord> {
        match &self.scope {
            Scope::Lan { lan } => lan
                .contacts()
                .into_iter()
                .map(|c| ProviderRecord {
                    node: c.id,
                    addr: c.addr,
                    kind: ProviderKind::Whole,
                    expires_unix: u64::MAX,
                })
                .collect(),
            Scope::Wan { dht } => {
                if let Some((at, recs)) =
                    self.cache.lock().unwrap_or_else(|p| p.into_inner()).get(id)
                    && at.elapsed() < self.cfg.provider_cache_ttl
                {
                    return recs.clone();
                }
                let now = now_unix();
                let lookup_started = Instant::now();
                let mut recs: Vec<ProviderRecord> = dht
                    .find_providers(
                        &self.node,
                        id,
                        &LookupOptions {
                            paths: self.cfg.lookup_paths,
                        },
                    )
                    .await
                    .into_iter()
                    .filter(|r| r.node != self.node.id() && r.expires_unix > now)
                    .collect();
                self.stats.lookup_time.observe(lookup_started.elapsed());
                FetchStats::add(&self.stats.lookups, 1);
                FetchStats::add(&self.stats.providers_found, recs.len() as u64);
                recs.sort_by_key(|r| r.node);
                // An empty answer usually means "announcement not propagated
                // yet"; caching it would hide providers that appear moments later.
                if !recs.is_empty() {
                    self.cache
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .insert(*id, (Instant::now(), recs.clone()));
                }
                recs
            }
        }
    }

    /// Reports into `stats` instead of this source's own.
    pub fn with_stats(mut self, stats: Arc<FetchStats>) -> Self {
        self.stats = stats;
        self
    }

    pub fn with_fragments(mut self, own: crate::fragstore::FragmentStore) -> Self {
        self.fragments = Some(own);
        self
    }

    pub fn with_package(mut self, root: ObjectId) -> Self {
        self.package = Some(root);
        self
    }

    pub fn with_summaries(mut self, book: Arc<SummaryBook>) -> Self {
        self.summaries = book;
        self
    }

    /// Fetches and remembers a peer's availability summary.
    pub async fn learn_summary(&self, peer: &Contact) -> bool {
        let Ok(Response::Summary(bytes)) = self.node.request(peer, &Request::GetSummary).await
        else {
            return false;
        };
        match postcard::from_bytes::<crate::bloom::Summary>(&bytes) {
            Ok(s) if s.validate() => {
                self.summaries
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .insert(peer.id, (Instant::now(), s));
                true
            }
            _ => false,
        }
    }

    /// Peers whose (possibly stale) summary says they lack the chunk are
    /// tried last, never skipped: a summary can be out of date, but it is
    /// right often enough to save most wasted round-trips.
    fn order_by_summary(&self, ranked: Vec<NodeId>, id: &ObjectId) -> Vec<NodeId> {
        let sums = self.summaries.lock().unwrap_or_else(|p| p.into_inner());
        let (mut likely, unlikely): (Vec<NodeId>, Vec<NodeId>) =
            ranked.into_iter().partition(|n| {
                sums.get(n).is_none_or(|(at, s)| {
                    at.elapsed() > Duration::from_secs(600) || s.may_contain(id)
                })
            });
        likely.extend(unlikely);
        likely
    }

    /// Forget cached providers for an object (e.g. after repeated failures).
    pub fn invalidate(&self, id: &ObjectId) {
        self.cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(id);
    }

    fn hedge_delay(&self, peer: &NodeId, len: u32) -> Duration {
        let d = match self.node.peers().get(peer) {
            Some(p) => {
                let rtt = p.rtt.unwrap_or(Duration::from_millis(100));
                let xfer = p.goodput.map_or(Duration::from_millis(200), |g| {
                    Duration::from_secs_f64(len as f64 / g.max(1.0))
                });
                rtt * 3 + xfer + xfer / 2
            }
            None => Duration::from_millis(300),
        };
        d.clamp(self.cfg.hedge_floor, self.cfg.hedge_ceiling)
    }

    async fn ask_whole(&self, c: Contact, id: ObjectId, len: u32) -> Option<Bytes> {
        let started = Instant::now();
        let resp = self
            .node
            .request(&c, &Request::GetChunk { id })
            .await
            .ok()?;
        let resp = match resp {
            // asked too much, but free again in a moment
            Response::Busy { retry_ms } if retry_ms <= 1000 => {
                tokio::time::sleep(Duration::from_millis(u64::from(retry_ms).max(10))).await;
                self.node
                    .request(&c, &Request::GetChunk { id })
                    .await
                    .ok()?
            }
            r => r,
        };
        match resp {
            Response::Chunk(data) => {
                if data.len() != len as usize && len != 0 || ObjectId::of(&data) != id {
                    tracing::warn!(peer = %c.id, chunk = %id, "peer served corrupt chunk");
                    FetchStats::add(&self.stats.integrity_failures, 1);
                    self.ledger.record_corrupt(c.id, now_unix());
                    self.node.peers().record_failure(c.id, c.addr);
                    return None;
                }
                self.ledger
                    .record_received(c.id, data.len() as u64, now_unix());
                FetchStats::add(&self.stats.bytes_received, data.len() as u64);
                tracing::debug!(peer = %c.id, ms = started.elapsed().as_millis() as u64, "chunk received");
                Some(Bytes::from(data))
            }
            r if is_hot_failure(&r) => {
                self.node.peers().record_failure(c.id, c.addr);
                None
            }
            _ => None,
        }
    }

    async fn fetch_whole(&self, holders: Vec<Contact>, id: ObjectId, len: u32) -> Option<Bytes> {
        let ids: Vec<NodeId> = holders.iter().map(|c| c.id).collect();
        let by_id: HashMap<NodeId, Contact> = holders.iter().map(|c| (c.id, *c)).collect();
        let ranked =
            self.order_by_summary(self.node.peers().rank_near(&ids, self.node.local_ip()), &id);
        let mut queue = ranked.into_iter().map(|n| by_id[&n]);
        let mut inflight = FuturesUnordered::new();
        let mut launched = 0usize;
        let first = queue.next()?;
        let mut delay = self.hedge_delay(&first.id, len);
        let mut latest = first.id;
        inflight.push(self.ask_whole(first, id, len));
        launched += 1;
        loop {
            let timer = tokio::time::sleep(delay);
            tokio::pin!(timer);
            tokio::select! {
                done = inflight.next() => match done {
                    Some(Some(bytes)) => {
                        FetchStats::add(&self.stats.wasted_requests, inflight.len() as u64);
                        return Some(bytes);
                    }
                    Some(None) => {
                        // a failure launches the next candidate immediately
                        if let Some(next) = queue.next() {
                            latest = next.id;
                            delay = self.hedge_delay(&next.id, len);
                            inflight.push(self.ask_whole(next, id, len));
                            launched += 1;
                            FetchStats::add(&self.stats.hedged_requests, 1);
                        } else if inflight.is_empty() {
                            return None;
                        }
                    }
                    None => return None,
                },
                _ = &mut timer, if inflight.len() < 4 * self.cfg.max_hedge => {
                    // whoever was asked last should have delivered by now
                    self.node.peers().record_stall(&latest);
                    if let Some(next) = queue.next() {
                        latest = next.id;
                        delay = self.hedge_delay(&next.id, len);
                        // beyond the usual number of extra requests the link is slow rather than the peers: go easy
                        delay *= 1 << launched.saturating_sub(self.cfg.max_hedge).min(4);
                        inflight.push(self.ask_whole(next, id, len));
                        launched += 1;
                        FetchStats::add(&self.stats.hedged_requests, 1);
                    } else if inflight.is_empty() {
                        return None;
                    } else {
                        delay = Duration::from_secs(3600); // nothing left to hedge to
                    }
                }
            }
        }
    }

    async fn fetch_fragments(&self, chunk: ObjectId, records: &[ProviderRecord]) -> Option<Bytes> {
        let commitment = self.commitments.get(&chunk)?;
        let k = commitment.params.k as usize;
        // index → providers holding it
        let mut holders: BTreeMap<u16, Vec<Contact>> = BTreeMap::new();
        for r in records {
            if let ProviderKind::Fragments(idx) = &r.kind {
                for i in idx {
                    if *i < commitment.params.n {
                        holders.entry(*i).or_default().push(Contact {
                            id: r.node,
                            addr: r.addr,
                        });
                    }
                }
            }
        }
        let mut got: Vec<ws_erasure::Fragment> = Vec::new();
        if let Some(own) = self.fragments.clone() {
            got = tokio::task::spawn_blocking(move || {
                let all = own.indexes(&chunk).unwrap_or_default();
                all.into_iter()
                    .filter_map(|i| own.get(&chunk, i).ok().flatten())
                    .filter(|f| f.verify(&commitment))
                    .take(k)
                    .collect()
            })
            .await
            .unwrap_or_default();
        }
        let mut have: HashSet<u16> = got.iter().map(|f| f.index).collect();
        holders.retain(|i, _| !have.contains(i));
        if holders.len() + got.len() < k {
            return None;
        }
        // Candidate (index, holder) pairs in preference order: scarcest
        // fragments first, each with its best-ranked, least-loaded holder;
        // alternate holders of the same index follow so a dead peer never
        // makes a fragment unreachable.
        let mut order: Vec<u16> = holders.keys().copied().collect();
        order.sort_by_key(|i| holders[i].len());
        let mut load: HashMap<NodeId, usize> = HashMap::new();
        let mut primary: Vec<(u16, Contact)> = Vec::new();
        let mut alternates: Vec<(u16, Contact)> = Vec::new();
        for i in &order {
            let ids: Vec<NodeId> = holders[i].iter().map(|c| c.id).collect();
            let ranked = self.node.peers().rank_near(&ids, self.node.local_ip());
            let best = ranked
                .iter()
                .copied()
                .min_by_key(|n| load.get(n).copied().unwrap_or(0))
                .expect("non-empty");
            *load.entry(best).or_default() += 1;
            let by_id: HashMap<NodeId, Contact> = holders[i].iter().map(|c| (c.id, *c)).collect();
            primary.push((*i, by_id[&best]));
            for n in ranked.into_iter().filter(|n| *n != best) {
                alternates.push((*i, by_id[&n]));
            }
        }
        let mut queue: std::collections::VecDeque<(u16, Contact)> =
            primary.into_iter().chain(alternates).collect();

        let window = k + self.cfg.fragment_extra;
        let mut inflight = FuturesUnordered::new();
        let mut asked: HashSet<u16> = HashSet::new();
        while got.len() < k {
            // keep `window` requests outstanding, one per distinct index
            while inflight.len() + got.len() < window.max(k) {
                let Some(pos) = queue
                    .iter()
                    .position(|(i, _)| !have.contains(i) && !asked.contains(i))
                    .or_else(|| queue.iter().position(|(i, _)| !have.contains(i)))
                else {
                    break;
                };
                let (i, c) = queue.remove(pos).expect("position is valid");
                asked.insert(i);
                inflight.push(async move {
                    let res = self
                        .node
                        .request(&c, &Request::GetFragment { chunk, index: i })
                        .await;
                    (i, c, res)
                });
            }
            let Some((i, c, res)) = inflight.next().await else {
                break;
            };
            asked.remove(&i);
            match res {
                Ok(Response::Fragment(f)) if f.index == i && f.verify(&commitment) => {
                    self.ledger
                        .record_received(c.id, f.data.len() as u64, now_unix());
                    FetchStats::add(&self.stats.bytes_received, f.data.len() as u64);
                    if have.insert(i) {
                        got.push(*f);
                    }
                    if got.len() >= k {
                        FetchStats::add(&self.stats.wasted_requests, inflight.len() as u64);
                        break; // dropping `inflight` cancels the stragglers
                    }
                }
                Ok(Response::Fragment(_)) => {
                    FetchStats::add(&self.stats.integrity_failures, 1);
                    self.ledger.record_corrupt(c.id, now_unix());
                    self.node.peers().record_failure(c.id, c.addr);
                }
                _ => {}
            }
        }
        if got.len() < k {
            return None;
        }
        let decode_started = Instant::now();
        let decoded = ws_erasure::decode(&chunk, &got, Some(&commitment))
            .ok()
            .map(Bytes::from);
        self.stats
            .reconstruct_time
            .observe(decode_started.elapsed());
        decoded
    }
}

#[async_trait]
impl ObjectSource for SwarmSource {
    fn name(&self) -> &str {
        self.name
    }

    fn tier(&self) -> Tier {
        match self.scope {
            Scope::Lan { .. } => Tier::Lan,
            Scope::Wan { .. } => Tier::Swarm,
        }
    }

    fn contains(&self, id: &ObjectId) -> bool {
        match &self.scope {
            Scope::Wan { .. } => self
                .cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get(id)
                .is_some_and(|(_, r)| !r.is_empty()),
            Scope::Lan { lan } => !lan.contacts().is_empty(),
        }
    }

    async fn fetch(&self, id: &ObjectId, len: u32) -> Result<Option<Bytes>> {
        let started = Instant::now();
        let mut tried = HashSet::new();
        let mut got = None;
        for _ in 0..3 {
            let before = tried.len();
            got = self.fetch_timed(id, len, &mut tried).await?;
            // If all the holders we were told of failed, others may exist: a new lookup draws other names. Nobody new, or
            // a local network, where everybody is known: that was it.
            if got.is_some() || tried.len() == before || matches!(self.scope, Scope::Lan { .. }) {
                break;
            }
        }
        match &got {
            Some(_) => {
                FetchStats::add(&self.stats.fetches, 1);
                self.stats.fetch_time.observe(started.elapsed());
            }
            None => FetchStats::add(&self.stats.fetch_failures, 1),
        }
        Ok(got)
    }
}

impl SwarmSource {
    async fn fetch_timed(
        &self,
        id: &ObjectId,
        len: u32,
        tried: &mut HashSet<NodeId>,
    ) -> Result<Option<Bytes>> {
        // Whoever has the package, or is fetching it, most likely has this part of it. Asking them saves a lookup for every chunk;
        // the lookup finds the others, and those who have the chunk as part of another package.
        if tried.is_empty()
            && let (Some(p), Scope::Wan { .. }) = (self.package, &self.scope)
        {
            let mut near = self.providers(&p).await;
            near.extend(self.providers(&filling_key(&p)).await);
            near.retain(|r| r.kind == ProviderKind::Whole);
            near.sort_by_key(|r| r.node);
            near.dedup_by_key(|r| r.node);
            if !near.is_empty() {
                // each chunk begins with another one of them, so that they share the work
                let start = id.as_bytes()[0] as usize % near.len();
                near.rotate_left(start);
                near.truncate(PACKAGE_HOLDERS_ASKED);
                tried.extend(near.iter().map(|r| r.node));
                let near = near.iter().map(|r| Contact {
                    id: r.node,
                    addr: r.addr,
                });
                if let Some(b) = self.fetch_whole(near.collect(), *id, len).await {
                    return Ok(Some(b));
                }
            }
        }
        let records = self.providers(id).await;
        if records.is_empty() && self.fragments.is_none() {
            return Ok(None);
        }
        let whole: Vec<Contact> = records
            .iter()
            .filter(|r| r.kind == ProviderKind::Whole && !tried.contains(&r.node))
            .map(|r| Contact {
                id: r.node,
                addr: r.addr,
            })
            .collect();
        tried.extend(records.iter().map(|r| r.node));
        if !whole.is_empty()
            && let Some(b) = self.fetch_whole(whole, *id, len).await
        {
            return Ok(Some(b));
        }
        if let Some(b) = self.fetch_fragments(*id, &records).await {
            return Ok(Some(b));
        }
        // nobody delivered; drop the cached view so the next try re-queries
        self.invalidate(id);
        Ok(None)
    }
}

/// How many holders of a package are asked for a chunk before it is looked up.
const PACKAGE_HOLDERS_ASKED: usize = 4;

/// The key under which nodes announce that they are fetching `root`.
pub(crate) fn filling_key(root: &ObjectId) -> ObjectId {
    ObjectId::of(&[b"weightswarm filling ".as_slice(), root.as_bytes()].concat())
}

/// Asks one peer after another, starting the next when the one before has not answered for `patience`, and returns the first answer
/// that `ask` accepts. At most eight are asked at a time.
pub(crate) async fn first_of<T, F, Fut>(
    peers: impl IntoIterator<Item = Contact>,
    patience: Duration,
    ask: F,
) -> Option<T>
where
    F: Fn(Contact) -> Fut,
    Fut: Future<Output = Option<T>>,
{
    let mut left = peers.into_iter();
    let mut asked = FuturesUnordered::new();
    asked.push(ask(left.next()?));
    loop {
        let got = tokio::time::timeout(patience, asked.next()).await;
        match got {
            Ok(Some(Some(v))) => return Some(v),
            Ok(None) => return None,
            // this one had nothing, or is taking long
            Ok(Some(None)) | Err(_) => {
                if asked.len() < 8
                    && let Some(c) = left.next()
                {
                    asked.push(ask(c));
                }
            }
        }
    }
}
