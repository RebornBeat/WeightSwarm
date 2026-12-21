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
        FetchConfig { max_hedge: 3, hedge_floor: Duration::from_millis(40), hedge_ceiling: Duration::from_secs(2), provider_cache_ttl: Duration::from_secs(30), lookup_paths: 2, fragment_extra: 2 }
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

pub struct SwarmSource {
    node: Arc<Node>,
    scope: Scope,
    commitments: Arc<CommitmentBook>,
    ledger: Arc<Ledger>,
    cfg: FetchConfig,
    cache: Mutex<HashMap<ObjectId, (Instant, Vec<ProviderRecord>)>>,
    summaries: Arc<SummaryBook>,
    name: &'static str,
}

fn is_hot_failure(r: &Response) -> bool {
    matches!(r, Response::Denied(_) | Response::Busy { .. } | Response::Error(_))
}

impl SwarmSource {
    pub fn wan(node: Arc<Node>, dht: Arc<Dht>, commitments: Arc<CommitmentBook>, ledger: Arc<Ledger>, cfg: FetchConfig) -> Self {
        SwarmSource { node, scope: Scope::Wan { dht }, commitments, ledger, cfg, cache: Mutex::new(HashMap::new()), summaries: Arc::default(), name: "swarm" }
    }

    pub fn lan(node: Arc<Node>, lan: Arc<Lan>, commitments: Arc<CommitmentBook>, ledger: Arc<Ledger>, cfg: FetchConfig) -> Self {
        SwarmSource { node, scope: Scope::Lan { lan }, commitments, ledger, cfg, cache: Mutex::new(HashMap::new()), summaries: Arc::default(), name: "lan" }
    }

    async fn providers(&self, id: &ObjectId) -> Vec<ProviderRecord> {
        match &self.scope {
            Scope::Lan { lan } => lan
                .contacts()
                .into_iter()
                .map(|c| ProviderRecord { node: c.id, addr: c.addr, kind: ProviderKind::Whole, expires_unix: u64::MAX })
                .collect(),
            Scope::Wan { dht } => {
                if let Some((at, recs)) = self.cache.lock().unwrap_or_else(|p| p.into_inner()).get(id)
                    && at.elapsed() < self.cfg.provider_cache_ttl
                {
                    return recs.clone();
                }
                let now = now_unix();
                let mut recs: Vec<ProviderRecord> = dht
                    .find_providers(&self.node, id, &LookupOptions { paths: self.cfg.lookup_paths })
                    .await
                    .into_iter()
                    .filter(|r| r.node != self.node.id() && r.expires_unix > now)
                    .collect();
                recs.sort_by_key(|r| r.node);
                // An empty answer usually means "announcement not propagated
                // yet"; caching it would hide providers that appear moments later.
                if !recs.is_empty() {
                    self.cache.lock().unwrap_or_else(|p| p.into_inner()).insert(*id, (Instant::now(), recs.clone()));
                }
                recs
            }
        }
    }

    pub fn with_summaries(mut self, book: Arc<SummaryBook>) -> Self {
        self.summaries = book;
        self
    }

    /// Fetches and remembers a peer's availability summary.
    pub async fn learn_summary(&self, peer: &Contact) -> bool {
        let Ok(Response::Summary(bytes)) = self.node.request(peer, &Request::GetSummary).await else { return false };
        match postcard::from_bytes::<crate::bloom::Summary>(&bytes) {
            Ok(s) if s.validate() => {
                self.summaries.lock().unwrap_or_else(|p| p.into_inner()).insert(peer.id, (Instant::now(), s));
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
        let (mut likely, unlikely): (Vec<NodeId>, Vec<NodeId>) = ranked.into_iter().partition(|n| sums.get(n).is_none_or(|(at, s)| at.elapsed() > Duration::from_secs(600) || s.may_contain(id)));
        likely.extend(unlikely);
        likely
    }

    /// Forget cached providers for an object (e.g. after repeated failures).
    pub fn invalidate(&self, id: &ObjectId) {
        self.cache.lock().unwrap_or_else(|p| p.into_inner()).remove(id);
    }

    fn hedge_delay(&self, peer: &NodeId, len: u32) -> Duration {
        let d = match self.node.peers().get(peer) {
            Some(p) => {
                let rtt = p.rtt.unwrap_or(Duration::from_millis(100));
                let xfer = p.goodput.map_or(Duration::from_millis(200), |g| Duration::from_secs_f64(len as f64 / g.max(1.0)));
                rtt * 3 + xfer + xfer / 2
            }
            None => Duration::from_millis(300),
        };
        d.clamp(self.cfg.hedge_floor, self.cfg.hedge_ceiling)
    }

    async fn ask_whole(&self, c: Contact, id: ObjectId, len: u32) -> Option<Bytes> {
        let started = Instant::now();
        let resp = self.node.request(&c, &Request::GetChunk { id }).await.ok()?;
        match resp {
            Response::Chunk(data) => {
                if data.len() != len as usize && len != 0 || ObjectId::of(&data) != id {
                    tracing::warn!(peer = %c.id, chunk = %id, "peer served corrupt chunk");
                    self.ledger.record_corrupt(c.id, now_unix());
                    self.node.peers().record_failure(c.id, c.addr);
                    return None;
                }
                self.ledger.record_received(c.id, data.len() as u64, now_unix());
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
        let ranked = self.order_by_summary(self.node.peers().rank(&ids), &id);
        let mut queue = ranked.into_iter().map(|n| by_id[&n]);
        let mut inflight = FuturesUnordered::new();
        let mut launched = 0usize;
        let first = queue.next()?;
        let mut delay = self.hedge_delay(&first.id, len);
        inflight.push(self.ask_whole(first, id, len));
        launched += 1;
        loop {
            let timer = tokio::time::sleep(delay);
            tokio::pin!(timer);
            tokio::select! {
                done = inflight.next() => match done {
                    Some(Some(bytes)) => return Some(bytes),
                    Some(None) => {
                        // a failure launches the next candidate immediately
                        if let Some(next) = queue.next() {
                            delay = self.hedge_delay(&next.id, len);
                            inflight.push(self.ask_whole(next, id, len));
                            launched += 1;
                        } else if inflight.is_empty() {
                            return None;
                        }
                    }
                    None => return None,
                },
                _ = &mut timer, if launched < self.cfg.max_hedge || inflight.len() < self.cfg.max_hedge => {
                    if let Some(next) = queue.next() {
                        delay = self.hedge_delay(&next.id, len);
                        inflight.push(self.ask_whole(next, id, len));
                        launched += 1;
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
                        holders.entry(*i).or_default().push(Contact { id: r.node, addr: r.addr });
                    }
                }
            }
        }
        if holders.len() < k {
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
            let ranked = self.node.peers().rank(&ids);
            let best = ranked.iter().copied().min_by_key(|n| load.get(n).copied().unwrap_or(0)).expect("non-empty");
            *load.entry(best).or_default() += 1;
            let by_id: HashMap<NodeId, Contact> = holders[i].iter().map(|c| (c.id, *c)).collect();
            primary.push((*i, by_id[&best]));
            for n in ranked.into_iter().filter(|n| *n != best) {
                alternates.push((*i, by_id[&n]));
            }
        }
        let mut queue: std::collections::VecDeque<(u16, Contact)> = primary.into_iter().chain(alternates).collect();

        let window = k + self.cfg.fragment_extra;
        let mut inflight = FuturesUnordered::new();
        let mut got: Vec<ws_erasure::Fragment> = Vec::new();
        let mut have: HashSet<u16> = HashSet::new();
        let mut asked: HashSet<u16> = HashSet::new();
        loop {
            // keep `window` requests outstanding, one per distinct index
            while inflight.len() + got.len() < window.max(k) {
                let Some(pos) = queue.iter().position(|(i, _)| !have.contains(i) && !asked.contains(i)).or_else(|| queue.iter().position(|(i, _)| !have.contains(i))) else { break };
                let (i, c) = queue.remove(pos).expect("position is valid");
                asked.insert(i);
                inflight.push(async move {
                    let res = self.node.request(&c, &Request::GetFragment { chunk, index: i }).await;
                    (i, c, res)
                });
            }
            let Some((i, c, res)) = inflight.next().await else { break };
            asked.remove(&i);
            match res {
                Ok(Response::Fragment(f)) if f.index == i && f.verify(&commitment) => {
                    self.ledger.record_received(c.id, f.data.len() as u64, now_unix());
                    if have.insert(i) {
                        got.push(*f);
                    }
                    if got.len() >= k {
                        break; // dropping `inflight` cancels the stragglers
                    }
                }
                Ok(Response::Fragment(_)) => {
                    self.ledger.record_corrupt(c.id, now_unix());
                    self.node.peers().record_failure(c.id, c.addr);
                }
                _ => {}
            }
        }
        if got.len() < k {
            return None;
        }
        ws_erasure::decode(&chunk, &got, Some(&commitment)).ok().map(Bytes::from)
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
            Scope::Wan { .. } => self.cache.lock().unwrap_or_else(|p| p.into_inner()).get(id).is_some_and(|(_, r)| !r.is_empty()),
            Scope::Lan { lan } => !lan.contacts().is_empty(),
        }
    }

    async fn fetch(&self, id: &ObjectId, len: u32) -> Result<Option<Bytes>> {
        let records = self.providers(id).await;
        if records.is_empty() {
            return Ok(None);
        }
        let whole: Vec<Contact> = records.iter().filter(|r| r.kind == ProviderKind::Whole).map(|r| Contact { id: r.node, addr: r.addr }).collect();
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
