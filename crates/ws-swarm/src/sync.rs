//! Keeping the network's own copies complete, and the places outside as a reserve.
//!
//! The rule: a place outside the network (Hugging Face and the like) is read to bring a package in, and to replace a part of which the
//! network has no copy left. Everything else comes from the network. So whether somebody has a part is found out before anything is
//! fetched, by comparing the package's whole list of chunks with what its holders say they have.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::StreamExt;
use ws_core::manifest::Manifest;
use ws_core::{ObjectId, Result};
use ws_net::dht::LookupOptions;
use ws_net::{Contact, ProviderKind, Request, Response};
use ws_store::{ObjectSource, Tier};

use crate::rescue::Holds;
use crate::swarm::Swarm;

/// Chunks named in one question to a holder.
const ASK_AT_ONCE: usize = 2048;
/// Holders asked for their whole list.
const HOLDERS_ASKED: usize = 24;
/// Chunks nobody of these has that are looked up one by one.
const LOOKED_UP: usize = 4000;
/// Of a package with more chunks, one of every stretch is compared, another one each time.
const COMPARE_ALL_UP_TO: usize = 60_000;
/// How often the network may fail to deliver a part it says it has before the reserve is asked.
const FAILURES_BEFORE_RESERVE: u8 = 2;

pub type Sources = Vec<Arc<dyn ObjectSource>>;

/// Which parts of a package other nodes have.
#[derive(Clone, Debug, Default)]
pub struct Coverage {
    /// Copies on other nodes, of every chunk that was compared.
    pub elsewhere: HashMap<ObjectId, usize>,
    /// Whether that is every chunk of the package.
    pub every_chunk: bool,
}

impl Coverage {
    /// Copies of the least held part.
    pub fn least(&self) -> usize {
        self.elsewhere.values().copied().min().unwrap_or(0)
    }

    /// Parts no other node has.
    pub fn nowhere(&self) -> impl Iterator<Item = &ObjectId> {
        self.elsewhere
            .iter()
            .filter(|(_, n)| **n == 0)
            .map(|(id, _)| id)
    }

    pub fn held(&self) -> HashSet<ObjectId> {
        self.elsewhere
            .iter()
            .filter(|(_, n)| **n > 0)
            .map(|(id, _)| *id)
            .collect()
    }
}

/// A place outside the network, asked only for what the network does not have.
pub struct Reserve {
    inner: Arc<dyn ObjectSource>,
    /// Parts some node said it has.
    held: Arc<HashSet<ObjectId>>,
    asked: Mutex<HashMap<ObjectId, u8>>,
    /// Bytes read from the place.
    pub used: Arc<AtomicU64>,
}

impl Reserve {
    pub fn new(
        inner: Arc<dyn ObjectSource>,
        held: Arc<HashSet<ObjectId>>,
        used: Arc<AtomicU64>,
    ) -> Reserve {
        Reserve {
            inner,
            held,
            asked: Mutex::default(),
            used,
        }
    }
}

#[async_trait]
impl ObjectSource for Reserve {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn tier(&self) -> Tier {
        self.inner.tier()
    }
    fn contains(&self, id: &ObjectId) -> bool {
        self.inner.contains(id)
    }
    fn at_hand(&self, id: &ObjectId) -> bool {
        self.inner.at_hand(id)
    }
    async fn fetch(&self, id: &ObjectId, len: u32) -> Result<Option<Bytes>> {
        if self.held.contains(id) && !self.inner.at_hand(id) {
            // this source comes last: being asked means that the network just failed to deliver
            let mut asked = self.asked.lock().unwrap_or_else(|p| p.into_inner());
            let n = asked.entry(*id).or_default();
            if *n < FAILURES_BEFORE_RESERVE {
                *n += 1;
                return Ok(None);
            }
        }
        let got = self.inner.fetch(id, len).await?;
        self.used.fetch_add(
            got.as_ref().map_or(0, |b| b.len() as u64),
            Ordering::Relaxed,
        );
        Ok(got)
    }
    fn admit_to_l3(&self) -> bool {
        self.inner.admit_to_l3()
    }
}

/// What a round of [`Swarm::sync_once`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SyncReport {
    /// Packages this node is to have completely.
    pub packages: usize,
    /// Chunks read and compared with their ids.
    pub scrubbed: usize,
    /// Of these, damaged ones, which were thrown away.
    pub damaged: usize,
    /// Bytes fetched to complete packages.
    pub restored: u64,
    /// Of these, bytes from places outside, because no node had them.
    pub from_reserve: u64,
    /// Chunks that could be had nowhere.
    pub missing: usize,
}

impl Swarm {
    /// Compares a package's chunks with what other nodes have.
    pub async fn coverage(&self, root: &ObjectId, m: &Manifest) -> Coverage {
        let ids = to_compare(m);
        let every_chunk = ids.1;
        let ids = ids.0;
        let mut ask: BTreeMap<ws_net::NodeId, Contact> = BTreeMap::new();
        for key in [*root, crate::source::filling_key(root)] {
            for r in self
                .dht
                .find_providers(&self.node, &key, &LookupOptions { paths: 2 })
                .await
            {
                if r.node != self.node.id() && r.kind == ProviderKind::Whole {
                    ask.insert(
                        r.node,
                        Contact {
                            id: r.node,
                            addr: r.addr,
                        },
                    );
                }
            }
        }
        let mut elsewhere: HashMap<ObjectId, usize> = ids.iter().map(|id| (*id, 0)).collect();
        let ids = &ids;
        let answers =
            futures::stream::iter(ask.values().take(HOLDERS_ASKED).copied()).map(|c| async move {
                let mut has = Vec::new();
                for part in ids.chunks(ASK_AT_ONCE) {
                    let q = Request::Have { ids: part.to_vec() };
                    let mut answer = None;
                    for _ in 0..4 {
                        match self.node.request(&c, &q).await {
                            Ok(Response::Have(v)) if v.len() == part.len() => {
                                answer = Some(v);
                                break;
                            }
                            // asked too much for the moment, not without an answer
                            Ok(Response::Busy { retry_ms }) => {
                                let wait = u64::from(retry_ms).min(5000);
                                tokio::time::sleep(std::time::Duration::from_millis(wait)).await;
                            }
                            _ => break,
                        }
                    }
                    let Some(v) = answer else { break };
                    has.extend(part.iter().zip(v).filter(|(_, h)| *h).map(|(id, _)| *id));
                }
                has
            });
        let mut answers = std::pin::pin!(answers.buffer_unordered(8));
        while let Some(has) = answers.next().await {
            for id in has {
                *elsewhere.entry(id).or_default() += 1;
            }
        }
        // what none of them has may still be with nodes that hold it as part of another package, or as fragments
        let left: Vec<ObjectId> = elsewhere
            .iter()
            .filter(|(_, n)| **n == 0)
            .map(|(id, _)| *id)
            .take(LOOKED_UP)
            .collect();
        let found =
            futures::stream::iter(left).map(|id| async move { (id, self.holders(&id, &[]).await) });
        let mut found = std::pin::pin!(found.buffer_unordered(16));
        while let Some((id, n)) = found.next().await {
            elsewhere.insert(id, n);
        }
        Coverage {
            elsewhere,
            every_chunk,
        }
    }

    /// Everything a package can be read from: this machine, the network, and in reserve the places outside, for what `known` says no
    /// node has. The counter tells how much came from these.
    pub fn sources_for(
        &self,
        root: &ObjectId,
        m: &Manifest,
        known: &Coverage,
    ) -> Result<(Sources, Arc<AtomicU64>)> {
        let mut v = ws_store::local_sources(&self.store)?;
        v.extend(self.sources_of(Some(*root)));
        let (held, used) = (Arc::new(known.held()), Arc::new(AtomicU64::new(0)));
        for w in ws_store::web::web_sources_except(&self.store, root, m, &held)? {
            v.push(Arc::new(Reserve::new(w, held.clone(), used.clone())));
        }
        Ok((v, used))
    }

    /// Completes and checks what this node is to have: every package its owner keeps and every one held whole for others. Part of the
    /// data is read and compared with its ids, `scrub` chunks from `cursor` on; damaged chunks are thrown away; whatever is missing is
    /// fetched again, from the network first.
    pub async fn sync_once(&self, scrub: usize, cursor: &mut usize) -> Result<SyncReport> {
        let mut rep = SyncReport::default();
        let store = self.store.clone();
        let at = *cursor;
        let (scrubbed, damaged, total) =
            tokio::task::spawn_blocking(move || -> Result<(usize, usize, usize)> {
                let mut all: Vec<ObjectId> =
                    store.list_objects()?.into_iter().map(|o| o.0).collect();
                all.sort();
                let n = scrub.min(all.len());
                let mut damaged = 0;
                for i in 0..n {
                    // a damaged one is deleted by reading it
                    damaged += usize::from(store.get(&all[(at + i) % all.len()])?.is_none());
                }
                Ok((n, damaged, all.len()))
            })
            .await
            .map_err(|e| ws_core::Error::Store(e.to_string()))??;
        *cursor = if total == 0 {
            0
        } else {
            (at + scrubbed) % total
        };
        (rep.scrubbed, rep.damaged) = (scrubbed, damaged);
        let holds = Holds::load(&self.store)?;
        for (root, _) in self.store.list_manifests()? {
            if !self.store.is_pinned(&root) || holds.0.get(&root).is_some_and(|h| !h.whole) {
                continue;
            }
            rep.packages += 1;
            if ws_store::missing_locally(&self.store, &root)? == 0 {
                continue;
            }
            let _ = self.learn_about(&root).await;
            let r = self.fill(&root, None).await?;
            rep.restored += r.report.bytes_checked;
            rep.from_reserve += r.from_reserve;
            rep.missing += r.report.unavailable.len();
        }
        Ok(rep)
    }

    /// Repeats [`Self::sync_once`] until the task is dropped.
    pub fn start_sync(self: &Arc<Self>, every: std::time::Duration) -> tokio::task::JoinHandle<()> {
        let this = self.clone();
        tokio::spawn(async move {
            let mut cursor = 0;
            loop {
                match this.sync_once(2000, &mut cursor).await {
                    Ok(r) if r.damaged + r.missing > 0 || r.restored > 0 => {
                        tracing::info!(?r, "sync")
                    }
                    Ok(r) => tracing::debug!(?r, "sync"),
                    Err(e) => tracing::warn!("sync: {e}"),
                }
                tokio::time::sleep(every).await;
            }
        })
    }
}

/// The chunks to compare, and whether these are all.
fn to_compare(m: &Manifest) -> (Vec<ObjectId>, bool) {
    let all = m.unique_chunk_ids();
    if all.len() <= COMPARE_ALL_UP_TO {
        return (all.into_iter().collect(), true);
    }
    let turn = ws_net::dht::now_unix() as usize / 60;
    let mut stretches: BTreeMap<(usize, u64), Vec<ObjectId>> = BTreeMap::new();
    for (i, f) in m.files.iter().enumerate() {
        let mut at = 0;
        for c in &f.chunks {
            stretches
                .entry((i, at / ws_store::web::STRETCH))
                .or_default()
                .push(c.id);
            at += u64::from(c.len);
        }
    }
    let one: HashSet<ObjectId> = stretches.into_values().map(|s| s[turn % s.len()]).collect();
    (one.into_iter().collect(), false)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Place;

    #[async_trait]
    impl ObjectSource for Place {
        fn name(&self) -> &str {
            "place"
        }
        fn tier(&self) -> Tier {
            Tier::Swarm
        }
        fn contains(&self, _: &ObjectId) -> bool {
            true
        }
        async fn fetch(&self, _: &ObjectId, _: u32) -> Result<Option<Bytes>> {
            Ok(Some(Bytes::from_static(b"data")))
        }
    }

    #[tokio::test]
    async fn the_reserve_is_asked_for_what_nobody_has_and_otherwise_only_after_failures() {
        let (here, nowhere) = (ObjectId::of(b"held"), ObjectId::of(b"nowhere"));
        let used = Arc::new(AtomicU64::new(0));
        let r = Reserve::new(
            Arc::new(Place),
            Arc::new(HashSet::from([here])),
            used.clone(),
        );
        assert!(r.fetch(&nowhere, 4).await.unwrap().is_some());
        assert_eq!(used.load(Ordering::Relaxed), 4);
        for _ in 0..FAILURES_BEFORE_RESERVE {
            assert!(r.fetch(&here, 4).await.unwrap().is_none());
        }
        assert_eq!(used.load(Ordering::Relaxed), 4);
        assert!(
            r.fetch(&here, 4).await.unwrap().is_some(),
            "nobody delivers: better this than nothing"
        );
    }
}
