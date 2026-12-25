//! Keeping packages from disappearing: how many copies there are, which are at risk, and holding those within a disk budget.
//!
//! A place outside the swarm (Hugging Face and the like) never counts as a copy: it can be gone tomorrow. It decides how urgent the
//! matter is, and where a copy can still be made from.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use futures::stream::{FuturesUnordered, StreamExt};
use serde::{Deserialize, Serialize};
use ws_core::manifest::Manifest;
use ws_core::origin::{Claim, OriginKind};
use ws_core::signing::Envelope;
use ws_core::{ChunkRef, ObjectId, Result};
use ws_net::dht::{LookupOptions, now_unix};
use ws_net::{Contact, ProviderKind, Request, Response};
use ws_provider::{ProviderConfig, VerifyReport, WeightProvider};
use ws_store::ObjectStore;

use crate::curation::redistributable;
use crate::swarm::Swarm;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// No place outside has it any more, and there are fewer copies here than wanted.
    AtRisk,
    /// Fewer copies than wanted; a place outside still has it.
    Thin,
    /// Only a place outside has it.
    OriginOnly,
    /// Others are fetching it now.
    Filling,
    /// No place outside has it any more, and there are enough copies here.
    Rescued,
    /// Enough copies.
    Held,
    /// Neither a copy nor a place that has it is known.
    Lost,
}

impl State {
    pub fn show(self) -> &'static str {
        match self {
            State::AtRisk => "at risk",
            State::Thin => "thin",
            State::OriginOnly => "origin only",
            State::Filling => "filling",
            State::Rescued => "rescued",
            State::Held => "held",
            State::Lost => "lost",
        }
    }

    /// The state for `copies` whole copies of `target` wanted.
    pub fn of(copies: usize, target: usize, filling: usize, places: usize) -> State {
        match (copies, places) {
            (c, 0) if c >= target => State::Rescued,
            (c, _) if c >= target => State::Held,
            (c, _) if c + filling >= target => State::Filling,
            (0, 0) => State::Lost,
            (_, 0) => State::AtRisk,
            (0, _) => State::OriginOnly,
            _ => State::Thin,
        }
    }
}

/// How a package stands in the network, seen from here.
#[derive(Clone, Debug, Serialize)]
pub struct Standing {
    pub root: ObjectId,
    pub name: String,
    pub license: Option<String>,
    pub bytes: u64,
    /// Holders of the least held part that was looked at, this node included; erasure coded parts count as one copy when enough
    /// fragments are there, and as two when a third of them can be lost.
    pub copies: usize,
    /// Copies on other nodes.
    pub elsewhere: usize,
    pub filling: usize,
    /// Places outside that have it, as far as this node believes.
    pub places: usize,
    pub places_gone: usize,
    pub state: State,
}

/// A package this node holds for the network's sake, not for its owner's.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hold {
    pub since_unix: u64,
    /// What was fetched for it.
    pub bytes: u64,
    /// Whether all of it is here, or a share.
    pub whole: bool,
    pub from: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Holds(pub BTreeMap<ObjectId, Hold>);

impl Holds {
    pub fn load(store: &ObjectStore) -> Result<Holds> {
        match std::fs::read(store.root().join("holds.json")) {
            Ok(b) => Ok(serde_json::from_slice(&b)?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Holds::default()),
            Err(e) => Err(e.into()),
        }
    }

    pub fn save(&self, store: &ObjectStore) -> Result<()> {
        let tmp = store.root().join("tmp").join("holds.json");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(tmp, store.root().join("holds.json"))?;
        Ok(())
    }

    pub fn bytes(&self) -> u64 {
        self.0.values().map(|h| h.bytes).sum()
    }
}

#[derive(Clone, Debug)]
pub struct RescueConfig {
    /// Most bytes held for others.
    pub budget: u64,
    /// Bytes of disk that stay free whatever happens.
    pub keep_free: u64,
    /// Copies wanted of every package.
    pub copies: usize,
    /// Packages looked at in one round.
    pub look_at: usize,
}

impl Default for RescueConfig {
    fn default() -> Self {
        RescueConfig {
            budget: 0,
            keep_free: 20 << 30,
            copies: 3,
            look_at: 200,
        }
    }
}

/// What a round decided.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decision {
    /// Packages to fetch with the bytes to spend on each, most urgent first. Less than the whole: a share.
    pub fetch: Vec<(ObjectId, u64)>,
    /// Holds others have enough copies of, to give up for the sake of `fetch`.
    pub release: Vec<ObjectId>,
}

/// Decides what to fetch and what to give up. Nothing that is not held by enough others is ever given up, not even to get below a
/// budget that was made smaller.
pub fn decide(
    me: &[u8],
    all: &[Standing],
    holds: &Holds,
    cfg: &RescueConfig,
    free: u64,
) -> Decision {
    /// Below this a share of a package is not worth its bookkeeping.
    const SMALLEST_SHARE: u64 = 64 << 20;
    let mut d = Decision::default();
    let order = |s: &Standing| {
        // nodes choose differently among equally urgent ones, or all would fetch the same
        let mine = ObjectId::of(&[me, s.root.as_bytes()].concat());
        (s.state, s.copies, mine)
    };
    let wanted = |s: &&Standing| {
        matches!(s.state, State::AtRisk | State::Thin | State::OriginOnly)
            && !holds.0.contains_key(&s.root)
            && s.copies == s.elsewhere // not here already
            && s.license.as_deref().is_some_and(redistributable)
    };
    let mut want: Vec<&Standing> = all.iter().filter(wanted).collect();
    want.sort_by_cached_key(|s| order(s));
    // to be given up, the least missed first
    let mut spare: Vec<(&Standing, u64)> = all
        .iter()
        .filter(|s| s.elsewhere > cfg.copies)
        .filter_map(|s| holds.0.get(&s.root).map(|h| (s, h.bytes)))
        .collect();
    spare.sort_by_key(|(s, _)| (s.places, s.elsewhere));
    let mut used = holds.bytes();
    let mut room = free.saturating_sub(cfg.keep_free);
    let mut give_up = |used: &mut u64, room: &mut u64| match spare.pop() {
        Some((s, b)) => {
            d.release.push(s.root);
            *used -= b;
            *room += b;
            true
        }
        None => false,
    };
    while used > cfg.budget && give_up(&mut used, &mut room) {}
    for s in want {
        let need = s.bytes;
        while need > cfg.budget.saturating_sub(used).min(room) && give_up(&mut used, &mut room) {}
        let have = cfg.budget.saturating_sub(used).min(room);
        let take = if need <= have {
            need
        } else if have >= SMALLEST_SHARE {
            have
        } else {
            continue;
        };
        d.fetch.push((s.root, take));
        used += take;
        room -= take;
    }
    d
}

/// What one round did.
#[derive(Clone, Debug, Default)]
pub struct RescueReport {
    pub looked_at: usize,
    pub states: BTreeMap<&'static str, usize>,
    pub fetched: Vec<(String, u64)>,
    pub failed: Vec<(String, String)>,
    pub released: Vec<String>,
    pub held_bytes: u64,
}

/// What [`Swarm::fill`] did.
#[derive(Clone, Debug, Default)]
pub struct Filled {
    pub report: VerifyReport,
    /// Bytes read from places outside the network.
    pub from_reserve: u64,
}

impl Swarm {
    /// Fetches what is missing of `root` from the network, and from the places outside what no node has, together with others who do
    /// the same, and tells the network as it arrives. The package's chunks are kept only if it is pinned.
    pub async fn fill(&self, root: &ObjectId, only: Option<&BTreeSet<ObjectId>>) -> Result<Filled> {
        let m = self.store.load_envelope(root)?.manifest;
        let others = self.join_filling(root).await;
        let known = self.coverage(root, &m).await;
        let (sources, used) = self.sources_for(root, &m, &known)?;
        let cfg = ProviderConfig {
            ram_budget: 0,
            ..Default::default()
        };
        let w = WeightProvider::new(m.clone(), sources, Some(self.store.clone()), cfg)?;
        let me = self.node.id().0;
        let tell = |ids: Vec<ObjectId>| async move {
            self.announce(&ids, ProviderKind::Whole).await;
        };
        let r = w.fill(&me, &others, only, tell).await?;
        self.announce(&[*root], ProviderKind::Whole).await;
        Ok(Filled {
            report: r,
            from_reserve: used.load(std::sync::atomic::Ordering::Relaxed),
        })
    }

    /// How many nodes other than this one confirm that they have `chunk`.
    pub(crate) async fn holders(&self, chunk: &ObjectId, near: &[Contact]) -> usize {
        let recs = self
            .dht
            .find_providers(&self.node, chunk, &LookupOptions { paths: 2 })
            .await;
        let mut ask: BTreeMap<ws_net::NodeId, Contact> = near.iter().map(|c| (c.id, *c)).collect();
        let mut fragments: BTreeMap<u16, ws_net::NodeId> = BTreeMap::new();
        let now = now_unix();
        for r in recs
            .into_iter()
            .filter(|r| r.node != self.node.id() && r.expires_unix > now)
        {
            match r.kind {
                ProviderKind::Whole => {
                    ask.insert(
                        r.node,
                        Contact {
                            id: r.node,
                            addr: r.addr,
                        },
                    );
                }
                ProviderKind::Fragments(ix) => {
                    fragments.extend(ix.into_iter().map(|i| (i, r.node)))
                }
            }
        }
        let mut asked: FuturesUnordered<_> = ask
            .into_values()
            .take(16)
            .map(|c| async move {
                let q = Request::Have { ids: vec![*chunk] };
                matches!(self.node.request(&c, &q).await, Ok(Response::Have(v)) if v == [true])
            })
            .collect();
        let mut n = 0;
        while let Some(yes) = asked.next().await {
            n += usize::from(yes);
        }
        if let Some(c) = self.commitments.get(chunk) {
            let (have, k) = (fragments.len(), usize::from(c.params.k));
            n += usize::from(have >= k) + usize::from(have * 2 >= k * 3);
        }
        n
    }

    /// Looks up how a package stands. `None`: its description could not be had.
    pub async fn standing(&self, root: &ObjectId, target: usize) -> Option<Standing> {
        let stored = self.store.load_envelope(root);
        let env = match stored {
            Ok(e) => e,
            Err(_) => self.peek_manifest(root).await?,
        };
        let _ = self.learn_about(root).await;
        let m = &env.manifest;
        let c = ws_store::places::Settings::load(&self.store)
            .ok()?
            .confidence();
        let (mut places, mut gone) = (0, 0);
        for k in self
            .store
            .statements(root)
            .origins(&c)
            .into_iter()
            .filter(|k| k.accepted)
        {
            // Pirate Face leads to Hugging Face while that has the model: not another place
            let mirror = k.origin.kind == OriginKind::PirateFace;
            gone += usize::from(k.gone && !mirror);
            places += usize::from(!k.gone && !mirror);
        }
        if places == 0 && gone == 0 {
            places = usize::from(
                self.store
                    .statements(root)
                    .origins(&c)
                    .iter()
                    .any(|k| k.accepted && !k.gone),
            );
        }
        let near: Vec<Contact> = self
            .dht
            .find_providers(&self.node, root, &LookupOptions { paths: 2 })
            .await
            .into_iter()
            .filter(|r| r.node != self.node.id())
            .take(8)
            .map(|r| Contact {
                id: r.node,
                addr: r.addr,
            })
            .collect();
        let elsewhere = self.coverage(root, m).await.least();
        let here = ws_store::missing_locally(&self.store, root).is_ok_and(|n| n == 0);
        let copies = elsewhere + usize::from(here);
        let filling = self
            .dht
            .find_providers(
                &self.node,
                &crate::source::filling_key(root),
                &LookupOptions { paths: 1 },
            )
            .await;
        let done: BTreeSet<_> = near.iter().map(|c| c.id).collect();
        let filling = filling
            .iter()
            .filter(|r| r.node != self.node.id() && !done.contains(&r.node))
            .count();
        Some(Standing {
            root: *root,
            name: m.name.clone(),
            license: m.license.clone(),
            bytes: m.unique_bytes(),
            copies,
            elsewhere,
            filling,
            places,
            places_gone: gone,
            state: State::of(copies, target, filling, places),
        })
    }

    /// A package's description from the network, without storing it.
    async fn peek_manifest(&self, root: &ObjectId) -> Option<Envelope> {
        let recs = self
            .dht
            .find_providers(&self.node, root, &LookupOptions { paths: 2 })
            .await;
        for r in recs
            .into_iter()
            .filter(|r| r.node != self.node.id())
            .take(6)
        {
            let c = Contact {
                id: r.node,
                addr: r.addr,
            };
            if let Ok(Response::Manifest(b)) = self
                .node
                .request(&c, &Request::GetManifest { root: *root })
                .await
                && let Ok(e) = Envelope::from_json(&b)
                && e.root_id().ok().as_ref() == Some(root)
            {
                return Some(e);
            }
        }
        None
    }

    /// Packages the network knows of: those stored here, those whose statements this node keeps, and what other nodes keep, asked of
    /// different ones every time.
    pub async fn catalogue(&self, most: usize) -> Vec<ObjectId> {
        let mut found: BTreeSet<ObjectId> = self
            .service
            .shelf
            .packages(ObjectId::from_bytes([0; 32]), most)
            .into_iter()
            .collect();
        found.extend(
            self.store
                .list_manifests()
                .unwrap_or_default()
                .into_iter()
                .map(|m| m.0),
        );
        let mut seed = self.node.id().0;
        while found.len() < most {
            seed = *ObjectId::of(&[seed.as_slice(), &now_unix().to_le_bytes()].concat()).as_bytes();
            let ask = self
                .dht
                .lookup_nodes(&self.node, seed, &LookupOptions { paths: 1 })
                .await;
            let before = found.len();
            let asked = ask
                .into_iter()
                .filter(|c| c.id != self.node.id())
                .take(4)
                .map(|c| async move {
                    let q = Request::GetCatalogue {
                        after: ObjectId::from_bytes(seed),
                    };
                    self.node.request(&c, &q).await
                });
            for a in futures::future::join_all(asked).await {
                if let Ok(Response::Catalogue(ids)) = a {
                    found.extend(ids.into_iter().take(crate::shelf::CATALOGUE));
                }
            }
            if found.len() == before {
                break;
            }
        }
        // the ones stored here first, then an even choice
        let mut v: Vec<ObjectId> = found.into_iter().collect();
        let own: BTreeSet<ObjectId> = self
            .store
            .list_manifests()
            .unwrap_or_default()
            .into_iter()
            .map(|m| m.0)
            .collect();
        v.sort_by_cached_key(|id| {
            (
                !own.contains(id),
                ObjectId::of(&[&seed, id.as_bytes().as_slice()].concat()),
            )
        });
        v.truncate(most);
        v
    }

    /// How everything in the catalogue stands.
    pub async fn survey(&self, cfg: &RescueConfig) -> Vec<Standing> {
        let ids = self.catalogue(cfg.look_at).await;
        let mut all: Vec<Standing> = futures::stream::iter(ids)
            .map(|id| async move { self.standing(&id, cfg.copies).await })
            .buffer_unordered(4)
            .filter_map(|s| async move { s })
            .collect()
            .await;
        all.sort_by(|a, b| (a.state, a.copies, &a.name).cmp(&(b.state, b.copies, &b.name)));
        all
    }

    /// One round: survey, decide, give up what others hold enough of, fetch what is most at risk.
    pub async fn rescue_once(&self, cfg: &RescueConfig) -> Result<RescueReport> {
        let all = self.survey(cfg).await;
        self.carry_out(&all, cfg).await
    }

    pub async fn carry_out(&self, all: &[Standing], cfg: &RescueConfig) -> Result<RescueReport> {
        let mut holds = Holds::load(&self.store)?;
        // what its owner removed or took over is no hold any more
        holds.0.retain(|r, _| self.store.load_envelope(r).is_ok());
        let free = ws_store::fsutil::free_space(self.store.root()).unwrap_or(0);
        let d = decide(&self.node.id().0, all, &holds, cfg, free);
        let mut rep = RescueReport {
            looked_at: all.len(),
            ..Default::default()
        };
        for s in all {
            *rep.states.entry(s.state.show()).or_default() += 1;
        }
        let name = |r: &ObjectId| {
            all.iter()
                .find(|s| s.root == *r)
                .map_or_else(|| r.to_string(), |s| s.name.clone())
        };
        for r in &d.release {
            self.release(r, &mut holds)?;
            rep.released.push(name(r));
        }
        for (r, take) in &d.fetch {
            // others may have begun meanwhile
            let now = self.standing(r, cfg.copies).await;
            if !now
                .is_some_and(|s| matches!(s.state, State::AtRisk | State::Thin | State::OriginOnly))
            {
                continue;
            }
            match self.hold(r, *take, &mut holds).await {
                Ok(n) => rep.fetched.push((name(r), n)),
                Err(e) => rep.failed.push((name(r), e.to_string())),
            }
        }
        rep.held_bytes = holds.bytes();
        Ok(rep)
    }

    /// Fetches a package, or as much of it as `take` bytes allow, to hold it for others.
    async fn hold(&self, root: &ObjectId, take: u64, holds: &mut Holds) -> Result<u64> {
        let m = self.pull_manifest(root, None).await?.manifest;
        self.store.pin(root)?;
        let _ = self.learn_about(root).await;
        // written down first: what an interruption leaves is then still counted and can be given up
        let whole = m.unique_bytes() <= take;
        let entry = Hold {
            since_unix: now_unix(),
            bytes: take.min(m.unique_bytes()),
            whole,
            from: "swarm".into(),
        };
        holds.0.insert(*root, entry);
        holds.save(&self.store)?;
        let share = if whole {
            None
        } else {
            Some(self.rarest(&m, take).await)
        };
        let r = self.fill(root, share.as_ref()).await.map(|f| f.report);
        let here: u64 = {
            let mut seen = BTreeSet::new();
            let new = |c: &&ChunkRef| seen.insert(c.id) && self.store.contains(&c.id);
            m.chunk_ids().filter(new).map(|c| u64::from(c.len)).sum()
        };
        if here == 0 {
            self.release(root, holds)?;
        } else if let Some(h) = holds.0.get_mut(root) {
            h.bytes = here;
            h.whole = r.as_ref().is_ok_and(|r| r.unavailable.is_empty()) && whole;
        }
        holds.save(&self.store)?;
        let r = r?;
        if here == 0 {
            return Err(ws_core::Error::Unavailable(*root));
        }
        if !r.unavailable.is_empty() {
            tracing::warn!(package = %root, missing = r.unavailable.len(), "held only in part: the rest is nowhere to be had now");
        }
        Ok(here)
    }

    /// The parts of a package fewest others have, `bytes` of them. Of a very large one a selection is looked at.
    async fn rarest(&self, m: &Manifest, bytes: u64) -> BTreeSet<ObjectId> {
        const LOOK_AT: usize = 1500;
        let mut stretches: BTreeMap<(usize, u64), Vec<ChunkRef>> = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for (i, f) in m.files.iter().enumerate() {
            let mut at = 0;
            for c in &f.chunks {
                if seen.insert(c.id) {
                    stretches
                        .entry((i, at / ws_store::web::STRETCH))
                        .or_default()
                        .push(*c);
                }
                at += u64::from(c.len);
            }
        }
        let me = self.node.id().0;
        let mut parts: Vec<Vec<ChunkRef>> = stretches.into_values().collect();
        parts.sort_by_cached_key(|p| ObjectId::of(&[me.as_slice(), p[0].id.as_bytes()].concat()));
        let rest = parts.split_off(parts.len().min(LOOK_AT));
        let mut counted: Vec<(usize, usize, Vec<ChunkRef>)> =
            futures::stream::iter(parts.into_iter().enumerate())
                .map(|(i, p)| async move { (self.holders(&p[0].id, &[]).await, i, p) })
                .buffer_unordered(8)
                .collect()
                .await;
        counted.sort_by_key(|c| (c.0, c.1));
        let mut out = BTreeSet::new();
        let mut left = bytes;
        // whole stretches: who has a part's first chunk has the part, for the next one who looks
        for part in counted.into_iter().map(|c| c.2).chain(rest) {
            let n: u64 = part.iter().map(|c| u64::from(c.len)).sum();
            if n <= left {
                left -= n;
                out.extend(part.iter().map(|c| c.id));
            }
        }
        out
    }

    /// Gives up a hold: the package's description goes, and those of its chunks that nothing else here needs.
    fn release(&self, root: &ObjectId, holds: &mut Holds) -> Result<()> {
        if let Ok(env) = self.store.load_envelope(root) {
            let ids = env.manifest.unique_chunk_ids();
            self.store.remove_manifest(root)?;
            self.store.clear_tombstone(root)?; // nobody decided against having it
            self.store.remove_unneeded(ids)?;
        }
        holds.0.remove(root);
        holds.save(&self.store)
    }

    /// Repeats [`Self::rescue_once`] until the task is dropped.
    pub fn start_rescue(
        self: &std::sync::Arc<Self>,
        cfg: RescueConfig,
        every: Duration,
    ) -> tokio::task::JoinHandle<()> {
        let this = self.clone();
        tokio::spawn(async move {
            loop {
                match this.rescue_once(&cfg).await {
                    Ok(r) => {
                        tracing::info!(states = ?r.states, fetched = ?r.fetched, released = ?r.released, failed = ?r.failed, held = r.held_bytes, "rescue")
                    }
                    Err(e) => tracing::warn!("rescue: {e}"),
                }
                // not all nodes at the same moment
                let jitter = f64::from(this.node.id().0[1]) / 255.0;
                tokio::time::sleep(every.mul_f64(0.75 + jitter / 2.0)).await;
            }
        })
    }

    /// Whether somebody this node believes says that the licence lets anyone pass the package on.
    pub fn may_be_shared(&self, root: &ObjectId) -> bool {
        if self.store.is_private(root) {
            return false;
        }
        let said = self.store.statements(root);
        let named = said.all().iter().find_map(|s| match &s.statement.claim {
            Claim::Named { license, .. } => license.clone(),
            _ => None,
        });
        let own = self
            .store
            .load_envelope(root)
            .ok()
            .and_then(|e| e.manifest.license);
        own.or(named).as_deref().is_some_and(redistributable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standing(n: u8, state: State, elsewhere: usize, gb: u64) -> Standing {
        Standing {
            root: ObjectId::from_bytes([n; 32]),
            name: format!("m{n}"),
            license: Some("mit".into()),
            bytes: gb << 30,
            copies: elsewhere,
            elsewhere,
            filling: 0,
            places: usize::from(state != State::AtRisk),
            places_gone: 0,
            state,
        }
    }

    fn cfg(gb: u64) -> RescueConfig {
        RescueConfig {
            budget: gb << 30,
            keep_free: 10 << 30,
            ..Default::default()
        }
    }

    fn held(list: &[(u8, u64)]) -> Holds {
        let one = |b: u64| Hold {
            since_unix: 0,
            bytes: b << 30,
            whole: true,
            from: "swarm".into(),
        };
        Holds(
            list.iter()
                .map(|(n, b)| (ObjectId::from_bytes([*n; 32]), one(*b)))
                .collect(),
        )
    }

    #[test]
    fn states_say_whether_the_outside_still_has_it() {
        for ((copies, filling, places), want) in [
            ((0, 0, 1), State::OriginOnly),
            ((1, 0, 1), State::Thin),
            ((1, 2, 1), State::Filling),
            ((3, 0, 1), State::Held),
            ((3, 0, 0), State::Rescued),
            ((2, 0, 0), State::AtRisk),
            ((0, 0, 0), State::Lost),
        ] {
            assert_eq!(State::of(copies, 3, filling, places), want);
        }
    }

    #[test]
    fn the_most_endangered_come_first_and_the_budget_holds() {
        let all = [
            standing(1, State::OriginOnly, 0, 5),
            standing(2, State::AtRisk, 2, 5),
            standing(3, State::AtRisk, 1, 5),
            standing(4, State::Thin, 1, 5),
            standing(5, State::Held, 4, 5),
        ];
        let d = decide(b"me", &all, &Holds::default(), &cfg(12), 1 << 40);
        let who: Vec<(u8, u64)> = d
            .fetch
            .iter()
            .map(|f| (f.0.as_bytes()[0], f.1 >> 30))
            .collect();
        assert_eq!(who, [(3, 5), (2, 5), (4, 2)], "the last one in part");
        // the disk decides where the budget would allow more
        let d = decide(b"me", &all, &Holds::default(), &cfg(12), 16 << 30);
        assert_eq!(d.fetch.iter().map(|f| f.1 >> 30).sum::<u64>(), 6);
        assert!(
            decide(b"me", &all, &Holds::default(), &cfg(12), 9 << 30)
                .fetch
                .is_empty()
        );
        // without a licence that allows it, nothing is spread
        let mut closed = standing(3, State::AtRisk, 1, 5);
        closed.license = Some("cc-by-nc-4.0".into());
        assert!(
            decide(b"me", &[closed], &Holds::default(), &cfg(12), 1 << 40)
                .fetch
                .is_empty()
        );
    }

    #[test]
    fn only_what_enough_others_have_is_given_up() {
        let mut all = vec![standing(1, State::AtRisk, 1, 5)];
        let mut mine = |n, elsewhere| {
            let mut s = standing(n, State::Held, elsewhere, 5);
            s.copies += 1;
            all.push(s);
        };
        mine(2, 3); // enough together with this node, too few without it
        mine(3, 4);
        mine(4, 9);
        let holds = held(&[(2, 5), (3, 5), (4, 5)]);
        let d = decide(b"me", &all, &holds, &cfg(15), 1 << 40);
        assert_eq!(d.release, [ObjectId::from_bytes([4; 32])]);
        assert_eq!(d.fetch, [(ObjectId::from_bytes([1; 32]), 5 << 30)]);
        // a budget of nothing: what only this node keeps alive stays
        let d = decide(b"me", &all, &holds, &cfg(0), 1 << 40);
        assert_eq!(d.release.len(), 2);
        assert!(d.fetch.is_empty() && !d.release.contains(&ObjectId::from_bytes([2; 32])));
    }

    #[test]
    fn nodes_choose_differently_among_equals() {
        let all: Vec<Standing> = (0..20).map(|n| standing(n, State::AtRisk, 1, 5)).collect();
        let first = |me: &[u8]| decide(me, &all, &Holds::default(), &cfg(5), 1 << 40).fetch[0].0;
        let picks: BTreeSet<ObjectId> = (0..20u8).map(|i| first(&[i])).collect();
        assert!(picks.len() > 8, "{}", picks.len());
    }
}
