//! Kademlia DHT: routing table, authenticated provider records, and
//! iterative lookups over disjoint paths.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures::stream::{FuturesUnordered, StreamExt};
use ws_core::ObjectId;

use crate::identity::NodeId;
use crate::node::{Node, Peer};
use crate::proto::{Contact, ProviderKind, ProviderRecord, Request, Response};

/// Bucket size and lookup parallelism.
pub const K: usize = 20;
pub const ALPHA: usize = 3;
const REPLACEMENT_CACHE: usize = 8;
const MAX_STRIKES: u32 = 3;
/// Provider-record limits.
pub const MAX_TTL_SECS: u32 = 24 * 3600;
const MAX_PROVIDERS_PER_KEY: usize = 512;
/// Records of one key from one public network (/24, or /48 for IPv6): identities are free, addresses are not.
const MAX_PROVIDERS_PER_NET: usize = 32;
/// Records in one answer, drawn at random when there are more.
const MAX_ANSWER: usize = 128;
const MAX_KEYS_PER_NODE: usize = 200_000;
const MAX_KEYS_TOTAL: usize = 2_000_000;

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn cmp_distance(a: &[u8; 32], b: &[u8; 32]) -> std::cmp::Ordering {
    a.cmp(b)
}

// ───────────────────────── routing table ─────────────────────────

#[derive(Clone, Debug)]
struct Entry {
    contact: Contact,
    last_seen: Instant,
    strikes: u32,
}

pub struct RoutingTable {
    local: NodeId,
    buckets: Vec<Vec<Entry>>,
    replacements: Vec<Vec<Contact>>,
}

impl RoutingTable {
    pub fn new(local: NodeId) -> Self {
        RoutingTable {
            local,
            buckets: vec![Vec::new(); 256],
            replacements: vec![Vec::new(); 256],
        }
    }

    fn bucket_of(&self, id: &NodeId) -> Option<usize> {
        let d = self.local.distance(&id.0);
        let mut lz = 0usize;
        for byte in d {
            if byte == 0 {
                lz += 8;
            } else {
                lz += byte.leading_zeros() as usize;
                break;
            }
        }
        if lz >= 256 { None } else { Some(255 - lz) }
    }

    /// Records a live contact. Full buckets keep long-lived entries and park
    /// newcomers in a replacement cache (the standard Kademlia preference
    /// for old, proven contacts).
    pub fn observe(&mut self, c: Contact) {
        let Some(b) = self.bucket_of(&c.id) else {
            return;
        };
        let bucket = &mut self.buckets[b];
        if let Some(pos) = bucket.iter().position(|e| e.contact.id == c.id) {
            let mut e = bucket.remove(pos);
            e.contact = c;
            e.last_seen = Instant::now();
            e.strikes = 0;
            bucket.push(e);
        } else if bucket.len() < K {
            bucket.push(Entry {
                contact: c,
                last_seen: Instant::now(),
                strikes: 0,
            });
        } else {
            let cache = &mut self.replacements[b];
            cache.retain(|x| x.id != c.id);
            cache.push(c);
            if cache.len() > REPLACEMENT_CACHE {
                cache.remove(0);
            }
        }
    }

    pub fn mark_failed(&mut self, id: &NodeId) {
        let Some(b) = self.bucket_of(id) else { return };
        let bucket = &mut self.buckets[b];
        if let Some(pos) = bucket.iter().position(|e| e.contact.id == *id) {
            bucket[pos].strikes += 1;
            if bucket[pos].strikes >= MAX_STRIKES {
                bucket.remove(pos);
                if let Some(next) = self.replacements[b].pop() {
                    bucket.push(Entry {
                        contact: next,
                        last_seen: Instant::now(),
                        strikes: 0,
                    });
                }
            }
        }
    }

    pub fn closest(&self, target: &[u8; 32], n: usize) -> Vec<Contact> {
        let mut all: Vec<&Entry> = self.buckets.iter().flatten().collect();
        all.sort_by(|a, b| {
            cmp_distance(
                &a.contact.id.distance(target),
                &b.contact.id.distance(target),
            )
        });
        all.into_iter().take(n).map(|e| e.contact).collect()
    }

    pub fn len(&self) -> usize {
        self.buckets.iter().map(Vec::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Buckets (other than empty ones) not touched for `age`, for refresh.
    pub fn stale_buckets(&self, age: Duration) -> Vec<usize> {
        self.buckets
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.is_empty() && b.iter().all(|e| e.last_seen.elapsed() > age))
            .map(|(i, _)| i)
            .collect()
    }
}

// ───────────────────────── provider store ─────────────────────────

/// A random number below `n`, which must not be 0.
fn any_below(n: usize) -> usize {
    use rand_core::RngCore;
    (rand_core::OsRng.next_u64() % n as u64) as usize
}

/// The network a public address belongs to; `None` at home, where one network is all there is.
fn network_of(ip: std::net::IpAddr) -> Option<u64> {
    if !crate::node::is_public(ip) {
        return None;
    }
    Some(match ip {
        std::net::IpAddr::V4(v) => u64::from(u32::from(v) >> 8),
        std::net::IpAddr::V6(v) => (1 << 63) | (u128::from(v) >> 80) as u64,
    })
}

#[derive(Default)]
pub struct ProviderStore {
    map: HashMap<ObjectId, Vec<ProviderRecord>>,
    per_node: HashMap<NodeId, usize>,
}

impl ProviderStore {
    pub fn add(&mut self, key: ObjectId, rec: ProviderRecord) -> bool {
        let now = now_unix();
        let list = self.map.entry(key).or_default();
        if let Some(existing) = list.iter_mut().find(|r| r.node == rec.node) {
            *existing = rec; // refresh
            return true;
        }
        list.retain(|r| r.expires_unix > now);
        if let Some(net) = network_of(rec.addr.ip())
            && list
                .iter()
                .filter(|r| network_of(r.addr.ip()) == Some(net))
                .count()
                >= MAX_PROVIDERS_PER_NET
        {
            return false;
        }
        // A full list must not be closed to newcomers, or whoever comes first with enough identities owns the key.
        if list.len() >= MAX_PROVIDERS_PER_KEY {
            let out = list.swap_remove(any_below(list.len()));
            if let Some(n) = self.per_node.get_mut(&out.node) {
                *n = n.saturating_sub(1);
            }
        }
        let count = self.per_node.entry(rec.node).or_default();
        if *count >= MAX_KEYS_PER_NODE {
            return false;
        }
        *count += 1;
        list.push(rec);
        if self.map.len() > MAX_KEYS_TOTAL {
            self.purge();
        }
        true
    }

    pub fn get(&self, key: &ObjectId) -> Vec<ProviderRecord> {
        let now = now_unix();
        self.map
            .get(key)
            .map(|l| {
                let mut live: Vec<ProviderRecord> =
                    l.iter().filter(|r| r.expires_unix > now).cloned().collect();
                for i in 0..live.len().min(MAX_ANSWER) {
                    let other = i + any_below(live.len() - i);
                    live.swap(i, other);
                }
                live.truncate(MAX_ANSWER);
                live
            })
            .unwrap_or_default()
    }

    pub fn purge(&mut self) -> usize {
        let now = now_unix();
        let mut removed = 0;
        let mut per_node: HashMap<NodeId, usize> = HashMap::new();
        self.map.retain(|_, list| {
            let before = list.len();
            list.retain(|r| r.expires_unix > now);
            removed += before - list.len();
            for r in list.iter() {
                *per_node.entry(r.node).or_default() += 1;
            }
            !list.is_empty()
        });
        self.per_node = per_node;
        removed
    }

    pub fn keys(&self) -> usize {
        self.map.len()
    }
}

// ───────────────────────────── the DHT ─────────────────────────────

pub struct Dht {
    local: Mutex<Contact>,
    table: Mutex<RoutingTable>,
    store: Mutex<ProviderStore>,
}

#[derive(Clone, Debug, Default)]
pub struct LookupOptions {
    /// Number of disjoint lookup paths (≥1). Using 2+ makes it much harder
    /// for an adversary controlling a region of the keyspace to eclipse a key.
    pub paths: usize,
}

impl Dht {
    pub fn new(local: Contact) -> Self {
        Dht {
            local: Mutex::new(local),
            table: Mutex::new(RoutingTable::new(local.id)),
            store: Mutex::new(ProviderStore::default()),
        }
    }

    /// This node, as it describes itself to others.
    pub fn local(&self) -> Contact {
        *self.local.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Records the address the node actually bound to (known only after the
    /// socket is open); provider records we publish about ourselves use it.
    pub fn set_local_addr(&self, addr: std::net::SocketAddr) {
        self.local.lock().unwrap_or_else(|p| p.into_inner()).addr = addr;
    }

    fn table(&self) -> std::sync::MutexGuard<'_, RoutingTable> {
        self.table.lock().unwrap_or_else(|p| p.into_inner())
    }
    fn store(&self) -> std::sync::MutexGuard<'_, ProviderStore> {
        self.store.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn observe(&self, c: Contact) {
        if c.id != self.local().id {
            self.table().observe(c);
        }
    }

    pub fn routing_len(&self) -> usize {
        self.table().len()
    }

    pub fn closest_known(&self, target: &[u8; 32], n: usize) -> Vec<Contact> {
        self.table().closest(target, n)
    }

    pub fn local_providers(&self, key: &ObjectId) -> Vec<ProviderRecord> {
        self.store().get(key)
    }

    pub fn purge_expired(&self) -> usize {
        self.store().purge()
    }

    pub fn stored_keys(&self) -> usize {
        self.store().keys()
    }

    /// Serves DHT requests; `None` for requests that are not DHT business.
    pub fn handle(&self, peer: Peer, req: &Request) -> Option<Response> {
        self.observe(Contact {
            id: peer.id,
            addr: peer.addr,
        });
        match req {
            Request::FindNode { target } => Some(Response::Nodes(self.table().closest(target, K))),
            Request::FindProviders { key } => {
                let records = self.store().get(key);
                let closer = self.table().closest(key.as_bytes(), K);
                Some(Response::Providers { records, closer })
            }
            Request::AddProvider {
                key,
                kind,
                ttl_secs,
            } => {
                if let ProviderKind::Fragments(f) = kind
                    && (f.is_empty() || f.len() > u16::MAX as usize)
                {
                    return Some(Response::Error("invalid fragment list".into()));
                }
                // The provider is the authenticated sender; claims about
                // anyone else's identity are impossible by construction.
                let rec = ProviderRecord {
                    node: peer.id,
                    addr: peer.addr,
                    kind: kind.clone(),
                    expires_unix: now_unix() + (*ttl_secs).min(MAX_TTL_SECS) as u64,
                };
                Some(if self.store().add(*key, rec) {
                    Response::Ok
                } else {
                    Response::Busy { retry_ms: 60_000 }
                })
            }
            _ => None,
        }
    }

    // ───────────────────────── client side ─────────────────────────

    /// Joins the network through `seeds`.
    pub async fn bootstrap(&self, node: &Node, seeds: &[Contact]) -> usize {
        let asked = seeds.iter().filter(|s| s.id != self.local().id);
        let mut answers: FuturesUnordered<_> = asked
            .map(|s| async move { (s, node.request(s, &Request::Ping { nonce: 0 }).await) })
            .collect();
        // once somebody has answered, the others get a moment more
        let mut limit = Duration::from_secs(30);
        while let Ok(Some((s, r))) = tokio::time::timeout(limit, answers.next()).await {
            match r {
                Ok(_) => {
                    self.observe(*s);
                    limit = Duration::from_millis(500);
                }
                Err(e) => tracing::debug!(seed = %s.id, error = %e, "seed unreachable"),
            }
        }
        // Looking up our own id fills the buckets nearest to us.
        self.lookup_nodes(node, self.local().id.0, &LookupOptions { paths: 1 })
            .await;
        self.routing_len()
    }

    /// Iterative lookup of the `K` nodes closest to `target`.
    pub async fn lookup_nodes(
        &self,
        node: &Node,
        target: [u8; 32],
        opts: &LookupOptions,
    ) -> Vec<Contact> {
        self.lookup(node, target, None, opts).await.0
    }

    /// Finds providers for `key`, following the DHT towards it.
    pub async fn find_providers(
        &self,
        node: &Node,
        key: &ObjectId,
        opts: &LookupOptions,
    ) -> Vec<ProviderRecord> {
        let mut recs = self.local_providers(key);
        recs.extend(self.lookup(node, *key.as_bytes(), Some(*key), opts).await.1);
        let mut seen = HashSet::new();
        recs.retain(|r| seen.insert(r.node));
        recs
    }

    /// Announces that this node serves `key` to the nodes closest to it.
    pub async fn announce(
        &self,
        node: &Node,
        key: &ObjectId,
        kind: ProviderKind,
        ttl_secs: u32,
    ) -> usize {
        // We serve this key ourselves, so our own store answers for it too.
        let me = self.local();
        self.store().add(
            *key,
            ProviderRecord {
                node: me.id,
                addr: me.addr,
                kind: kind.clone(),
                expires_unix: now_unix() + ttl_secs.min(MAX_TTL_SECS) as u64,
            },
        );
        let closest = self
            .lookup_nodes(node, *key.as_bytes(), &LookupOptions { paths: 1 })
            .await;
        let mut ok = 0;
        let mut tasks = FuturesUnordered::new();
        for c in closest.into_iter().take(K) {
            let req = Request::AddProvider {
                key: *key,
                kind: kind.clone(),
                ttl_secs,
            };
            // an announcement that is refused and not repeated makes what is here impossible to find until the next round
            let patience = Duration::from_secs(20);
            tasks.push(async move { node.probe_patiently(&c, &req, patience).await });
        }
        while let Some(r) = tasks.next().await {
            if matches!(r, Ok(Response::Ok)) {
                ok += 1;
            }
        }
        ok
    }

    async fn lookup(
        &self,
        node: &Node,
        target: [u8; 32],
        providers_of: Option<ObjectId>,
        opts: &LookupOptions,
    ) -> (Vec<Contact>, Vec<ProviderRecord>) {
        let paths = opts.paths.max(1);
        let seeds = self.table().closest(&target, K * paths.min(3));
        let claimed = Mutex::new(HashSet::<NodeId>::new());
        let futs = (0..paths).map(|p| {
            // Deal seeds round-robin so each path starts from different nodes.
            let mine: Vec<Contact> = seeds
                .iter()
                .enumerate()
                .filter(|(i, _)| i % paths == p)
                .map(|(_, c)| *c)
                .collect();
            self.lookup_path(node, target, providers_of, mine, &claimed)
        });
        let results = futures::future::join_all(futs).await;
        let mut contacts: BTreeMap<[u8; 32], Contact> = BTreeMap::new();
        let mut records = Vec::new();
        for (c, r) in results {
            for x in c {
                contacts.insert(x.id.distance(&target), x);
            }
            records.extend(r);
        }
        (contacts.into_values().take(K).collect(), records)
    }

    async fn lookup_path(
        &self,
        node: &Node,
        target: [u8; 32],
        providers_of: Option<ObjectId>,
        seeds: Vec<Contact>,
        claimed: &Mutex<HashSet<NodeId>>,
    ) -> (Vec<Contact>, Vec<ProviderRecord>) {
        // everyone heard of, by distance
        let mut heard: BTreeMap<[u8; 32], (Contact, Asked)> = BTreeMap::new();
        for s in seeds {
            heard.insert(s.id.distance(&target), (s, Asked::No));
        }
        let mut records = Vec::new();
        let mut waiting = FuturesUnordered::new();
        let started = Instant::now();
        loop {
            // Peers that do not answer at once keep their chance to, but no longer hold a place: a lookup must not wait for
            // the dead or the invented. Only so many of those may pile up.
            let quick = heard
                .values()
                .filter(|(_, a)| matches!(a, Asked::At(t) if t.elapsed() < SLOW))
                .count();
            for _ in quick..ALPHA {
                if waiting.len() >= MOST_WAITING {
                    break;
                }
                let mut claimed = claimed.lock().unwrap_or_else(|p| p.into_inner());
                // among the K closest that are not known to be useless
                let next = heard
                    .values_mut()
                    .filter(|(_, a)| match a {
                        Asked::No | Asked::Answered => true,
                        Asked::At(t) => t.elapsed() < SLOW,
                        Asked::Failed => false,
                    })
                    .take(K)
                    .find(|(c, a)| {
                        *a == Asked::No && !claimed.contains(&c.id) && c.id != self.local().id
                    });
                let Some((c, asked)) = next else { break };
                claimed.insert(c.id);
                *asked = Asked::At(Instant::now());
                let c = *c;
                waiting.push(async move {
                    let req = match providers_of {
                        Some(key) => Request::FindProviders { key },
                        None => Request::FindNode { target },
                    };
                    (c, node.probe_patiently(&c, &req, SLOW).await)
                });
            }
            let quick = heard
                .values()
                .any(|(_, a)| matches!(a, Asked::At(t) if t.elapsed() < SLOW));
            if !quick {
                // the K closest useful peers have answered; what is still out is slow
                break;
            }
            let Ok(Some((c, res))) =
                tokio::time::timeout(Duration::from_millis(50), waiting.next()).await
            else {
                if started.elapsed() > LONGEST {
                    break;
                }
                continue;
            };
            let (list, found) = match res {
                Ok(Response::Nodes(l)) => (l, Vec::new()),
                Ok(Response::Providers { records, closer }) => (closer, records),
                // alive, but asked too much by us: no reason to forget it
                Ok(Response::Busy { .. }) => {
                    if let Some(e) = heard.get_mut(&c.id.distance(&target)) {
                        e.1 = Asked::Failed;
                    }
                    continue;
                }
                _ => {
                    if let Some(e) = heard.get_mut(&c.id.distance(&target)) {
                        e.1 = Asked::Failed;
                    }
                    self.table().mark_failed(&c.id);
                    continue;
                }
            };
            if let Some(e) = heard.get_mut(&c.id.distance(&target)) {
                e.1 = Asked::Answered;
            }
            self.observe(c);
            records.extend(found.into_iter().take(MAX_ANSWER));
            // nobody has reason to name more than a bucket's worth
            for n in list.into_iter().take(K) {
                if n.id != self.local().id {
                    heard
                        .entry(n.id.distance(&target))
                        .or_insert((n, Asked::No));
                }
            }
        }
        // those that never answered count against the table, or they would be tried first again
        for (c, a) in heard.values() {
            if matches!(a, Asked::At(_)) {
                self.table().mark_failed(&c.id);
            }
        }
        let closest = heard
            .values()
            .filter(|(_, a)| *a == Asked::Answered)
            .take(K)
            .map(|(c, _)| *c)
            .collect();
        (closest, records)
    }
}

/// Where a lookup stands with a peer it has heard of.
#[derive(Clone, Copy, PartialEq)]
enum Asked {
    No,
    At(Instant),
    Answered,
    Failed,
}

/// A peer that has not answered after this long no longer holds up a lookup.
const SLOW: Duration = Duration::from_millis(400);
/// Most unanswered questions of one lookup path.
const MOST_WAITING: usize = 24;
/// No lookup path takes longer, whatever it is told.
const LONGEST: Duration = Duration::from_secs(10);

// ───────────────────────── routing-table persistence ─────────────────────────

const ROUTING_MAGIC: &[u8; 6] = b"WSRT\x00\x01";
/// The most contacts a saved routing table may hold, on write and on read.
pub const MAX_SAVED_CONTACTS: usize = 4096;

/// Serialises contacts for [`Dht::save_routing`]: a magic/version header, then a postcard list.
pub fn encode_contacts(contacts: &[Contact]) -> Vec<u8> {
    let mut out = ROUTING_MAGIC.to_vec();
    let list: Vec<&Contact> = contacts.iter().take(MAX_SAVED_CONTACTS).collect();
    out.extend(postcard::to_stdvec(&list).unwrap_or_default());
    out
}

/// Parses a saved routing table. The file is untrusted (it may be truncated, corrupt or planted), so
/// anything but a well-formed, size-capped list yields `None`; it never panics.
pub fn decode_contacts(bytes: &[u8]) -> Option<Vec<Contact>> {
    let body = bytes.strip_prefix(ROUTING_MAGIC.as_slice())?;
    let (list, rest): (Vec<Contact>, &[u8]) = postcard::take_from_bytes(body).ok()?;
    if !rest.is_empty() || list.len() > MAX_SAVED_CONTACTS {
        return None;
    }
    Some(list)
}

impl Dht {
    /// Every contact currently in the routing table.
    pub fn contacts_snapshot(&self) -> Vec<Contact> {
        self.table()
            .buckets
            .iter()
            .flatten()
            .map(|e| e.contact)
            .collect()
    }

    /// Writes the routing table to `path` atomically (temporary file, then rename).
    pub fn save_routing(&self, path: &std::path::Path) -> std::io::Result<usize> {
        let contacts = self.contacts_snapshot();
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, encode_contacts(&contacts))?;
        std::fs::rename(&tmp, path)?;
        Ok(contacts.len().min(MAX_SAVED_CONTACTS))
    }
}

/// Reads contacts saved by [`Dht::save_routing`]. They are *hints*: nothing here has been contacted, so
/// callers must ping them (as [`Dht::bootstrap`] does for seeds) before treating them as live. A missing
/// or malformed file yields no hints.
pub fn load_routing_hints(path: &std::path::Path) -> Vec<Contact> {
    std::fs::read(path)
        .ok()
        .and_then(|b| decode_contacts(&b))
        .unwrap_or_default()
}

/// Refreshes provider expiry by re-announcing; returns the TTL to use so
/// that re-announcement happens well before expiry.
pub fn reannounce_interval(ttl_secs: u32) -> Duration {
    Duration::from_secs((ttl_secs / 2).max(30) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contact(n: u8) -> Contact {
        Contact {
            id: NodeId([n; 32]),
            addr: "127.0.0.1:1".parse().unwrap(),
        }
    }

    #[test]
    fn closest_is_sorted_by_xor_distance() {
        let local = NodeId([0; 32]);
        let mut t = RoutingTable::new(local);
        for n in 1..=50u8 {
            t.observe(contact(n));
        }
        let target = [3u8; 32];
        let got = t.closest(&target, 10);
        let mut want: Vec<_> = (1..=50u8).map(contact).collect();
        want.sort_by_key(|c| c.id.distance(&target));
        assert_eq!(got, want[..10].to_vec());
        assert_eq!(t.closest(&target, 1000).len(), 50);
    }

    #[test]
    fn full_bucket_prefers_old_contacts_and_promotes_replacements() {
        let local = NodeId([0; 32]);
        let mut t = RoutingTable::new(local);
        // craft ids sharing the same bucket (top bit set, all differ below)
        let mk = |i: u8| {
            let mut id = [0u8; 32];
            id[0] = 0x80;
            id[31] = i;
            Contact {
                id: NodeId(id),
                addr: "127.0.0.1:1".parse().unwrap(),
            }
        };
        for i in 0..(K as u8 + 5) {
            t.observe(mk(i));
        }
        assert_eq!(t.len(), K, "bucket must not exceed K");
        assert!(
            t.closest(&[0x80; 32], K).iter().any(|c| c.id == mk(0).id),
            "oldest contact kept"
        );
        for _ in 0..MAX_STRIKES {
            t.mark_failed(&mk(0).id);
        }
        assert_eq!(t.len(), K, "failed contact replaced from cache");
        assert!(!t.closest(&[0x80; 32], 100).iter().any(|c| c.id == mk(0).id));
    }

    #[test]
    fn self_is_never_inserted() {
        let local = NodeId([7; 32]);
        let mut t = RoutingTable::new(local);
        t.observe(Contact {
            id: local,
            addr: "127.0.0.1:1".parse().unwrap(),
        });
        assert!(t.is_empty());
    }

    #[test]
    fn provider_store_expires_caps_and_refreshes() {
        let mut s = ProviderStore::default();
        let key = ObjectId::of(b"k");
        let rec = |n: u8, exp: u64| ProviderRecord {
            node: NodeId([n; 32]),
            addr: "127.0.0.1:1".parse().unwrap(),
            kind: ProviderKind::Whole,
            expires_unix: exp,
        };
        assert!(s.add(key, rec(1, now_unix() + 100)));
        assert!(s.add(key, rec(2, now_unix() - 1))); // already expired
        assert_eq!(s.get(&key).len(), 1);
        s.add(key, rec(1, now_unix() + 500)); // refresh, not duplicate
        assert_eq!(s.get(&key).len(), 1);
        // a crowd cannot close the list to those who come later
        let many = |i: usize, ip: [u8; 4]| ProviderRecord {
            node: NodeId(*ObjectId::of(&i.to_le_bytes()).as_bytes()),
            addr: (ip, 1).into(),
            kind: ProviderKind::Whole,
            expires_unix: now_unix() + 100,
        };
        for i in 0..2 * MAX_PROVIDERS_PER_KEY {
            assert!(s.add(key, many(i, [127, 0, 0, 1])));
        }
        assert_eq!(s.map[&key].len(), MAX_PROVIDERS_PER_KEY);
        assert_eq!(s.get(&key).len(), MAX_ANSWER);
        let late = many(9999, [127, 0, 0, 1]);
        assert!(s.add(key, late.clone()) && s.map[&key].iter().any(|r| r.node == late.node));
        // but one public network has only so many places
        let one = ObjectId::of(b"one network");
        let got = (0..100).filter(|i| s.add(one, many(*i, [8, 8, 8, *i as u8])));
        assert_eq!(got.count(), MAX_PROVIDERS_PER_NET);
        assert!(s.add(one, many(500, [8, 8, 9, 1])));
        s.map.get_mut(&key).unwrap()[0].expires_unix = now_unix() - 1; // lapse one record
        assert_eq!(s.purge(), 1);
        assert!(s.get(&key).iter().all(|r| r.expires_unix > now_unix()));
    }
}
