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
const MAX_PROVIDERS_PER_KEY: usize = 32;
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
        if list.len() >= MAX_PROVIDERS_PER_KEY {
            return false;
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
            .map(|l| l.iter().filter(|r| r.expires_unix > now).cloned().collect())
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

    fn local(&self) -> Contact {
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
        for s in seeds {
            if s.id != self.local().id {
                match node.request(s, &Request::Ping { nonce: 0 }).await {
                    Ok(_) => self.observe(*s),
                    Err(e) => tracing::debug!(seed = %s.id, error = %e, "seed unreachable"),
                }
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
            tasks.push(async move { node.request(&c, &req).await });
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
        // shortlist ordered by distance; value = queried?
        let mut shortlist: BTreeMap<[u8; 32], (Contact, bool)> = BTreeMap::new();
        for s in seeds {
            shortlist.insert(s.id.distance(&target), (s, false));
        }
        let mut records = Vec::new();
        let mut failed: HashSet<NodeId> = HashSet::new();
        loop {
            let batch: Vec<Contact> = {
                let mut claimed = claimed.lock().unwrap_or_else(|p| p.into_inner());
                let picked: Vec<Contact> = shortlist
                    .values()
                    .filter(|(c, queried)| {
                        !queried
                            && !failed.contains(&c.id)
                            && !claimed.contains(&c.id)
                            && c.id != self.local().id
                    })
                    .take(ALPHA)
                    .map(|(c, _)| *c)
                    .collect();
                claimed.extend(picked.iter().map(|c| c.id));
                picked
            };
            if batch.is_empty() {
                break;
            }
            for c in &batch {
                if let Some(e) = shortlist.get_mut(&c.id.distance(&target)) {
                    e.1 = true;
                }
            }
            let mut tasks: FuturesUnordered<_> = batch
                .into_iter()
                .map(|c| async move {
                    let req = match providers_of {
                        Some(key) => Request::FindProviders { key },
                        None => Request::FindNode { target },
                    };
                    (c, node.request(&c, &req).await)
                })
                .collect();
            while let Some((c, res)) = tasks.next().await {
                let (list, found) = match res {
                    Ok(Response::Nodes(l)) => (l, Vec::new()),
                    Ok(Response::Providers { records, closer }) => (closer, records),
                    _ => {
                        failed.insert(c.id);
                        self.table().mark_failed(&c.id);
                        continue;
                    }
                };
                self.observe(c);
                records.extend(found);
                for n in list {
                    if n.id != self.local().id {
                        shortlist
                            .entry(n.id.distance(&target))
                            .or_insert((n, false));
                    }
                }
            }
            // Converged when the K closest known nodes have all been queried.
            let top_done = shortlist
                .values()
                .filter(|(c, _)| !failed.contains(&c.id))
                .take(K)
                .all(|(_, q)| *q);
            if top_done {
                break;
            }
        }
        let closest = shortlist
            .values()
            .filter(|(c, q)| *q && !failed.contains(&c.id))
            .take(K)
            .map(|(c, _)| *c)
            .collect();
        (closest, records)
    }
}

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
        for n in 10..(10 + MAX_PROVIDERS_PER_KEY as u8 + 5) {
            s.add(key, rec(n, now_unix() + 100));
        }
        assert!(s.get(&key).len() <= MAX_PROVIDERS_PER_KEY);
        s.map.get_mut(&key).unwrap()[0].expires_unix = now_unix() - 1; // lapse one record
        assert_eq!(s.purge(), 1);
        assert!(s.get(&key).iter().all(|r| r.expires_unix > now_unix()));
    }
}
