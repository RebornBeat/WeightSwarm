use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use ws_core::ObjectId;
use ws_net::dht::{Dht, LookupOptions};
use ws_net::*;

struct DhtHandler(Arc<Dht>);

#[async_trait]
impl Handler for DhtHandler {
    async fn handle(&self, peer: Peer, req: Request) -> Response {
        if let Some(r) = self.0.handle(peer, &req) {
            return r;
        }
        match req {
            Request::Ping { nonce } => Response::Pong { nonce },
            _ => Response::Error("unsupported".into()),
        }
    }
}

struct Member {
    node: Arc<Node>,
    dht: Arc<Dht>,
}

async fn spawn() -> Member {
    let cfg = NodeConfig {
        listen: "127.0.0.1:0".parse().unwrap(),
        request_timeout: Duration::from_secs(3),
        connect_timeout: Duration::from_secs(2),
        ..Default::default()
    };
    // Node needs its address before the Dht exists; bind first with a
    // forwarding handler that the Dht is installed into afterwards.
    let slot: Arc<std::sync::OnceLock<Arc<Dht>>> = Arc::new(std::sync::OnceLock::new());
    struct Late(Arc<std::sync::OnceLock<Arc<Dht>>>);
    #[async_trait]
    impl Handler for Late {
        async fn handle(&self, peer: Peer, req: Request) -> Response {
            match self.0.get() {
                Some(d) => DhtHandler(d.clone()).handle(peer, req).await,
                None => Response::Busy { retry_ms: 10 },
            }
        }
    }
    let node = Node::start(
        Identity::generate().unwrap(),
        cfg,
        Arc::new(Late(slot.clone())),
    )
    .await
    .unwrap();
    let dht = Arc::new(Dht::new(node.contact()));
    slot.set(dht.clone()).ok();
    Member { node, dht }
}

async fn network(n: usize) -> Vec<Member> {
    let mut members = vec![spawn().await];
    let seed = members[0].node.contact();
    for _ in 1..n {
        let m = spawn().await;
        m.dht.bootstrap(&m.node, &[seed]).await;
        members.push(m);
    }
    // a second round lets early joiners learn about later ones
    for m in &members {
        m.dht.bootstrap(&m.node, &[seed]).await;
    }
    members
}

#[tokio::test]
async fn lookup_finds_the_truly_closest_nodes() {
    let net = network(24).await;
    let target = *ObjectId::of(b"some-key").as_bytes();
    let mut truth: Vec<_> = net.iter().map(|m| m.node.id()).collect();
    truth.sort_by_key(|id| id.distance(&target));
    let found = net[7]
        .dht
        .lookup_nodes(&net[7].node, target, &LookupOptions { paths: 1 })
        .await;
    assert!(!found.is_empty());
    // the very closest node in the network must be among the results
    let closest = truth.iter().find(|id| **id != net[7].node.id()).unwrap();
    assert!(
        found.iter().any(|c| c.id == *closest),
        "closest node not found"
    );
    // and results are ordered by distance
    let ds: Vec<_> = found.iter().map(|c| c.id.distance(&target)).collect();
    assert!(ds.windows(2).all(|w| w[0] <= w[1]));
}

#[tokio::test]
async fn announced_providers_are_found_from_elsewhere() {
    let net = network(20).await;
    let key = ObjectId::of(b"chunk-xyz");
    let acks = net[3]
        .dht
        .announce(&net[3].node, &key, ProviderKind::Whole, 600)
        .await;
    assert!(acks >= 1);
    for finder in [0usize, 11, 19] {
        let recs = net[finder]
            .dht
            .find_providers(&net[finder].node, &key, &LookupOptions { paths: 2 })
            .await;
        let rec = recs
            .iter()
            .find(|r| r.node == net[3].node.id())
            .unwrap_or_else(|| panic!("node {finder} did not find provider"));
        assert_eq!(rec.kind, ProviderKind::Whole);
        // the recorded address is the authenticated sender's, not a claim
        assert_eq!(rec.addr.port(), net[3].node.local_addr().port());
    }
    let nothing = net[5]
        .dht
        .find_providers(
            &net[5].node,
            &ObjectId::of(b"nobody has this"),
            &LookupOptions::default(),
        )
        .await;
    assert!(nothing.is_empty());
}

#[tokio::test]
async fn fragment_provider_records_and_validation() {
    let net = network(8).await;
    let key = ObjectId::of(b"frag-chunk");
    net[1]
        .dht
        .announce(
            &net[1].node,
            &key,
            ProviderKind::Fragments(vec![3, 9, 27]),
            600,
        )
        .await;
    let recs = net[2]
        .dht
        .find_providers(&net[2].node, &key, &LookupOptions::default())
        .await;
    assert_eq!(recs[0].kind, ProviderKind::Fragments(vec![3, 9, 27]));
    // an empty fragment list is rejected by the storing node
    let r = net[0]
        .node
        .request(
            &net[4].node.contact(),
            &Request::AddProvider {
                key,
                kind: ProviderKind::Fragments(vec![]),
                ttl_secs: 60,
            },
        )
        .await
        .unwrap();
    assert!(matches!(r, Response::Error(_)));
}

#[tokio::test]
async fn lookups_survive_dead_nodes() {
    let net = network(16).await;
    let key = ObjectId::of(b"resilient");
    net[2]
        .dht
        .announce(&net[2].node, &key, ProviderKind::Whole, 600)
        .await;
    for m in &net[8..14] {
        m.node.shutdown().await;
    }
    let recs = net[15]
        .dht
        .find_providers(&net[15].node, &key, &LookupOptions { paths: 2 })
        .await;
    assert!(recs.iter().any(|r| r.node == net[2].node.id()));
}

#[tokio::test]
async fn ttl_is_capped() {
    let net = network(3).await;
    let key = ObjectId::of(b"ttl");
    net[0]
        .node
        .request(
            &net[1].node.contact(),
            &Request::AddProvider {
                key,
                kind: ProviderKind::Whole,
                ttl_secs: u32::MAX,
            },
        )
        .await
        .unwrap();
    let recs = net[1].dht.local_providers(&key);
    assert_eq!(recs.len(), 1);
    assert!(recs[0].expires_unix <= ws_net::dht::now_unix() + ws_net::dht::MAX_TTL_SECS as u64 + 1);
}

// ───────────────────────── routing-table persistence ─────────────────────────

fn contact(i: u8) -> Contact {
    Contact {
        id: NodeId([i; 32]),
        addr: format!("10.0.0.{i}:7447").parse().unwrap(),
    }
}

#[test]
fn saved_routing_tables_round_trip_and_reject_damage() {
    use ws_net::dht::{MAX_SAVED_CONTACTS, decode_contacts, encode_contacts};
    let contacts: Vec<Contact> = (1..=40).map(contact).collect();
    let bytes = encode_contacts(&contacts);
    assert_eq!(decode_contacts(&bytes).unwrap(), contacts);
    assert_eq!(
        decode_contacts(&encode_contacts(&[])).unwrap(),
        Vec::<Contact>::new()
    );
    // wrong magic, truncation and trailing bytes are all refused
    assert!(decode_contacts(b"nonsense").is_none() && decode_contacts(&[]).is_none());
    assert!(decode_contacts(&bytes[..bytes.len() - 3]).is_none());
    let mut long = bytes.clone();
    long.push(0);
    assert!(decode_contacts(&long).is_none());
    // the writer caps the list
    let many: Vec<Contact> = (0..MAX_SAVED_CONTACTS + 50)
        .map(|i| Contact {
            id: NodeId([(i % 250) as u8; 32]),
            addr: "10.0.0.1:1".parse().unwrap(),
        })
        .collect();
    assert_eq!(
        decode_contacts(&encode_contacts(&many)).unwrap().len(),
        MAX_SAVED_CONTACTS
    );
}

#[test]
fn seeded_mutations_of_a_saved_routing_table_never_panic() {
    use ws_net::dht::{decode_contacts, encode_contacts};
    let good = encode_contacts(&(1..=20).map(contact).collect::<Vec<_>>());
    let mut r = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        r
    };
    for _ in 0..5000 {
        let mut b = good.clone();
        for _ in 0..1 + next() % 8 {
            let at = (next() % b.len() as u64) as usize;
            match next() % 3 {
                0 => b[at] = next() as u8,
                1 => b.truncate(at.max(1)),
                _ => b.insert(at, next() as u8),
            }
        }
        let _ = decode_contacts(&b); // a result either way; the point is that it returns
    }
}

#[tokio::test]
async fn a_dht_saves_its_routing_table_and_a_missing_file_gives_no_hints() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("routing.bin");
    assert!(ws_net::dht::load_routing_hints(&path).is_empty());
    let dht = Dht::new(contact(200));
    for i in 1..=30 {
        dht.observe(contact(i));
    }
    // full buckets park newcomers in a replacement cache, so the table can hold fewer than 30
    let held = dht.contacts_snapshot().len();
    assert!(held > 0 && held <= 30);
    assert_eq!(dht.save_routing(&path).unwrap(), held);
    assert!(
        !dir.path().join("routing.tmp").exists(),
        "the temporary file is renamed away"
    );
    let mut hints = ws_net::dht::load_routing_hints(&path);
    let mut want = dht.contacts_snapshot();
    hints.sort_by_key(|c| c.id.0);
    want.sort_by_key(|c| c.id.0);
    assert_eq!(hints, want);
    std::fs::write(&path, b"garbage").unwrap();
    assert!(ws_net::dht::load_routing_hints(&path).is_empty());
}
