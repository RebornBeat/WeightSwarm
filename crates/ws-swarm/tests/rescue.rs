//! Real nodes keeping a package alive after the place it came from, and then its owner, are gone.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use tempfile::TempDir;
use ws_core::builder::{ImportOptions, import_path};
use ws_core::format::testing::random_bytes;
use ws_core::origin::{Claim, Origin, OriginKind, Signed, Statement};
use ws_core::{Envelope, Keypair, ObjectId};
use ws_net::{Identity, NodeConfig};
use ws_store::StoreSink;
use ws_swarm::plan::TrustPolicy;
use ws_swarm::rescue::{Holds, RescueConfig, State};
use ws_swarm::{Swarm, SwarmConfig};

const COMMIT: &str = "12fd25f77366fa6b3b4b768ec3050bf629380bac";

struct Peer {
    swarm: Arc<Swarm>,
    key: Keypair,
    _home: TempDir,
}

async fn peer(seeds: &[&Peer]) -> Peer {
    let home = tempfile::tempdir().unwrap();
    let mut c = SwarmConfig::new(home.path().to_path_buf(), TrustPolicy::Anyone);
    c.listen = "127.0.0.1:0".parse().unwrap();
    c.node = NodeConfig {
        listen: c.listen,
        request_timeout: Duration::from_secs(3),
        connect_timeout: Duration::from_secs(1),
        ..Default::default()
    };
    let id = Identity::generate().unwrap();
    let key = Keypair::from_secret_hex(&id.secret_hex()).unwrap();
    let swarm = Swarm::start(id, c).await.unwrap();
    let seeds: Vec<_> = seeds.iter().map(|p| p.swarm.contact()).collect();
    swarm.join(&seeds).await;
    Peer {
        swarm,
        key,
        _home: home,
    }
}

/// Stores a package of `mb` MB at `p` and says that it was at Hugging Face and is not any more, with the voices of `all`.
async fn endangered(p: &Peer, all: &[&Peer], mb: usize, license: &str) -> ObjectId {
    let d = tempfile::tempdir().unwrap();
    std::fs::write(
        d.path().join("model.bin"),
        random_bytes(mb << 20, mb as u64),
    )
    .unwrap();
    let opts = ImportOptions {
        name: format!("org/m{mb}"),
        revision: "1".into(),
        license: Some(license.into()),
        source: None,
        created_unix: 0,
        base: None,
    };
    let m = import_path(d.path(), &opts, &mut StoreSink(&p.swarm.store))
        .unwrap()
        .manifest;
    let root = p.swarm.store.save_envelope(&Envelope::unsigned(m)).unwrap();
    let at = Origin {
        kind: OriginKind::HuggingFace,
        place: format!("org/m{mb}"),
        version: COMMIT.into(),
        renamed: BTreeMap::new(),
        sha256: BTreeMap::new(),
        infohash: None,
    };
    let gone = Claim::Gone(at.kind, at.place.clone(), at.version.clone());
    for voice in all {
        for claim in [Claim::At(at.clone()), gone.clone()] {
            let s = Signed::new(
                Statement {
                    subject: root,
                    claim,
                },
                &voice.key,
            )
            .unwrap();
            p.swarm.store.add_statements(&root, [s]).unwrap();
        }
    }
    p.swarm.announce_model(&root).await.unwrap();
    p.swarm.publish_statements(&root).await.unwrap();
    root
}

fn cfg(budget: u64) -> RescueConfig {
    RescueConfig {
        budget,
        keep_free: 0,
        copies: 3,
        look_at: 50,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_outlives_its_origin_and_its_owner() {
    let owner = peer(&[]).await;
    let mut helpers = Vec::new();
    for _ in 0..4 {
        helpers.push(peer(&[&owner]).await);
    }
    let all: Vec<&Peer> = helpers.iter().collect();
    let root = endangered(&owner, &all, 6, "apache-2.0").await;
    let closed = endangered(&owner, &all, 1, "cc-by-nc-4.0").await;
    // seen by a node that has nothing: one copy, and nowhere else to get it from
    let s = helpers[0].swarm.standing(&root, 3).await.unwrap();
    assert_eq!(
        (s.copies, s.places, s.places_gone, s.state),
        (1, 0, 1, State::AtRisk),
        "{s:?}"
    );

    let c = cfg(100 << 20);
    for h in &helpers {
        let r = h.swarm.rescue_once(&c).await.unwrap();
        assert!(r.failed.is_empty(), "{r:?}");
    }
    let holding = helpers
        .iter()
        .filter(|h| ws_store::missing_locally(&h.swarm.store, &root).is_ok_and(|n| n == 0));
    assert_eq!(
        holding.count(),
        2,
        "three copies with the owner's, and not one more"
    );
    assert!(
        helpers
            .iter()
            .all(|h| h.swarm.store.load_envelope(&closed).is_err()),
        "its licence does not allow it"
    );

    // the owner leaves; the others notice in their next round
    owner.swarm.shutdown().await;
    for h in &helpers {
        h.swarm.rescue_once(&c).await.unwrap();
    }
    let s = helpers[0].swarm.standing(&root, 3).await.unwrap();
    assert_eq!((s.copies, s.state), (3, State::Rescued), "{s:?}");
    // and it can still be had
    let late = peer(&[&helpers[0], &helpers[3]]).await;
    late.swarm.pull_manifest(&root, None).await.unwrap();
    late.swarm.store.pin(&root).unwrap();
    assert!(
        late.swarm
            .fill(&root, None)
            .await
            .unwrap()
            .report
            .unavailable
            .is_empty()
    );

    // with a fourth and a fifth copy about, a node whose budget was cut gives its own up
    let last = peer(&[&helpers[0]]).await;
    last.swarm.pull_manifest(&root, None).await.unwrap();
    last.swarm.store.pin(&root).unwrap();
    last.swarm.fill(&root, None).await.unwrap();
    let one = helpers
        .iter()
        .find(|h| !Holds::load(&h.swarm.store).unwrap().0.is_empty())
        .unwrap();
    let r = one.swarm.rescue_once(&cfg(0)).await.unwrap();
    assert_eq!(r.released, ["org/m6"]);
    assert_eq!(
        one.swarm.store.stats().unwrap().bytes,
        0,
        "its disk is free again"
    );
    assert!(one.swarm.store.tombstones().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_too_large_for_anybody_is_held_in_shares() {
    let owner = peer(&[]).await;
    let mut helpers = Vec::new();
    for _ in 0..3 {
        helpers.push(peer(&[&owner]).await);
    }
    let all: Vec<&Peer> = helpers.iter().collect();
    let root = endangered(&owner, &all, 160, "mit").await;
    // each has room for half; one after the other they take what fewest have
    for h in &helpers {
        let r = h.swarm.rescue_once(&cfg(80 << 20)).await.unwrap();
        assert_eq!(r.fetched.len(), 1, "{r:?}");
        assert!(r.held_bytes <= 80 << 20 && r.held_bytes > 70 << 20, "{r:?}");
        assert!(!Holds::load(&h.swarm.store).unwrap().0[&root].whole);
    }
    let m = owner.swarm.store.load_envelope(&root).unwrap().manifest;
    let held: BTreeSet<ObjectId> = m
        .unique_chunk_ids()
        .into_iter()
        .filter(|id| helpers.iter().any(|h| h.swarm.store.contains(id)))
        .collect();
    assert_eq!(
        held.len(),
        m.unique_chunk_ids().len(),
        "together they have all of it"
    );
    owner.swarm.shutdown().await;
    let late = peer(&[&helpers[0], &helpers[1], &helpers[2]]).await;
    late.swarm.pull_manifest(&root, None).await.unwrap();
    late.swarm.store.pin(&root).unwrap();
    let r = late.swarm.fill(&root, None).await.unwrap().report;
    assert!(r.unavailable.is_empty(), "{} missing", r.unavailable.len());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_repairs_itself_from_the_network_and_the_origin_gives_only_what_nobody_has() {
    use std::sync::atomic::Ordering::SeqCst;
    let owner = peer(&[]).await;
    let other = peer(&[&owner]).await;
    let root = endangered(&owner, &[], 8, "mit").await;
    let m = owner.swarm.store.load_envelope(&root).unwrap().manifest;
    // the place it comes from, with all of it
    let data = random_bytes(8 << 20, 8);
    let served =
        std::collections::HashMap::from([(format!("org/m8/resolve/{COMMIT}/model.bin"), data)]);
    let origin = ws_store::web::testing::serve(served, None, None);
    // SAFETY: nothing else in this file reads from a place
    unsafe { std::env::set_var("HF_ENDPOINT", format!("http://{}", origin.addr)) };
    let at = Origin {
        kind: OriginKind::HuggingFace,
        place: "org/m8".into(),
        version: COMMIT.into(),
        renamed: BTreeMap::new(),
        sha256: BTreeMap::new(),
        infohash: None,
    };
    for p in [&owner, &other] {
        let s = Signed::new(
            Statement {
                subject: root,
                claim: Claim::At(at.clone()),
            },
            &p.key,
        )
        .unwrap();
        p.swarm.store.add_statements(&root, [s]).unwrap();
        let mut trust = ws_store::places::Settings::default();
        trust.trusted.push(p.key.public());
        trust.save(&p.swarm.store).unwrap();
    }
    owner.swarm.store.pin(&root).unwrap();
    other.swarm.pull_manifest(&root, None).await.unwrap();
    other.swarm.store.pin(&root).unwrap();
    let f = other.swarm.fill(&root, None).await.unwrap();
    assert!(f.report.unavailable.is_empty());
    assert_eq!(
        (f.from_reserve, origin.sent.load(SeqCst)),
        (0, 0),
        "the network had it all"
    );

    // one chunk is damaged here, another is lost here, and a third is lost everywhere
    let ids: Vec<ObjectId> = m.unique_chunk_ids().into_iter().collect();
    let store = &other.swarm.store;
    std::fs::write(store.object_path(&ids[0]), b"rot").unwrap();
    store.remove(&ids[1]).unwrap();
    store.remove(&ids[2]).unwrap();
    owner.swarm.store.remove(&ids[2]).unwrap();
    let known = other.swarm.coverage(&root, &m).await;
    assert!(known.every_chunk && known.elsewhere.len() == ids.len());
    assert_eq!(known.nowhere().collect::<Vec<_>>(), [&ids[2]]);
    let r = other.swarm.sync_once(usize::MAX, &mut 0).await.unwrap();
    assert_eq!((r.packages, r.damaged, r.missing), (1, 1, 0), "{r:?}");
    let lost = std::fs::metadata(store.object_path(&ids[2])).unwrap().len();
    assert_eq!(
        (r.from_reserve, origin.sent.load(SeqCst)),
        (lost, lost),
        "only what nobody had"
    );
    assert_eq!(ws_store::missing_locally(store, &root).unwrap(), 0);
    // the owner gets it back from this node, not from the origin
    let r = owner.swarm.sync_once(0, &mut 0).await.unwrap();
    assert_eq!(
        (r.restored, r.from_reserve, r.missing),
        (lost, 0, 0),
        "{r:?}"
    );
}
