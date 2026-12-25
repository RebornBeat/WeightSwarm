//! Models that come from outside the swarm: finding them by place, filling several nodes from one origin, and origins that vanish
//! or are lied about.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use tempfile::TempDir;
use ws_core::builder::{ImportOptions, NullSink, import_path};
use ws_core::format::testing::*;
use ws_core::origin::{Claim, Origin, OriginKind, Signed, Statement, place_id};
use ws_core::{Envelope, Keypair, Manifest, ObjectId};
use ws_net::{Identity, NodeConfig, ProviderKind};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_store::places::Settings;
use ws_swarm::plan::TrustPolicy;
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
        request_timeout: Duration::from_secs(4),
        connect_timeout: Duration::from_secs(2),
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

/// A model of about `size` bytes: its manifest and its file.
fn model(size: usize) -> (Manifest, Vec<u8>) {
    let d = tempfile::tempdir().unwrap();
    let t = StTensor {
        name: "w",
        dtype: "U8",
        shape: vec![size as u64],
        data: random_bytes(size, 5),
    };
    let file = safetensors(&[t], &[]);
    std::fs::write(d.path().join("model.safetensors"), &file).unwrap();
    let opts = ImportOptions {
        name: "org/model".into(),
        revision: "1".into(),
        license: Some("mit".into()),
        source: None,
        created_unix: 0,
        base: None,
    };
    (
        import_path(d.path(), &opts, &mut NullSink)
            .unwrap()
            .manifest,
        file,
    )
}

fn at(subject: ObjectId) -> Statement {
    Statement {
        subject,
        claim: Claim::At(Origin {
            kind: OriginKind::HuggingFace,
            place: "Org/Model".into(),
            version: COMMIT.into(),
            renamed: BTreeMap::new(),
            sha256: BTreeMap::from([("model.safetensors".into(), "a".repeat(64))]),
            infohash: None,
        }),
    }
}

async fn fill(p: &Peer, root: &ObjectId, m: &Manifest) -> ws_provider::VerifyReport {
    let cfg = ProviderConfig {
        read_parallelism: 4,
        ..Default::default()
    };
    let known = p.swarm.coverage(root, m).await;
    let (sources, _) = p.swarm.sources_for(root, m, &known).unwrap();
    let w = WeightProvider::new(m.clone(), sources, Some(p.swarm.store.clone()), cfg).unwrap();
    let others = p.swarm.join_filling(root).await;
    // everybody has said so before the first begins, as when one started a moment after the other
    tokio::time::sleep(Duration::from_millis(300)).await;
    let others = if others.len() < 3 {
        p.swarm.join_filling(root).await
    } else {
        others
    };
    let me = p.swarm.node.id().0;
    let r = w.fill(&me, &others, None, |ids| async move {
        p.swarm.announce(&ids, ProviderKind::Whole).await;
    });
    let t = std::time::Instant::now();
    let r = r.await.unwrap();
    println!("{:.1} s", t.elapsed().as_secs_f64());
    println!("{} others; {:?}", others.len(), w.stats().per_source);
    r
}

#[tokio::test(flavor = "multi_thread")]
async fn several_nodes_fill_from_one_origin_together_and_it_may_then_vanish() {
    let (m, file) = model(std::env::var("MB").map_or(96, |v| v.parse().unwrap()) << 20);
    let size = file.len() as u64;
    let served = HashMap::from([(
        format!("Org/Model/resolve/{COMMIT}/model.safetensors"),
        file,
    )]);
    let origin = ws_store::web::testing::serve(served, None, None);
    // SAFETY: set before any other thread of this process reads it; the other test here does not read from places
    unsafe { std::env::set_var("HF_ENDPOINT", format!("http://{}", origin.addr)) };
    origin.speed.store(20 << 20, SeqCst);
    let first = peer(&[]).await;
    let mut peers = Vec::new();
    for _ in 0..4 {
        peers.push(peer(&[&first]).await);
    }
    let mut root = ObjectId::of(b"");
    for p in &peers {
        root = p
            .swarm
            .store
            .save_envelope(&Envelope::unsigned(m.clone()))
            .unwrap();
        p.swarm.store.pin(&root).unwrap();
        let mut s = Settings::default();
        s.trusted.push(p.key.public());
        s.save(&p.swarm.store).unwrap();
        let said = Signed::new(at(root), &p.key).unwrap();
        p.swarm.store.add_statements(&root, [said]).unwrap();
    }
    let done = futures::future::join_all(peers.iter().map(|p| fill(p, &root, &m))).await;
    for (p, r) in peers.iter().zip(&done) {
        assert!(r.unavailable.is_empty(), "{} missing", r.unavailable.len());
        assert_eq!(ws_store::missing_locally(&p.swarm.store, &root).unwrap(), 0);
    }
    let read = origin.sent.load(SeqCst) as f64 / size as f64;
    println!("the origin sent {read:.2} times the model to 4 nodes");
    assert!(read < 2.0, "{read:.2}: each node fetched for itself");

    // the origin is gone; the model is not
    origin.down.store(true, SeqCst);
    let late = peer(&[&first, &peers[0]]).await;
    let found = late
        .swarm
        .find_statements(&place_id(OriginKind::HuggingFace, "org/model", "*"))
        .await;
    assert!(found.is_empty(), "nobody has published yet");
    for p in &peers {
        assert!(p.swarm.publish_statements(&root).await.unwrap() > 0);
    }
    let found = late
        .swarm
        .find_statements(&place_id(OriginKind::HuggingFace, "org/model", "*"))
        .await;
    let who = found.origins(&Settings::default().confidence());
    assert!(who[0].accepted && who[0].signers.len() == 4, "{who:?}");
    let id = found.all()[0].statement.subject;
    assert_eq!(id, root);
    for p in &peers {
        p.swarm.announce_model(&root).await.unwrap();
    }
    let env = late.swarm.pull_manifest(&id, None).await.unwrap();
    late.swarm.store.pin(&id).unwrap();
    assert!(late.swarm.learn_about(&id).await.unwrap() > 0);
    let r = fill(&late, &id, &env.manifest).await;
    assert!(r.unavailable.is_empty(), "{} missing", r.unavailable.len());
}

#[tokio::test(flavor = "multi_thread")]
async fn liars_are_outvoted_and_cannot_speak_for_others() {
    let first = peer(&[]).await;
    let mut honest = Vec::new();
    for _ in 0..3 {
        honest.push(peer(&[&first]).await);
    }
    let liar = peer(&[&first]).await;
    let (real, fake) = (ObjectId::of(b"real"), ObjectId::of(b"fake"));
    for p in &honest {
        let s = Signed::new(at(real), &p.key).unwrap();
        p.swarm.store.add_statements(&real, [s]).unwrap();
        p.swarm.publish_statements(&real).await.unwrap();
    }
    // one liar says something else is there, and that the place is gone, and puts another's name under it
    let gone = Claim::Gone(OriginKind::HuggingFace, "Org/Model".into(), COMMIT.into());
    let lie = Signed::new(at(fake), &liar.key).unwrap();
    let dead = Signed::new(
        Statement {
            subject: real,
            claim: gone,
        },
        &liar.key,
    )
    .unwrap();
    let mut forged = Signed::new(at(real), &honest[0].key).unwrap();
    forged.statement.subject = fake;
    let s = &liar.swarm;
    assert_eq!(
        s.store.add_statements(&fake, [lie, forged]).unwrap(),
        1,
        "the forged one is not taken"
    );
    s.store.add_statements(&real, [dead]).unwrap();
    s.publish_statements(&fake).await.unwrap();
    s.publish_statements(&real).await.unwrap();

    let reader = peer(&[&first]).await;
    let found = reader
        .swarm
        .find_statements(&place_id(OriginKind::HuggingFace, "Org/Model", COMMIT))
        .await;
    let c = Settings::default().confidence();
    let believed: Vec<ObjectId> = found
        .all()
        .iter()
        .filter(|s| matches!(s.statement.claim, Claim::At(_)) && c.accepts(&s.signers().unwrap()))
        .map(|s| s.statement.subject)
        .collect();
    assert_eq!(believed, [real]);
    let about = reader.swarm.find_statements(&real).await.origins(&c);
    assert!(about[0].accepted && !about[0].gone);
}
