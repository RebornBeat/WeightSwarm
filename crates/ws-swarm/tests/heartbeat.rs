//! Files that stay where their owner has them: offered while they are there and unchanged, and compared with what others have.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use tempfile::TempDir;
use ws_core::builder::{ImportOptions, NullSink};
use ws_core::format::testing::*;
use ws_core::origin::{Claim, Origin, OriginKind, Signed, Statement};
use ws_core::{Keypair, ObjectId};
use ws_net::{Identity, NodeConfig};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_store::places::Settings;
use ws_swarm::heartbeat::{FileState, load_beats, register};
use ws_swarm::plan::TrustPolicy;
use ws_swarm::{Swarm, SwarmConfig};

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

fn write_model(path: &Path, seed: u64) {
    let t = StTensor {
        name: "w",
        dtype: "U8",
        shape: vec![3 << 20],
        data: random_bytes(3 << 20, seed),
    };
    std::fs::write(path, safetensors(&[t], &[])).unwrap();
}

fn opts(revision: &str) -> ImportOptions {
    ImportOptions {
        name: "org/model".into(),
        revision: revision.into(),
        license: Some("mit".into()),
        source: None,
        created_unix: 1,
        base: None,
    }
}

fn offer(p: &Peer, file: &Path) -> ObjectId {
    let files = vec![("model.safetensors".to_string(), file.to_path_buf())];
    register(&p.swarm.store, files, &opts("1"), &mut NullSink)
        .unwrap()
        .0
}

async fn say(p: &Peer, subject: ObjectId, claims: Vec<Claim>) {
    let signed: Vec<_> = claims
        .into_iter()
        .map(|claim| Signed::new(Statement { subject, claim }, &p.key).unwrap())
        .collect();
    p.swarm.store.add_statements(&subject, signed).unwrap();
    p.swarm.publish_statements(&subject).await.unwrap();
}

async fn can_fetch(p: &Peer, root: &ObjectId) -> bool {
    let Ok(env) = p.swarm.pull_manifest(root, None).await else {
        return false;
    };
    let known = p.swarm.coverage(root, &env.manifest).await;
    let Ok((sources, _)) = p.swarm.sources_for(root, &env.manifest, &known) else {
        return false;
    };
    let Ok(w) = WeightProvider::new(
        env.manifest.clone(),
        sources,
        None,
        ProviderConfig::default(),
    ) else {
        return false;
    };
    let first = *env.manifest.chunk_ids().next().unwrap();
    w.chunk(&first, ws_provider::Lane::Inference).await.is_ok()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn registered_files_are_offered_exactly_while_they_are_there_and_unchanged() {
    let owner = peer(&[]).await;
    let other = peer(&[&owner]).await;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("model.safetensors");
    write_model(&file, 1);
    let root = offer(&owner, &file);
    owner.swarm.service.reload_local().unwrap();
    owner.swarm.announce_model(&root).await.unwrap();
    assert_eq!(
        owner.swarm.store.stats().unwrap().objects,
        0,
        "nothing is copied"
    );

    let b = owner.swarm.heartbeat_once(&owner.key).await.unwrap();
    assert_eq!(b[&root].state, FileState::Here);
    assert!(b[&root].parts_checked > 0);
    assert!(can_fetch(&other, &root).await);

    // the disk is unplugged
    let away = dir.path().join("elsewhere");
    std::fs::rename(&file, &away).unwrap();
    let b = owner.swarm.heartbeat_once(&owner.key).await.unwrap();
    assert!(matches!(b[&root].state, FileState::Away(_)));
    assert!(!can_fetch(&other, &root).await);
    let late = peer(&[&owner]).await;
    assert!(
        late.swarm
            .dht
            .find_providers(&late.swarm.node, &root, &Default::default())
            .await
            .is_empty(),
        "nobody is sent there in vain"
    );

    // it is back, and copied so that its time differs: the content decides
    std::fs::copy(&away, &file).unwrap();
    std::fs::File::open(&file)
        .unwrap()
        .set_modified(std::time::SystemTime::now() + Duration::from_secs(60))
        .unwrap();
    let b = owner.swarm.heartbeat_once(&owner.key).await.unwrap();
    assert_eq!(b[&root].state, FileState::Here);
    assert!(can_fetch(&other, &root).await);

    // it has become something else: another version, which its owner has not agreed to pass on
    write_model(&file, 2);
    std::fs::File::open(&file)
        .unwrap()
        .set_modified(std::time::SystemTime::now() + Duration::from_secs(120))
        .unwrap();
    let b = owner.swarm.heartbeat_once(&owner.key).await.unwrap();
    assert!(!b.contains_key(&root));
    let (new, beat) = b.iter().next().unwrap();
    assert_eq!(
        (beat.name.as_str(), &beat.state),
        ("org/model", &FileState::Here)
    );
    assert_eq!(load_beats(&owner.swarm.store), b, "status can read it");
    assert!(owner.swarm.store.is_private(new));
    assert!(
        owner
            .swarm
            .store
            .load_envelope(new)
            .unwrap()
            .manifest
            .revision
            .starts_with("changed-")
    );
    let said = owner.swarm.store.statements(new);
    assert!(
        said.all()
            .iter()
            .any(|s| matches!(&s.statement.claim, Claim::MadeFrom { base, .. } if *base == root))
    );
    assert!(!can_fetch(&other, new).await && !can_fetch(&other, &root).await);
    assert_eq!(
        owner.swarm.heartbeat_once(&owner.key).await.unwrap().len(),
        1,
        "and it stays so"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn versions_are_labelled_and_a_false_one_is_called_out() {
    let a = peer(&[]).await;
    let b = peer(&[&a]).await;
    let c = peer(&[&a, &b]).await;
    let d = tempfile::tempdir().unwrap();
    let path = |n: &str| d.path().join(n);
    for (n, s) in [("one", 1), ("two", 2), ("three", 3)] {
        write_model(&path(n), s);
    }
    let sha = |s: &str| BTreeMap::from([("model.safetensors".to_string(), s.repeat(64))]);
    let at = |version: &str, sha256| {
        Claim::At(Origin {
            kind: OriginKind::HuggingFace,
            place: "org/model".into(),
            version: version.repeat(40),
            renamed: BTreeMap::new(),
            sha256,
            infohash: None,
        })
    };
    let (ra, rb, rc) = (
        offer(&a, &path("one")),
        offer(&b, &path("two")),
        offer(&c, &path("three")),
    );
    say(&a, ra, vec![at("1", sha("a"))]).await;
    // b has a later version, c has other weights and calls them the first one
    say(&b, rb, vec![at("2", sha("b"))]).await;
    say(&c, rc, vec![at("1", sha("c"))]).await;
    let v = a.swarm.versions(&ra).await.unwrap();
    assert_eq!(v[0].label, "this package");
    let of = |r: &ObjectId| v.iter().find(|x| x.root == *r).unwrap();
    assert_eq!(
        (of(&rb).label.as_str(), of(&rb).conflict),
        ("other weights", false)
    );
    assert!(
        !of(&rc).conflict,
        "one stranger's word is no reason to doubt what is here"
    );
    // unless that one is trusted
    let mut s = Settings::load(&a.swarm.store).unwrap();
    s.trusted.push(c.key.public());
    s.save(&a.swarm.store).unwrap();
    let v = a.swarm.versions(&ra).await.unwrap();
    assert!(v.iter().find(|x| x.root == rc).unwrap().conflict);
}
