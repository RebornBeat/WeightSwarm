use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tempfile::TempDir;
use ws_core::builder::{ImportOptions, import_path};
use ws_core::format::testing::*;
use ws_core::{Envelope, Manifest, ObjectId};
use ws_erasure::Params;
use ws_net::dht::Dht;
use ws_net::{Contact, Handler, Identity, Node, NodeConfig, Peer, ProviderKind, Request, Response};
use ws_provider::{ProviderConfig, ReadOptions, WeightProvider};
use ws_store::StoreSink;
use ws_swarm::lan::LanConfig;
use ws_swarm::ledger::LedgerConfig;
use ws_swarm::plan::TrustPolicy;
use ws_swarm::{Swarm, SwarmConfig};

fn node_cfg() -> NodeConfig {
    NodeConfig {
        listen: "127.0.0.1:0".parse().unwrap(),
        request_timeout: Duration::from_secs(4),
        connect_timeout: Duration::from_secs(2),
        ..Default::default()
    }
}

fn cfg(home: &TempDir) -> SwarmConfig {
    let mut c = SwarmConfig::new(home.path().to_path_buf(), TrustPolicy::Anyone);
    c.listen = "127.0.0.1:0".parse().unwrap();
    c.node = node_cfg();
    c
}

async fn spawn(cfg: SwarmConfig) -> Arc<Swarm> {
    Swarm::start(Identity::generate().unwrap(), cfg)
        .await
        .unwrap()
}

struct Model {
    manifest: Manifest,
    root: ObjectId,
    tensors: Vec<(String, Vec<u8>)>,
}

/// Imports a two-tensor model into `swarm`'s own store (copy mode).
fn install(swarm: &Swarm, seed: u64, size: usize) -> Model {
    let src = tempfile::tempdir().unwrap();
    let a = random_bytes(size, seed);
    let b = random_bytes(size / 2, seed + 1);
    let file = safetensors(
        &[
            StTensor {
                name: "a",
                dtype: "U8",
                shape: vec![a.len() as u64],
                data: a.clone(),
            },
            StTensor {
                name: "b",
                dtype: "U8",
                shape: vec![b.len() as u64],
                data: b.clone(),
            },
        ],
        &[],
    );
    std::fs::write(src.path().join("m.safetensors"), file).unwrap();
    let opts = ImportOptions {
        name: format!("m{seed}"),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: seed,
        base: None,
    };
    let manifest = import_path(src.path(), &opts, &mut StoreSink(&swarm.store))
        .unwrap()
        .manifest;
    let root = swarm
        .store
        .save_envelope(&Envelope::unsigned(manifest.clone()))
        .unwrap();
    Model {
        manifest,
        root,
        tensors: vec![("a".into(), a), ("b".into(), b)],
    }
}

fn provider_for(swarm: &Swarm, m: &Manifest) -> WeightProvider {
    WeightProvider::new(
        m.clone(),
        swarm.all_sources().unwrap(),
        Some(swarm.store.clone()),
        ProviderConfig::default(),
    )
    .unwrap()
}

async fn read_all(p: &WeightProvider, m: &Model) {
    for (name, data) in &m.tensors {
        let v = p
            .read_tensor(name, ReadOptions::default())
            .await
            .unwrap_or_else(|e| panic!("reading {name}: {e}"));
        assert_eq!(&v.data.to_bytes()[..], &data[..], "tensor {name}");
    }
}

#[tokio::test]
async fn leecher_streams_a_model_from_a_seeder_and_becomes_a_seeder() {
    let (hs, hl, hm) = (
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
    );
    let seeder = spawn(cfg(&hs)).await;
    let model = install(&seeder, 1, 1_800_000);
    seeder.announce_model(&model.root).await.unwrap();

    let leecher = spawn(cfg(&hl)).await;
    leecher.join(&[seeder.contact()]).await;
    let env = leecher.pull_manifest(&model.root, None).await.unwrap();
    assert_eq!(env.manifest, model.manifest);

    let p = provider_for(&leecher, &env.manifest);
    read_all(&p, &model).await;
    let stats = p.stats();
    assert!(
        stats.per_source.contains_key("swarm"),
        "{:?}",
        stats.per_source
    );
    assert!(
        seeder
            .ledger
            .standing(&leecher.node.id(), ws_net::dht::now_unix())
            .served_to_peer
            > 0
    );
    {
        use std::sync::atomic::Ordering::Relaxed;
        let f = &leecher.fetch_stats;
        assert!(
            f.lookups.load(Relaxed) >= 1 && f.lookup_time.count() == f.lookups.load(Relaxed),
            "every provider lookup is timed"
        );
        assert!(f.providers_found.load(Relaxed) >= 1, "the seeder was found");
        assert!(f.fetches.load(Relaxed) >= 1 && f.fetch_time.count() == f.fetches.load(Relaxed));
        assert!(
            f.bytes_received.load(Relaxed) >= 1_800_000,
            "the whole model crossed the network: {}",
            f.bytes_received.load(Relaxed)
        );
        assert_eq!(
            f.integrity_failures.load(Relaxed),
            0,
            "an honest seeder never fails verification"
        );
        assert_eq!(f.reconstruct_time.count(), 0, "no fragments were decoded");
        let text = leecher.metrics_text();
        assert!(
            text.contains("# TYPE weightswarm_fetch_seconds histogram")
                && text.contains("weightswarm_fetch_integrity_failures_total 0\n"),
            "{text}"
        );
    }

    // write-through gave the leecher a local copy, so it can serve in turn
    tokio::time::sleep(Duration::from_millis(300)).await;
    leecher.announce_model(&model.root).await.unwrap();
    seeder.shutdown().await;
    let third = spawn(cfg(&hm)).await;
    third.join(&[leecher.contact()]).await;
    let env = third.pull_manifest(&model.root, None).await.unwrap();
    read_all(&provider_for(&third, &env.manifest), &model).await;
}

/// Answers DHT requests honestly but serves garbage for chunks.
struct Malicious {
    dht: Arc<Dht>,
}

#[async_trait]
impl Handler for Malicious {
    async fn handle(&self, peer: Peer, req: Request) -> Response {
        if let Some(r) = self.dht.handle(peer, &req) {
            return r;
        }
        match req {
            Request::GetChunk { .. } => Response::Chunk(vec![0x42; 100_000]),
            Request::Ping { nonce } => Response::Pong { nonce },
            _ => Response::NotFound,
        }
    }
}

#[tokio::test]
async fn corrupt_peers_are_skipped_and_penalised() {
    let (hs, hl) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let seeder = spawn(cfg(&hs)).await;
    let model = install(&seeder, 2, 600_000);
    seeder.announce_model(&model.root).await.unwrap();

    let identity = Identity::generate().unwrap();
    let dht = Arc::new(Dht::new(Contact {
        id: identity.id,
        addr: "127.0.0.1:0".parse().unwrap(),
    }));
    let evil = Node::start(
        identity,
        node_cfg(),
        Arc::new(Malicious { dht: dht.clone() }),
    )
    .await
    .unwrap();
    dht.bootstrap(&evil, &[seeder.contact()]).await;
    // the attacker advertises every chunk as available from it
    let keys: Vec<ObjectId> = model.manifest.unique_chunk_ids().into_iter().collect();
    for k in &keys {
        dht.announce(&evil, k, ProviderKind::Whole, 600).await;
    }

    let leecher = spawn(cfg(&hl)).await;
    leecher.join(&[seeder.contact()]).await;
    let env = leecher.pull_manifest(&model.root, None).await.unwrap();
    let p = provider_for(&leecher, &env.manifest);
    read_all(&p, &model).await;
    let stats = leecher.node.peers().get(&evil.id());
    assert!(
        stats.is_some_and(|s| s.failures > 0 || s.successes > 0),
        "attacker was never even tried"
    );
}

#[tokio::test]
async fn a_lone_corrupt_provider_is_counted_as_an_integrity_failure_and_a_failed_fetch() {
    let hl = tempfile::tempdir().unwrap();
    let leecher = spawn(cfg(&hl)).await;
    let identity = Identity::generate().unwrap();
    let dht = Arc::new(Dht::new(Contact {
        id: identity.id,
        addr: "127.0.0.1:0".parse().unwrap(),
    }));
    let evil = Node::start(
        identity,
        node_cfg(),
        Arc::new(Malicious { dht: dht.clone() }),
    )
    .await
    .unwrap();
    dht.bootstrap(&evil, &[leecher.contact()]).await;
    let chunk = ObjectId::of(b"a chunk only the attacker claims to have");
    dht.announce(&evil, &chunk, ProviderKind::Whole, 600).await;

    // the attacker is the only provider, and what it serves does not hash to the id
    assert!(
        leecher.fetch_chunk_bytes(&chunk).await.unwrap().is_none(),
        "garbage must never be returned as the chunk"
    );
    use std::sync::atomic::Ordering::Relaxed;
    let f = &leecher.fetch_stats;
    assert!(
        f.lookups.load(Relaxed) >= 1 && f.providers_found.load(Relaxed) >= 1,
        "the attacker was found as a provider"
    );
    assert!(
        f.integrity_failures.load(Relaxed) >= 1,
        "the garbage was counted"
    );
    assert!(
        f.fetch_failures.load(Relaxed) >= 1
            && f.fetches.load(Relaxed) == 0
            && f.bytes_received.load(Relaxed) == 0,
        "nothing unverified is counted as received"
    );
    assert!(
        leecher
            .metrics_text()
            .contains("weightswarm_fetch_failures_total 1\n"),
        "{}",
        leecher.metrics_text()
    );
}

#[tokio::test]
async fn hedging_avoids_a_slow_peer() {
    let (hslow, hfast, hl) = (
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
    );
    let mut slow_cfg = cfg(&hslow);
    slow_cfg.upload_bps = 150_000; // 150 kB/s
    let slow = spawn(slow_cfg).await;
    let fast = spawn(cfg(&hfast)).await;
    fast.join(&[slow.contact()]).await;
    let model = install(&slow, 3, 1_500_000);
    // identical content on both: same source files
    let src = tempfile::tempdir().unwrap();
    let m2 = {
        let slow_env = slow.store.load_envelope(&model.root).unwrap();
        for c in slow_env.manifest.unique_chunk_ids() {
            let b = slow.store.get(&c).unwrap().unwrap();
            fast.store.put(&c, &b).unwrap();
        }
        fast.store.save_envelope(&slow_env).unwrap();
        slow_env
    };
    let _ = src;
    slow.announce_model(&model.root).await.unwrap();
    fast.announce_model(&model.root).await.unwrap();

    let leecher = spawn(cfg(&hl)).await;
    leecher.join(&[slow.contact(), fast.contact()]).await;
    let env = leecher.pull_manifest(&model.root, None).await.unwrap();
    assert_eq!(env.manifest, m2.manifest);
    let p = provider_for(&leecher, &env.manifest);
    let t = Instant::now();
    read_all(&p, &model).await;
    let took = t.elapsed();
    // 2.25 MB through the slow peer alone would take ~15 s
    assert!(
        took < Duration::from_secs(8),
        "took {took:?}; hedging did not route around the slow peer"
    );
}

#[tokio::test]
async fn share_ratio_gate_denies_freeloaders_until_they_give_back() {
    let (hs, hl) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut sc = cfg(&hs);
    sc.ledger = LedgerConfig {
        grace_bytes: 300_000,
        deny_multiple: 1.0,
        credential_bonus: 0,
        priority_min_served: 1_000_000,
        ..Default::default()
    };
    let seeder = spawn(sc).await;
    let model_a = install(&seeder, 4, 1_600_000);
    seeder.announce_model(&model_a.root).await.unwrap();

    let leecher = spawn(cfg(&hl)).await;
    leecher.join(&[seeder.contact()]).await;
    let env = leecher.pull_manifest(&model_a.root, None).await.unwrap();
    // an isolated provider so L3 write-through cannot satisfy later reads
    let p = provider_for(&leecher, &env.manifest);
    let first = p.read_tensor("a", ReadOptions::default()).await;
    assert!(
        first.is_err(),
        "freeloader should be cut off once past its allowance"
    );
    let served = seeder
        .ledger
        .standing(&leecher.node.id(), ws_net::dht::now_unix())
        .served_to_peer;
    assert!(
        served <= 300_000 + 1_048_576,
        "seeder gave {served} bytes to a peer with a 300 kB allowance"
    );
    assert!(
        p.read_tensor("a", ReadOptions::default()).await.is_err(),
        "a second try must still be refused"
    );

    // the leecher contributes: it holds model B, and the seeder fetches it
    let model_b = install(&leecher, 5, 3_200_000); // gives back more than it took
    leecher.announce_model(&model_b.root).await.unwrap();
    let env_b = seeder.pull_manifest(&model_b.root, None).await.unwrap();
    read_all(&provider_for(&seeder, &env_b.manifest), &model_b).await;
    assert_ne!(
        seeder
            .ledger
            .class_of(&leecher.node.id(), ws_net::dht::now_unix()),
        ws_swarm::ledger::Class::Denied
    );
    // and can now finish downloading model A
    let p2 = provider_for(&leecher, &env.manifest);
    read_all(&p2, &model_a).await;
}

async fn cluster_with_diffused_model(
    n: usize,
    params: Params,
    size: usize,
) -> (
    Vec<Arc<Swarm>>,
    Vec<TempDir>,
    Model,
    ws_swarm::plan::SignedPlan,
) {
    let mut homes = Vec::new();
    let mut nodes: Vec<Arc<Swarm>> = Vec::new();
    for i in 0..n {
        let h = tempfile::tempdir().unwrap();
        let s = spawn(cfg(&h)).await;
        if i > 0 {
            s.join(&[nodes[0].contact()]).await;
        }
        homes.push(h);
        nodes.push(s);
    }
    for s in &nodes {
        s.join(&[nodes[0].contact()]).await;
    }
    let model = install(&nodes[0], 7, size);
    let signed = nodes[0]
        .diffuse(&model.manifest, params, 1, None)
        .await
        .unwrap();
    // holders announce their fragments asynchronously: wait until every
    // fragment of every chunk is discoverable instead of guessing a delay
    let deadline = Instant::now() + Duration::from_secs(20);
    'wait: loop {
        for c in model.manifest.unique_chunk_ids() {
            let h = nodes[0].audit_chunk(&c).await.unwrap();
            if h.live.len() < params.n as usize {
                assert!(
                    Instant::now() < deadline,
                    "fragments never became discoverable: {h:?}"
                );
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue 'wait;
            }
        }
        break;
    }
    (nodes, homes, model, signed)
}

#[tokio::test]
async fn model_is_served_purely_from_erasure_fragments() {
    let params = Params::new(4, 8).unwrap();
    let (nodes, _homes, model, signed) = cluster_with_diffused_model(8, params, 900_000).await;
    // no whole-chunk provider exists; only the manifest is announced
    let owner = &nodes[0];
    let hf = tempfile::tempdir().unwrap();
    let fresh = spawn(cfg(&hf)).await;
    fresh.join(&[nodes[1].contact()]).await;
    let env = fresh.pull_manifest(&model.root, None).await.unwrap();
    assert_eq!(
        fresh.pull_plan(&model.root).await.unwrap(),
        signed.plan.entries.len()
    );

    owner.shutdown().await; // the only complete copy goes away
    let p = provider_for(&fresh, &env.manifest);
    read_all(&p, &model).await;
    {
        let f = &fresh.fetch_stats;
        let chunks = model.manifest.unique_chunk_ids().len() as u64;
        let fetched = f.fetches.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            fetched >= 1 && fetched <= chunks,
            "swarm fetches {fetched} of {chunks} chunks (the rest were already local)"
        );
        assert_eq!(
            f.reconstruct_time.count(),
            fetched,
            "with no whole-chunk provider every swarm fetch is one erasure decode"
        );
        assert!(
            f.wasted_requests.load(std::sync::atomic::Ordering::Relaxed) > 0
                || f.hedged_requests.load(std::sync::atomic::Ordering::Relaxed) == 0
        );
        assert!(
            f.reconstruct_time
                .mean()
                .is_some_and(|d| d > std::time::Duration::ZERO)
        );
        assert!(
            f.bytes_received.load(std::sync::atomic::Ordering::Relaxed) >= 900_000,
            "at least k fragments per chunk were received"
        );
    }
    // the nodes actually holding fragments collectively hold < k per chunk each
    let chunk = *model.manifest.unique_chunk_ids().iter().next().unwrap();
    let per_node: Vec<usize> = nodes
        .iter()
        .map(|n| n.frags.indexes(&chunk).unwrap().len())
        .collect();
    assert!(
        per_node.iter().all(|c| *c < 4),
        "a single node holds enough fragments to rebuild: {per_node:?}"
    );
    assert_eq!(per_node.iter().sum::<usize>(), 8);

    // Lose two more holders, chosen so every chunk keeps >= k fragments:
    // erasure coding tolerates exactly n-k losses, no more.
    let chunks: Vec<ObjectId> = model.manifest.unique_chunk_ids().into_iter().collect();
    let held = |node: usize, c: &ObjectId| nodes[node].frags.indexes(c).unwrap().len();
    let lost_ok = |a: usize, b: usize| {
        chunks
            .iter()
            .all(|c| held(0, c) + held(a, c) + held(b, c) <= (params.n - params.k) as usize)
    };
    let (va, vb) = (1..nodes.len())
        .flat_map(|a| (a + 1..nodes.len()).map(move |b| (a, b)))
        .find(|(a, b)| lost_ok(*a, *b))
        .expect("some pair of holders is expendable");
    nodes[va].shutdown().await;
    nodes[vb].shutdown().await;
    let survivor = (1..nodes.len()).find(|i| *i != va && *i != vb).unwrap();
    let hf2 = tempfile::tempdir().unwrap();
    let fresh2 = spawn(cfg(&hf2)).await;
    fresh2.join(&[nodes[survivor].contact()]).await;
    // the owner is gone: the manifest comes from elsewhere (e.g. the
    // publisher's channel), while the plan is served by the fragment holders
    fresh2.store.save_envelope(&env).unwrap();
    fresh2.pull_plan(&model.root).await.unwrap();
    read_all(&provider_for(&fresh2, &env.manifest), &model).await;
}

#[tokio::test]
async fn storage_challenges_catch_missing_and_tampered_fragments() {
    let params = Params::new(3, 6).unwrap();
    let (nodes, _homes, model, _) = cluster_with_diffused_model(6, params, 500_000).await;
    let chunk = *model.manifest.unique_chunk_ids().iter().next().unwrap();
    let commitment = nodes[0].commitments.get(&chunk).unwrap();
    let (holder_idx, index) = nodes
        .iter()
        .enumerate()
        .find_map(|(i, n)| n.frags.indexes(&chunk).unwrap().first().map(|x| (i, *x)))
        .unwrap();
    let holder = &nodes[holder_idx];
    let challenger = &nodes[(holder_idx + 1) % nodes.len()];
    let contact = holder.contact();

    assert!(
        challenger.challenge(&contact, &commitment, index).await,
        "honest holder must pass"
    );

    // tamper with the stored bytes
    let mut f = holder.frags.get(&chunk, index).unwrap().unwrap();
    f.data[0] ^= 0xFF;
    holder.frags.remove(&chunk, index).unwrap();
    holder.frags.put(&f, None).unwrap();
    assert!(
        !challenger.challenge(&contact, &commitment, index).await,
        "tampered fragment must fail"
    );

    // delete it outright
    holder.frags.remove(&chunk, index).unwrap();
    assert!(
        !challenger.challenge(&contact, &commitment, index).await,
        "missing fragment must fail"
    );
    // the outcomes are remembered against the holder: 1 pass, 2 failures
    let st = challenger
        .ledger
        .standing(&holder.node.id(), ws_net::dht::now_unix());
    assert_eq!(
        st.class,
        ws_swarm::ledger::Class::Standard,
        "two failures alone do not yet deny service"
    );
}

#[tokio::test]
async fn repair_restores_redundancy_after_node_loss() {
    let params = Params::new(3, 9).unwrap();
    let (nodes, _homes, model, _) = cluster_with_diffused_model(7, params, 400_000).await;
    let owner = &nodes[0];
    let chunks: Vec<ObjectId> = model.manifest.unique_chunk_ids().into_iter().collect();
    let before = owner.audit_chunk(&chunks[0]).await.unwrap();
    assert_eq!(before.live.len(), 9);

    // two holders vanish: no node holds more than three of the nine, so three always remain
    let mut holders: Vec<_> = nodes[1..].iter().collect();
    holders.sort_by_key(|n| std::cmp::Reverse(n.frags.indexes(&chunks[0]).unwrap().len()));
    for n in &holders[..2] {
        n.shutdown().await;
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    let degraded = owner.audit_chunk(&chunks[0]).await.unwrap();
    assert!(
        degraded.live.len() < 9,
        "audit must not count dead nodes' fragments"
    );

    // which holders died is random, so some chunks may have lost little; repair is only
    // obliged to act on chunks that fell below the target of 8 live fragments
    let mut needed = 0;
    let mut worst_before = 9;
    for c in &chunks {
        let live = owner.audit_chunk(c).await.unwrap().live.len();
        worst_before = worst_before.min(live);
        needed += (live < 8) as usize;
    }
    let report = owner.repair(&chunks, 5).await; // target margin 5 → 8 live of 9
    assert!(report.unrecoverable.is_empty(), "{report:?}");
    if needed > 0 {
        assert!(
            report.repaired_chunks > 0 && report.fragments_placed > 0,
            "{needed} chunks needed repair: {report:?}"
        );
    }
    tokio::time::sleep(Duration::from_millis(800)).await;
    for c in &chunks {
        let after = owner.audit_chunk(c).await.unwrap();
        assert!(
            after.live.len() >= worst_before.min(8) && after.margin() >= 3,
            "chunk {c} after repair: {after:?} (worst before {worst_before})"
        );
    }
}

#[tokio::test]
async fn nodes_repair_lost_fragments_by_themselves() {
    use ws_swarm::swarm::Upkeep;
    let params = Params::new(3, 9).unwrap();
    let (nodes, _homes, model, _) = cluster_with_diffused_model(7, params, 200_000).await;
    let chunks: Vec<ObjectId> = model.manifest.unique_chunk_ids().into_iter().collect();
    // see above for why not three
    for n in &nodes[5..7] {
        n.shutdown().await;
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    let u = Upkeep {
        // five beyond the three needed
        margin_percent: 170,
        audit: 2,
        challenges: 1,
        ..Default::default()
    };
    // a node that is not the publisher does the work, two objects at a time
    let worker = &nodes[1];
    assert_eq!(worker.commitments.chunks().len(), chunks.len());
    let mut lost = false;
    for c in &chunks {
        lost |= worker.audit_chunk(c).await.unwrap().live.len() < 8;
    }
    let mut cursor = 0;
    let deadline = Instant::now() + Duration::from_secs(40);
    let (mut rounds, mut placed) = (0, 0);
    loop {
        let r = worker.upkeep_once(&u, &mut cursor).await;
        assert!(
            r.audited > 0 && r.audited <= 2 && r.challenged <= 1,
            "{r:?}"
        );
        rounds += 1;
        placed += r.fragments_placed;
        // a fetch that ran into a dead holder is taken up again in a later round
        if rounds * 2 >= chunks.len() {
            let mut ok = true;
            for c in &chunks {
                ok &= worker.audit_chunk(c).await.unwrap().margin() >= 3;
            }
            if ok {
                break;
            }
        }
        if Instant::now() >= deadline {
            let mut state = Vec::new();
            for c in &chunks {
                let a = worker.audit_chunk(c).await.unwrap();
                state.push(format!("{} {:?} of k {}", c, a.live, a.margin()));
            }
            panic!("not repaired after {rounds} rounds, {placed} placed, last {r:?}: {state:#?}");
        }
    }
    if lost {
        assert!(placed > 0, "something was lost, so something was placed");
    }
}

#[tokio::test]
async fn lan_peers_serve_each_other_without_the_dht() {
    let (hs, hl) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let probe_a = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let probe_b = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let (pa, pb) = (probe_a.local_addr().unwrap(), probe_b.local_addr().unwrap());
    drop((probe_a, probe_b));
    let lan = |bind, target| LanConfig {
        bind,
        targets: vec![target],
        interval: Duration::from_millis(60),
        expiry: Duration::from_secs(10),
    };
    let mut sc = cfg(&hs);
    sc.lan = Some(lan(pa, pb));
    let mut lc = cfg(&hl);
    lc.lan = Some(lan(pb, pa));
    let seeder = spawn(sc).await;
    let leecher = spawn(lc).await;
    let model = install(&seeder, 11, 700_000);
    for _ in 0..60 {
        if !leecher.lan.as_ref().unwrap().contacts().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // no join(), no announce(): purely LAN
    let sources: Vec<_> = leecher
        .sources()
        .into_iter()
        .filter(|s| s.name() == "lan")
        .collect();
    assert_eq!(sources.len(), 1);
    let p = WeightProvider::new(
        model.manifest.clone(),
        sources,
        None,
        ProviderConfig::default(),
    )
    .unwrap();
    read_all(&p, &model).await;
    assert!(p.stats().per_source.contains_key("lan"));
}

#[tokio::test]
async fn hole_punch_coordination_through_a_relay() {
    let (hr, ht) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let relay = spawn(cfg(&hr)).await;
    // The target is behind a NAT: it only ever dials out, to the relay.
    let target = spawn(cfg(&ht)).await;
    target.join(&[relay.contact()]).await;
    // The requester is a bare node: it never learns of the target via the DHT.
    let requester = Node::start(
        Identity::generate().unwrap(),
        node_cfg(),
        Arc::new(ws_net::node::BasicHandler),
    )
    .await
    .unwrap();
    assert!(requester.peers().get(&target.node.id()).is_none());

    let r = requester
        .request(
            &relay.contact(),
            &Request::Punch {
                target: target.node.id(),
                requester: requester.contact(),
            },
        )
        .await
        .unwrap();
    assert!(matches!(r, Response::Ok), "{r:?}");
    // the target dials the requester, opening the pinhole from its side
    for _ in 0..40 {
        if requester.peers().get(&target.node.id()).is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        requester.peers().get(&target.node.id()).is_some(),
        "target never dialled the requester"
    );

    // an unknown target is reported, not silently dropped
    let ghost = Identity::generate().unwrap().id;
    let r = requester
        .request(
            &relay.contact(),
            &Request::Punch {
                target: ghost,
                requester: requester.contact(),
            },
        )
        .await
        .unwrap();
    assert!(matches!(r, Response::NotFound));
}

#[tokio::test]
async fn fragments_are_rejected_without_a_trusted_plan() {
    let (h1, h2) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let key = ws_core::Keypair::generate();
    let mut strict = cfg(&h1);
    strict.trust = TrustPolicy::single(key.public());
    let holder = spawn(strict).await;
    let sender = spawn(cfg(&h2)).await;
    let data = random_bytes(10_000, 1);
    let id = ObjectId::of(&data);
    let (frags, _) = ws_erasure::encode(&id, &data, Params::new(2, 4).unwrap()).unwrap();
    let r = sender
        .node
        .request(
            &holder.contact(),
            &Request::PutFragment {
                fragment: Box::new(frags[0].clone()),
            },
        )
        .await
        .unwrap();
    assert!(matches!(r, Response::Denied(_)), "{r:?}");
    assert!(holder.frags.indexes(&id).unwrap().is_empty());
}

#[tokio::test]
async fn popular_chunks_gain_providers_as_demand_grows() {
    let homes: Vec<_> = (0..7).map(|_| tempfile::tempdir().unwrap()).collect();
    let seeder = spawn(cfg(&homes[0])).await;
    let model = install(&seeder, 21, 700_000);
    seeder.announce_model(&model.root).await.unwrap();
    let mut others = Vec::new();
    for h in &homes[1..] {
        let s = spawn(cfg(h)).await;
        s.join(&[seeder.contact()]).await;
        others.push(s);
    }
    // Several consumers request a chunk straight from the seeder (asking directly keeps
    // demand deterministic: through the provider, LAN peers could serve each other).
    // They do not re-announce, so the seeder stays the only provider.
    let chunk = *model.manifest.unique_chunk_ids().iter().next().unwrap();
    for l in &others[..3] {
        let r = l
            .node
            .request(&seeder.contact(), &Request::GetChunk { id: chunk })
            .await
            .unwrap();
        assert!(matches!(r, Response::Chunk(_)), "{r:?}");
    }
    let providers_before = others[5]
        .dht
        .find_providers(
            &others[5].node,
            &chunk,
            &ws_net::dht::LookupOptions::default(),
        )
        .await
        .into_iter()
        .filter(|r| r.kind == ProviderKind::Whole)
        .count();
    assert_eq!(providers_before, 1);
    assert!(
        seeder
            .service
            .demand
            .hottest(100, 3)
            .iter()
            .any(|(c, n)| *c == chunk && *n >= 3)
    );

    let placed = seeder.replicate_hot(100, 3, 4).await;
    assert!(placed >= 3, "placed {placed}");
    tokio::time::sleep(Duration::from_millis(500)).await; // replicas announce asynchronously
    let providers_after = others[5]
        .dht
        .find_providers(
            &others[5].node,
            &chunk,
            &ws_net::dht::LookupOptions::default(),
        )
        .await
        .into_iter()
        .filter(|r| r.kind == ProviderKind::Whole)
        .count();
    assert!(
        providers_after >= 3,
        "{providers_before} → {providers_after}"
    );
    // a replica serves correct bytes
    let holder = others
        .iter()
        .find(|o| o.store.contains(&chunk))
        .expect("some peer holds a replica");
    assert_eq!(
        holder.store.get(&chunk).unwrap().unwrap(),
        seeder.store.get(&chunk).unwrap().unwrap()
    );
    // demand is decayed after a pass, so a quiet chunk stops being replicated
    assert!(seeder.service.demand.hottest(100, 1_000).is_empty());
}

#[tokio::test]
async fn replication_rejects_lies_and_respects_budgets() {
    let (h1, h2) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut tight = cfg(&h1);
    tight.service.replica_budget = 1000;
    let holder = spawn(tight).await;
    let sender = spawn(cfg(&h2)).await;
    let good = random_bytes(5000, 1);
    // wrong bytes for the claimed id
    let r = sender
        .node
        .request(
            &holder.contact(),
            &Request::PutChunk {
                id: ObjectId::of(b"other"),
                data: good.clone(),
            },
        )
        .await
        .unwrap();
    assert!(matches!(r, Response::Denied(_)), "{r:?}");
    assert!(!holder.store.contains(&ObjectId::of(b"other")));
    // correct bytes but over the replica budget
    let r = sender
        .node
        .request(
            &holder.contact(),
            &Request::PutChunk {
                id: ObjectId::of(&good),
                data: good.clone(),
            },
        )
        .await
        .unwrap();
    assert!(matches!(r, Response::Busy { .. }), "{r:?}");
    assert!(!holder.store.contains(&ObjectId::of(&good)));
    let small = random_bytes(500, 2);
    let r = sender
        .node
        .request(
            &holder.contact(),
            &Request::PutChunk {
                id: ObjectId::of(&small),
                data: small.clone(),
            },
        )
        .await
        .unwrap();
    assert!(matches!(r, Response::Ok));
    assert!(holder.store.contains(&ObjectId::of(&small)));
}

fn tkey(hw: &str) -> ws_telemetry::ProfileKey {
    ws_telemetry::ProfileKey {
        family: "dense".into(),
        model_core: "llama-q4".into(),
        target: "decode".into(),
        capsule: "c".into(),
        hardware: hw.into(),
        runtime: "rt".into(),
        workload: "chat".into(),
    }
}

#[tokio::test]
async fn population_priors_flow_through_the_swarm_without_leaking_individuals() {
    let homes: Vec<_> = (0..9).map(|_| tempfile::tempdir().unwrap()).collect();
    let mut nodes: Vec<Arc<Swarm>> = Vec::new();
    for h in &homes {
        let mut c = cfg(h);
        c.service.telemetry_min_reporters = 4;
        let s = spawn(c).await;
        if let Some(first) = nodes.first() {
            s.join(&[first.contact()]).await;
        }
        nodes.push(s);
    }
    let key = tkey("nvidia/rtx-4090");
    let m = |v: f64| ws_telemetry::Measurement {
        decode_tps: Some(v),
        ttft_ms: Some(v * 2.0),
        ..Default::default()
    };
    // five honest nodes and one liar
    for (i, v) in [98.0, 101.0, 100.0, 103.0, 99.0].iter().enumerate() {
        assert!(nodes[i].submit_telemetry(&key, &m(*v)).await.unwrap() >= 1);
    }
    assert!(nodes[5].submit_telemetry(&key, &m(9_000.0)).await.unwrap() >= 1);
    // the same node reporting again changes nothing: one vote per authenticated node
    for _ in 0..3 {
        nodes[5].submit_telemetry(&key, &m(9_000.0)).await.unwrap();
    }

    let prior = nodes[8]
        .fetch_prior(&key, "decode_tps")
        .await
        .unwrap()
        .expect("enough reporters for a prior");
    assert!(prior.reporters >= 4 && prior.reporters <= 6, "{prior:?}");
    assert!(
        (99.0..=103.0).contains(&prior.median),
        "a single liar cannot move the median: {prior:?}"
    );
    assert_eq!(prior.level, 0);
    // an unseen configuration has no prior (and nobody is singled out)
    assert!(
        nodes[8]
            .fetch_prior(&tkey("amd/other"), "decode_tps")
            .await
            .unwrap()
            .is_none()
    );
    // which experts a model uses travels the same way
    let model = ObjectId::of(b"a mixture");
    let hot = |e: usize| {
        vec![
            vec![],
            ws_telemetry::shares(
                &(0..8)
                    .map(|i| if i == e { 9.0 } else { 1.0 })
                    .collect::<Vec<_>>(),
            ),
        ]
    };
    for n in &nodes[..3] {
        assert!(n.submit_usage(&model, hot(2)).await.unwrap() >= 1);
    }
    assert!(
        nodes[8].fetch_usage(&model).await.unwrap().is_none(),
        "three are too few"
    );
    assert!(nodes[3].submit_usage(&model, hot(2)).await.unwrap() >= 1);
    assert!(nodes[4].submit_usage(&model, hot(5)).await.unwrap() >= 1);
    assert!(nodes[5].submit_usage(&model, hot(2)).await.unwrap() >= 1);
    let (n, usage) = nodes[8]
        .fetch_usage(&model)
        .await
        .unwrap()
        .expect("enough now");
    assert!((4..=6).contains(&n), "{n}");
    assert!(usage[1][2] > 5 * usage[1][5], "{usage:?}");
    // a metric nobody reported has none either
    assert!(
        nodes[8]
            .fetch_prior(&key, "energy_j_per_token")
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn telemetry_is_validated_rate_limited_and_can_be_switched_off() {
    let (h1, h2, h3) = (
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
    );
    let mut c = cfg(&h1);
    c.service.telemetry_rate_per_min = 10;
    let agg = spawn(c).await;
    let client = spawn(cfg(&h2)).await;
    let r = |metric: &str, value: f64| ws_net::TelemetryReport {
        key: ["a", "b", "c", "d", "e", "f", "g"].map(String::from),
        metric: metric.into(),
        value,
    };
    let contact = agg.contact();
    let send = |reports| {
        let (c, node) = (contact, client.node.clone());
        async move { node.request(&c, &Request::SubmitReports { reports }).await }
    };
    assert!(matches!(
        send(vec![r("not_a_metric", 1.0)]).await.unwrap(),
        Response::Error(_)
    ));
    assert!(matches!(
        send(vec![
            r("decode_tps", f64::NAN),
            r("decode_tps", -5.0),
            r("decode_tps", 1e15)
        ])
        .await
        .unwrap(),
        Response::Error(_)
    ));
    assert!(matches!(
        send(vec![r("decode_tps", 50.0)]).await.unwrap(),
        Response::Ok
    ));
    let mut long = r("decode_tps", 1.0);
    long.key[0] = "x".repeat(500);
    assert!(matches!(
        send(vec![long]).await.unwrap(),
        Response::Error(_)
    ));
    assert!(
        matches!(
            send(vec![r("decode_tps", 1.0); 65]).await.unwrap(),
            Response::Error(_)
        ),
        "oversized batches are refused"
    );
    // rate limit: 10 per minute; every attempt counts, valid or not (6 used so far)
    assert!(matches!(
        send(vec![r("decode_tps", 2.0); 4]).await.unwrap(),
        Response::Ok
    ));
    assert!(matches!(
        send(vec![r("decode_tps", 3.0)]).await.unwrap(),
        Response::Busy { .. }
    ));

    // strict privacy mode: nothing leaves, nothing is fetched
    let mut quiet = cfg(&h3);
    quiet.telemetry_enabled = false;
    let private = spawn(quiet).await;
    assert!(
        private
            .submit_telemetry(
                &tkey("x"),
                &ws_telemetry::Measurement {
                    decode_tps: Some(1.0),
                    ..Default::default()
                }
            )
            .await
            .is_err()
    );
    assert!(private.fetch_prior(&tkey("x"), "decode_tps").await.is_err());
    assert!(
        client
            .submit_telemetry(&tkey("x"), &ws_telemetry::Measurement::default())
            .await
            .is_err(),
        "an empty measurement is not a report"
    );
}

#[tokio::test]
async fn availability_summaries_are_served_and_steer_fetch_order() {
    let (h1, h2) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let seeder = spawn(cfg(&h1)).await;
    let model = install(&seeder, 31, 400_000);
    let other = spawn(cfg(&h2)).await;
    other.join(&[seeder.contact()]).await;
    // the raw protocol: a summary that never hides what the seeder holds
    let r = other
        .node
        .request(&seeder.contact(), &Request::GetSummary)
        .await
        .unwrap();
    let Response::Summary(bytes) = r else {
        panic!("{r:?}")
    };
    let s: ws_swarm::bloom::Summary = postcard::from_bytes(&bytes).unwrap();
    assert!(s.validate());
    for c in model.manifest.unique_chunk_ids() {
        assert!(s.may_contain(&c));
    }
    assert!(!s.may_contain(&ObjectId::of(b"nobody has this")));
    // exchanging populates the shared book, and a fetch still works through it
    assert!(other.exchange_summaries(8).await >= 1);
    seeder.announce_model(&model.root).await.unwrap();
    let env = other.pull_manifest(&model.root, None).await.unwrap();
    let p = WeightProvider::new(
        env.manifest.clone(),
        other.sources(),
        None,
        ProviderConfig::default(),
    )
    .unwrap();
    read_all(&p, &model).await;
}

#[tokio::test]
async fn a_restarted_node_rejoins_from_its_saved_routing_table_without_seeds() {
    let (ha, hb) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let a = spawn(cfg(&ha)).await;
    let b = spawn(cfg(&hb)).await;
    assert!(b.join(&[a.contact()]).await >= 1);
    assert!(
        hb.path().join("routing.bin").exists(),
        "joining persists the routing table"
    );
    drop(b);
    // a new process with the same home and no seeds learns the old contact from disk, pings it and keeps it
    let b2 = spawn(cfg(&hb)).await;
    assert_eq!(b2.dht.routing_len(), 0);
    assert!(
        b2.join(&[]).await >= 1,
        "the saved contact was alive and was re-learned"
    );
    // a dead hint is dropped rather than trusted: remember a peer at an address nobody listens on
    let hc = TempDir::new().unwrap();
    let dead = ws_net::Contact {
        id: ws_net::NodeId([9; 32]),
        addr: "127.0.0.1:1".parse().unwrap(),
    };
    std::fs::write(
        hc.path().join("routing.bin"),
        ws_net::dht::encode_contacts(&[dead]),
    )
    .unwrap();
    let c = spawn(cfg(&hc)).await;
    assert_eq!(
        c.join(&[]).await,
        0,
        "an unreachable remembered peer is not added to the table"
    );
}

#[tokio::test]
async fn a_peer_that_floods_a_handler_is_told_to_back_off_while_others_are_served() {
    let h = TempDir::new().unwrap();
    let mut c = cfg(&h);
    c.service.rate = ws_swarm::ratelimit::RateConfig {
        per_sec: 1.0,
        burst: 30.0,
        max_peers: 100,
    };
    let server = spawn(c).await;
    let (hf, hg) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let (flooder, polite) = (spawn(cfg(&hf)).await, spawn(cfg(&hg)).await);
    let (mut ok, mut busy) = (0, 0);
    for _ in 0..60 {
        match flooder
            .node
            .request(
                &server.contact(),
                &Request::GetPlan {
                    manifest: ObjectId::of(b"x"),
                },
            )
            .await
        {
            Ok(Response::Busy { retry_ms }) => {
                assert!(retry_ms >= 1);
                busy += 1
            }
            Ok(_) => ok += 1,
            Err(e) => panic!("{e}"),
        }
    }
    // GetPlan costs 5 tokens: a burst of 30 admits about six of them (plus a little refill), the rest are refused
    assert!((5..=8).contains(&ok), "admitted {ok}");
    assert_eq!(ok + busy, 60);
    assert!(
        matches!(
            polite
                .node
                .request(&server.contact(), &Request::Ping { nonce: 7 })
                .await,
            Ok(Response::Pong { nonce: 7 })
        ),
        "another peer is unaffected"
    );
}

async fn http(addr: std::net::SocketAddr, raw: &[u8]) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    s.write_all(raw).await.unwrap();
    let mut out = Vec::new();
    s.read_to_end(&mut out).await.unwrap();
    String::from_utf8_lossy(&out).into_owned()
}

#[tokio::test]
async fn the_metrics_endpoint_reports_node_state_and_serves_nothing_else() {
    let (ha, hb) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let a = spawn(cfg(&ha)).await;
    let b = spawn(cfg(&hb)).await;
    b.join(&[a.contact()]).await;
    let (addr, _task) = a
        .serve_metrics("127.0.0.1:0".parse().unwrap())
        .await
        .unwrap();
    let ok = http(addr, b"GET /metrics HTTP/1.1\r\nhost: x\r\n\r\n").await;
    assert!(ok.starts_with("HTTP/1.1 200 OK"), "{ok}");
    assert!(ok.contains("# TYPE weightswarm_routing_table_peers gauge"));
    assert!(ok.contains("weightswarm_routing_table_peers 1"), "{ok}");
    assert!(ok.contains("weightswarm_requests_handled_total"));
    assert!(ok.contains("weightswarm_store_objects 0"));
    assert!(
        http(addr, b"GET /secrets HTTP/1.1\r\n\r\n")
            .await
            .starts_with("HTTP/1.1 404")
    );
    assert!(
        http(addr, b"POST /metrics HTTP/1.1\r\n\r\n")
            .await
            .starts_with("HTTP/1.1 404")
    );
    // garbage and a client that sends an oversized head without ever finishing it are refused, not hung on
    assert!(http(addr, &[0xFF; 5000]).await.starts_with("HTTP/1.1 400"));
    // the node still answers afterwards
    assert!(
        http(addr, b"GET /metrics HTTP/1.1\r\n\r\n")
            .await
            .starts_with("HTTP/1.1 200")
    );
}
