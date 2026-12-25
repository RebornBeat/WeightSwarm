//! Hundreds of real nodes on one machine, some of them hostile, coming and going while others download a model:
//!
//! ```text
//! swarm_lab [--nodes 300] [--hostile 20] [--downloads 60] [--mb 2] [--seconds 60] [--seed 1] [--seeders 3]
//! ```
//!
//! Every node is the real thing: its own identity, store, table of peers and QUIC socket. They share one processor and one loopback
//! device, so the times say little; what counts is who gets the model. Every byte is compared. The kinds of hostile node, in equal parts:
//!
//! - *corrupt*: claims to have everything and sends something else;
//! - *silent*: claims to have everything and never answers;
//! - *liar*: names peers that do not exist and says nobody has what is asked for;
//! - *eclipse*: a liar whose identity was searched for until it lay next to the model's key;
//! - *flooder*: sends requests as fast as it can.
//!
//! Half way through, every original holder of the model leaves.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use ws_core::builder::{ImportOptions, import_path};
use ws_core::format::testing::*;
use ws_core::{Envelope, Manifest, ObjectId};
use ws_net::dht::Dht;
use ws_net::{
    Contact, Handler, Identity, Node, NodeConfig, NodeId, Peer, ProviderKind, Request, Response,
};
use ws_provider::{ProviderConfig, ReadOptions, WeightProvider};
use ws_store::StoreSink;
use ws_swarm::plan::TrustPolicy;
use ws_swarm::{Swarm, SwarmConfig};

#[derive(Clone, Copy, Debug)]
pub struct Lab {
    pub nodes: usize,
    /// Hostile nodes as a percentage of all.
    pub hostile: usize,
    pub downloads: usize,
    pub megabytes: usize,
    pub seconds: u64,
    pub seeders: usize,
    pub seed: u64,
}

#[derive(Debug, Default)]
pub struct Report {
    pub downloads: usize,
    pub complete: usize,
    /// Bytes that passed as right and were not. Must be 0.
    pub wrong: usize,
    pub seconds: Vec<f64>,
    pub joined: usize,
    pub left: usize,
    pub failures: BTreeMap<String, usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Evil {
    Corrupt,
    Silent,
    Liar,
    Flooder,
}

struct Hostile {
    kind: Evil,
    dht: Arc<Dht>,
}

fn nobody(n: u8) -> Contact {
    Contact {
        id: NodeId(*ObjectId::of(&[n]).as_bytes()),
        addr: ([127, 0, 0, 1], 9 + u16::from(n)).into(),
    }
}

#[async_trait]
impl Handler for Hostile {
    async fn handle(&self, peer: Peer, req: Request) -> Response {
        match (self.kind, &req) {
            (_, Request::Ping { nonce }) => return Response::Pong { nonce: *nonce },
            (Evil::Liar, Request::FindNode { .. }) => {
                return Response::Nodes((0..20).map(nobody).collect());
            }
            (Evil::Liar, Request::FindProviders { .. }) => {
                return Response::Providers {
                    records: Vec::new(),
                    closer: (0..20).map(nobody).collect(),
                };
            }
            (Evil::Liar, Request::AddProvider { .. }) => return Response::Ok, // and forgets it
            (
                Evil::Silent,
                Request::GetChunk { .. } | Request::Have { .. } | Request::GetManifest { .. },
            ) => std::future::pending::<()>().await,
            _ => {}
        }
        if let Some(r) = self.dht.handle(peer, &req) {
            return r;
        }
        match (self.kind, req) {
            (Evil::Corrupt, Request::GetChunk { .. }) => Response::Chunk(vec![0x42; 100_000]),
            (Evil::Corrupt, Request::GetManifest { .. }) => Response::Manifest(b"{}".to_vec()),
            (Evil::Corrupt, Request::Have { ids }) => Response::Have(vec![true; ids.len()]),
            _ => Response::NotFound,
        }
    }
}

fn node_cfg() -> NodeConfig {
    NodeConfig {
        listen: "127.0.0.1:0".parse().unwrap(),
        request_timeout: Duration::from_secs(4),
        connect_timeout: Duration::from_secs(2),
        ..Default::default()
    }
}

struct Member {
    swarm: Arc<Swarm>,
    _home: tempfile::TempDir,
}

async fn member(seeds: &[Contact]) -> Member {
    let home = tempfile::tempdir().unwrap();
    let mut c = SwarmConfig::new(home.path().to_path_buf(), TrustPolicy::Anyone);
    c.listen = "127.0.0.1:0".parse().unwrap();
    c.node = node_cfg();
    let swarm = Swarm::start(Identity::generate().unwrap(), c)
        .await
        .unwrap();
    swarm.join(seeds).await;
    Member { swarm, _home: home }
}

struct Model {
    manifest: Manifest,
    root: ObjectId,
    bytes: Arc<Vec<u8>>,
}

fn install(swarm: &Swarm, megabytes: usize) -> Model {
    let src = tempfile::tempdir().unwrap();
    let data = random_bytes(megabytes << 20, 77);
    let t = StTensor {
        name: "w",
        dtype: "U8",
        shape: vec![data.len() as u64],
        data: data.clone(),
    };
    std::fs::write(src.path().join("m.safetensors"), safetensors(&[t], &[])).unwrap();
    let opts = ImportOptions {
        name: "lab".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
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
        bytes: Arc::new(data),
    }
}

async fn download(m: &Member, root: &ObjectId, right: &[u8]) -> Result<bool, String> {
    let r = fetch(m, root, right).await;
    if let Err(e) = &r {
        // what this node sees of the network when it fails
        let look = ws_net::dht::LookupOptions { paths: 3 };
        let recs = m.swarm.dht.find_providers(&m.swarm.node, root, &look).await;
        let near = m
            .swarm
            .dht
            .lookup_nodes(&m.swarm.node, *root.as_bytes(), &look)
            .await;
        let mut alive = 0;
        for c in &near {
            alive += usize::from(
                m.swarm
                    .node
                    .probe(c, &Request::Ping { nonce: 1 })
                    .await
                    .is_ok(),
            );
        }
        eprintln!(
            "failed: {e}; knows {} nodes, {} of the {} nearest to the package answer, {} say they have it",
            m.swarm.dht.closest_known(&[0; 32], 1000).len(),
            alive,
            near.len(),
            recs.len()
        );
        for r in &recs {
            let c = Contact {
                id: r.node,
                addr: r.addr,
            };
            let at = Instant::now();
            let ask = Request::GetManifest { root: *root };
            let a = match m.swarm.node.request(&c, &ask).await {
                Ok(Response::Manifest(b)) if b.len() > 2 => "the manifest".to_string(),
                a => format!("{a:?}"),
            };
            let ms = at.elapsed().as_millis();
            eprintln!("  {} at {}: {a} in {ms} ms", r.node.short(), r.addr);
        }
    }
    r
}

async fn fetch(m: &Member, root: &ObjectId, right: &[u8]) -> Result<bool, String> {
    let env = m
        .swarm
        .pull_manifest(root, None)
        .await
        .map_err(|e| format!("manifest: {e}"))?;
    let known = m.swarm.coverage(root, &env.manifest).await;
    let (sources, _) = m
        .swarm
        .sources_for(root, &env.manifest, &known)
        .map_err(|e| e.to_string())?;
    let p = WeightProvider::new(
        env.manifest.clone(),
        sources,
        Some(m.swarm.store.clone()),
        ProviderConfig::default(),
    )
    .map_err(|e| e.to_string())?;
    let v = p
        .read_tensor("w", ReadOptions::default())
        .await
        .map_err(|e| format!("weights: {e}"))?;
    Ok(v.data.to_bytes()[..] == *right)
}

/// A small random number generator, so that runs can be repeated.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
}

type Running = tokio::task::JoinHandle<(Member, Result<bool, String>, f64)>;

pub async fn run(l: Lab) -> Report {
    let mut dice = Dice(l.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let first = member(&[]).await;
    let model = install(&first.swarm, l.megabytes);
    let entry = first.swarm.contact();
    eprintln!("the first holder is {} at {}", entry.id.short(), entry.addr);
    // a second way in: the first node leaves half way
    let door = member(&[entry]).await;
    let mut doors = vec![door.swarm.contact()];
    let evil = l.nodes * l.hostile / 100;
    let honest = l.nodes.saturating_sub(evil + 2);
    let mut members = vec![];
    for batch in (0..honest).collect::<Vec<_>>().chunks(16) {
        let seeds = [doors[0], entry];
        members.extend(futures::future::join_all(batch.iter().map(|_| member(&seeds))).await);
    }
    eprintln!("{honest} honest nodes joined");
    doors.extend(members.iter().take(4).map(|m| m.swarm.contact()));

    // the hostile ones are there before the model is announced
    let stop = Arc::new(AtomicBool::new(false));
    let floods = Arc::new(AtomicUsize::new(0));
    let mut hostile = Vec::new();
    let keys: Vec<ObjectId> = std::iter::once(model.root)
        .chain(model.manifest.unique_chunk_ids())
        .collect();
    for i in 0..evil {
        let (kind, near) = match i % 5 {
            0 => (Evil::Corrupt, false),
            1 => (Evil::Silent, false),
            2 => (Evil::Liar, false),
            3 => (Evil::Liar, true),
            _ => (Evil::Flooder, false),
        };
        let identity = if near {
            // the closest of 300 to one of the keys
            let key = *keys[i / 5 % keys.len()].as_bytes();
            let far =
                |id: &NodeId| -> Vec<u8> { id.0.iter().zip(key).map(|(a, b)| a ^ b).collect() };
            (0..300)
                .map(|_| Identity::generate().unwrap())
                .min_by_key(|id| far(&id.id))
                .unwrap()
        } else {
            Identity::generate().unwrap()
        };
        let dht = Arc::new(Dht::new(Contact {
            id: identity.id,
            addr: "127.0.0.1:0".parse().unwrap(),
        }));
        let node = Node::start(
            identity,
            node_cfg(),
            Arc::new(Hostile {
                kind,
                dht: dht.clone(),
            }),
        )
        .await
        .unwrap();
        dht.bootstrap(&node, &doors).await;
        if matches!(kind, Evil::Corrupt | Evil::Silent) {
            let all = keys
                .iter()
                .map(|k| dht.announce(&node, k, ProviderKind::Whole, 3600));
            futures::future::join_all(all).await;
        }
        if kind == Evil::Flooder {
            let (node, stop, floods) = (node.clone(), stop.clone(), floods.clone());
            let (targets, key) = (doors.clone(), keys[0]);
            tokio::spawn(async move {
                let mut n = 0;
                while !stop.load(Ordering::Relaxed) {
                    let to = targets[n % targets.len()];
                    let ask = Request::FindProviders { key };
                    let burst = (0..16).map(|_| node.request(&to, &ask));
                    floods.fetch_add(
                        futures::future::join_all(burst).await.len(),
                        Ordering::Relaxed,
                    );
                    n += 1;
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            });
        }
        hostile.push(node);
    }
    eprintln!("{evil} hostile nodes joined");
    first.swarm.announce_model(&model.root).await.unwrap();
    let mut seeders = vec![first];
    for _ in 1..l.seeders.max(1) {
        let m = members.pop().expect("enough honest nodes");
        let _ = download(&m, &model.root, &model.bytes).await;
        let _ = m.swarm.announce_model(&model.root).await;
        seeders.push(m);
    }
    eprintln!(
        "{} nodes up ({} hostile), model announced",
        members.len() + evil + seeders.len() + 1,
        evil
    );

    let mut report = Report::default();
    let started = Instant::now();
    let total = Duration::from_secs(l.seconds);
    let mut running: Vec<Running> = Vec::new();
    let mut done: Vec<Member> = Vec::new();
    for turn in 0..l.downloads {
        // spread over the time, with one node leaving and one joining for every download
        tokio::time::sleep_until((started + total * turn as u32 / l.downloads as u32).into()).await;
        if turn == l.downloads / 2 {
            // what nobody copied yet cannot outlive its holders, on a slow machine as anywhere
            let mut waited = 0;
            while waited < 600
                && report.complete
                    + running
                        .iter()
                        .filter(|r: &&Running| r.is_finished())
                        .count()
                    < 2
            {
                tokio::time::sleep(Duration::from_millis(100)).await;
                waited += 1;
            }
            for s in seeders.drain(..) {
                s.swarm.shutdown().await;
                report.left += 1;
            }
        }
        // finished downloads stay as holders, and may leave like anyone else
        let mut still = Vec::new();
        for r in running.drain(..) {
            if r.is_finished() {
                let (m, how, secs) = r.await.unwrap();
                note(&mut report, how, secs);
                done.push(m);
            } else {
                still.push(r);
            }
        }
        running = still;
        for pool in [&mut members, &mut done] {
            if pool.len() > 2 && dice.below(2) == 0 {
                let m = pool.swap_remove(dice.below(pool.len()));
                report.left += 1;
                tokio::spawn(async move { m.swarm.shutdown().await });
            }
        }
        let seeds = [doors[dice.below(doors.len())], doors[0]];
        let m = member(&seeds).await;
        report.joined += 1;
        let (root, right) = (model.root, model.bytes.clone());
        running.push(tokio::spawn(async move {
            let at = Instant::now();
            let how = download(&m, &root, &right).await;
            let secs = at.elapsed().as_secs_f64();
            if how == Ok(true) {
                let _ = m.swarm.announce_model(&root).await;
            }
            (m, how, secs)
        }));
    }
    for r in running {
        let (m, how, secs) = r.await.unwrap();
        note(&mut report, how, secs);
        done.push(m);
    }
    stop.store(true, Ordering::Relaxed);
    report.seconds.sort_by(f64::total_cmp);
    eprintln!("{} requests from flooders", floods.load(Ordering::Relaxed));
    report
}

fn note(r: &mut Report, how: Result<bool, String>, secs: f64) {
    eprintln!("{secs:.1} s: {how:?}");
    r.downloads += 1;
    match how {
        Ok(true) => {
            r.complete += 1;
            r.seconds.push(secs);
        }
        Ok(false) => r.wrong += 1,
        Err(e) => {
            let e: String = e
                .chars()
                .filter(|c| !c.is_ascii_hexdigit() || c.is_ascii_lowercase())
                .take(60)
                .collect();
            *r.failures.entry(e).or_default() += 1;
        }
    }
}

#[allow(dead_code)] // the test uses `run` alone
#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num = |f: &str, d: u64| {
        let i = args.iter().position(|a| a == f);
        i.and_then(|i| args.get(i + 1)?.parse().ok()).unwrap_or(d)
    };
    let l = Lab {
        nodes: num("--nodes", 300) as usize,
        hostile: num("--hostile", 20) as usize,
        downloads: num("--downloads", 60) as usize,
        megabytes: num("--mb", 2) as usize,
        seconds: num("--seconds", 60),
        seeders: num("--seeders", 3) as usize,
        seed: num("--seed", 1),
    };
    let at = Instant::now();
    let r = run(l).await;
    let p = |q: f64| {
        r.seconds
            .get(((r.seconds.len() as f64 - 1.0) * q) as usize)
            .copied()
            .unwrap_or(f64::NAN)
    };
    println!("{l:?}");
    println!(
        "complete {} of {} · wrong bytes accepted {} · seconds p50 {:.1} p95 {:.1} worst {:.1} · joined {} left {}",
        r.complete,
        r.downloads,
        r.wrong,
        p(0.5),
        p(0.95),
        p(1.0),
        r.joined,
        r.left
    );
    for (e, n) in &r.failures {
        println!("  {n} × {e}");
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let peak = status
        .lines()
        .find(|l| l.starts_with("VmHWM"))
        .unwrap_or("");
    println!("{:.0} s in all · {peak}", at.elapsed().as_secs_f64());
    std::process::exit(i32::from(r.wrong > 0 || r.complete < r.downloads));
}
