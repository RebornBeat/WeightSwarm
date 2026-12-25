//! One node of a small network laboratory (`scripts/net_lab.py` builds networks with real routers around it):
//!
//! ```text
//! lab serve  --me FILE [--join FILE] [--listen ADDR]           answers, and stays connected to the node in FILE
//! lab fetch  --from FILE [--join FILE] [--mb N] [--paths N]    dials it and moves N megabytes
//! ```
//!
//! `--me` writes the node's id and address for others to use.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use ws_core::ObjectId;
use ws_net::*;

/// A megabyte for whoever asks, and introductions between the nodes it knows.
#[derive(Default)]
struct Lab {
    node: std::sync::OnceLock<std::sync::Weak<Node>>,
}

#[async_trait]
impl Handler for Lab {
    async fn handle(&self, peer: Peer, req: Request) -> Response {
        let node = self.node.get().and_then(|n| n.upgrade());
        match (req, node) {
            (Request::Ping { nonce }, _) => Response::Pong { nonce },
            (Request::WhoAmI, _) => Response::YouAre { addr: peer.addr },
            (Request::GetChunk { .. }, _) => Response::Chunk(vec![7; 1 << 20]),
            (Request::Punch { target, requester }, Some(n)) => match n.known_contact(&target) {
                Some(t) => match n.request(&t, &Request::PunchNotify { requester }).await {
                    Ok(_) => Response::Ok,
                    Err(_) => Response::NotFound,
                },
                None => Response::NotFound,
            },
            (Request::PunchNotify { requester }, Some(n)) => {
                tokio::spawn(
                    async move { n.request(&requester, &Request::Ping { nonce: 0 }).await },
                );
                Response::Ok
            }
            _ => Response::NotFound,
        }
    }
}

fn contact(file: &str) -> Contact {
    for _ in 0..200 {
        if let Ok(t) = std::fs::read_to_string(file)
            && let Some((id, addr)) = t.trim().split_once(' ')
        {
            let id = hex::decode(id).expect("hex").try_into().expect("32 bytes");
            return Contact {
                id: NodeId(id),
                addr: addr.parse().expect("an address"),
            };
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("{file} did not appear");
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| {
        let i = args.iter().position(|a| a == f)?;
        args.get(i + 1).cloned()
    };
    let num = |f: &str, d: usize| flag(f).and_then(|v| v.parse().ok()).unwrap_or(d);
    let cfg = NodeConfig {
        listen: flag("--listen").map_or("0.0.0.0:0".parse().unwrap(), |l| l.parse().unwrap()),
        max_paths: num("--paths", 4) as u32,
        idle_timeout: Duration::from_secs(num("--idle", 24) as u64),
        ..Default::default()
    };
    let lab = Arc::new(Lab::default());
    let node = Node::start(Identity::generate().unwrap(), cfg, lab.clone())
        .await
        .unwrap();
    let _ = lab.node.set(Arc::downgrade(&node));
    let helper = flag("--join").map(|f| contact(&f));
    let mut seen = None;
    if let Some(h) = &helper
        && let Ok(Response::YouAre { addr }) = node.request(h, &Request::WhoAmI).await
    {
        seen = Some(addr);
    }
    if let Some(f) = flag("--me") {
        // as others see us, where somebody could tell
        let addr = flag("--at")
            .map(|a| a.parse().unwrap())
            .or(seen)
            .unwrap_or(node.local_addr());
        std::fs::write(&f, format!("{} {addr}", hex::encode(node.id().0))).unwrap();
    }
    if args[0] == "serve" {
        std::future::pending::<()>().await;
    }
    let from = contact(&flag("--from").expect("--from"));
    let started = Instant::now();
    let r = node.request(&from, &Request::Ping { nonce: 1 }).await;
    println!(
        "connected={} after_ms={} punched={}",
        r.is_ok(),
        started.elapsed().as_millis(),
        node.punched_connections()
    );
    if r.is_err() {
        println!("error={:?}", r.err());
        std::process::exit(1);
    }
    tokio::time::sleep(Duration::from_millis(num("--settle", 1500) as u64)).await;
    let id = ObjectId::of(b"x");
    let (mb, started) = (num("--mb", 0), Instant::now());
    let mut lanes = Vec::new();
    for lane in 0..8 {
        let (node, from) = (node.clone(), from);
        lanes.push(tokio::spawn(async move {
            let (mut failed, mut worst) = (0, 0u128);
            for _ in (lane..mb).step_by(8) {
                let at = Instant::now();
                failed += usize::from(
                    node.request(&from, &Request::GetChunk { id })
                        .await
                        .is_err(),
                );
                worst = worst.max(at.elapsed().as_millis());
            }
            (failed, worst)
        }));
    }
    let (mut failed, mut worst) = (0, 0);
    for l in lanes {
        let (f, w) = l.await.unwrap();
        failed += f;
        worst = worst.max(w);
    }
    let secs = started.elapsed().as_secs_f64();
    println!(
        "mb={mb} failed={failed} mb_per_s={:.1} slowest_ms={worst} connections={}",
        mb as f64 / secs,
        node.pooled_connections(&from.id)
    );
    for (theirs, ours, sent, received) in node.paths(&from.id) {
        println!("path to={theirs} from={ours:?} sent={sent} received={received}");
    }
}
