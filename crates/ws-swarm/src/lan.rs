//! LAN discovery: signed UDP beacons let nodes on one network find each
//! other without the DHT and fetch from each other at wire speed. A beacon
//! only says "node X listens on port P"; the QUIC handshake still pins X's
//! identity, so a forged beacon can misdirect but never impersonate.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::net::UdpSocket;
use tokio::task::JoinHandle;
use ws_net::{Contact, Identity, NodeId};

const MAGIC: &[u8; 4] = b"WSLB";

#[derive(Serialize, Deserialize)]
struct Beacon {
    public_key: [u8; 32],
    quic_port: u16,
    unix_ms: u64,
    signature: Vec<u8>,
}

fn signed_bytes(pk: &[u8; 32], port: u16, ms: u64) -> Vec<u8> {
    let mut m = b"weightswarm.lan.v1\0".to_vec();
    m.extend_from_slice(pk);
    m.extend_from_slice(&port.to_le_bytes());
    m.extend_from_slice(&ms.to_le_bytes());
    m
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn verify(b: &Beacon) -> bool {
    use ed25519_dalek::{Signature, Verifier, VerifyingKey};
    let Ok(vk) = VerifyingKey::from_bytes(&b.public_key) else {
        return false;
    };
    let Ok(sig) = <[u8; 64]>::try_from(b.signature.as_slice()) else {
        return false;
    };
    vk.verify(
        &signed_bytes(&b.public_key, b.quic_port, b.unix_ms),
        &Signature::from_bytes(&sig),
    )
    .is_ok()
}

#[derive(Clone, Debug)]
pub struct LanConfig {
    /// Local UDP socket to listen for beacons on.
    pub bind: SocketAddr,
    /// Where to send beacons (broadcast/multicast addresses in production).
    pub targets: Vec<SocketAddr>,
    pub interval: Duration,
    pub expiry: Duration,
}

impl LanConfig {
    /// Standard LAN setup: listen and broadcast on UDP port 47123.
    pub fn standard() -> Self {
        LanConfig {
            bind: "0.0.0.0:47123".parse().unwrap(),
            targets: vec!["255.255.255.255:47123".parse().unwrap()],
            interval: Duration::from_secs(5),
            expiry: Duration::from_secs(20),
        }
    }
}

/// Peers recently seen on the local network.
#[derive(Default)]
pub struct LanPeers {
    map: Mutex<HashMap<NodeId, (Contact, Instant)>>,
}

impl LanPeers {
    pub fn contacts(&self, expiry: Duration) -> Vec<Contact> {
        let mut m = self.map.lock().unwrap_or_else(|p| p.into_inner());
        m.retain(|_, (_, seen)| seen.elapsed() < expiry);
        m.values().map(|(c, _)| *c).collect()
    }

    pub fn contains(&self, id: &NodeId) -> bool {
        self.map
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains_key(id)
    }

    fn insert(&self, c: Contact) {
        self.map
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(c.id, (c, Instant::now()));
    }
}

pub struct Lan {
    pub peers: Arc<LanPeers>,
    pub expiry: Duration,
    tasks: Vec<JoinHandle<()>>,
}

impl Lan {
    pub async fn start(identity: Identity, quic_port: u16, cfg: LanConfig) -> std::io::Result<Lan> {
        let sock = Arc::new(UdpSocket::bind(cfg.bind).await?);
        sock.set_broadcast(true)?;
        let peers = Arc::new(LanPeers::default());
        let me = identity.id;
        let mut tasks = Vec::new();

        let (s, p) = (sock.clone(), peers.clone());
        tasks.push(tokio::spawn(async move {
            let mut buf = vec![0u8; 2048];
            loop {
                let Ok((n, from)) = s.recv_from(&mut buf).await else {
                    continue;
                };
                if n < 4 || &buf[..4] != MAGIC {
                    continue;
                }
                let Ok(b) = postcard::from_bytes::<Beacon>(&buf[4..n]) else {
                    continue;
                };
                if !verify(&b) || now_ms().abs_diff(b.unix_ms) > 60_000 {
                    continue;
                }
                let id = NodeId::from_public_key(&b.public_key);
                if id != me {
                    p.insert(Contact {
                        id,
                        addr: SocketAddr::new(from.ip(), b.quic_port),
                    });
                }
            }
        }));

        let targets = cfg.targets.clone();
        let interval = cfg.interval;
        tasks.push(tokio::spawn(async move {
            loop {
                let ms = now_ms();
                let pk = identity.public_key();
                let sig = identity.sign(&signed_bytes(&pk, quic_port, ms)).to_vec();
                if let Ok(body) = postcard::to_stdvec(&Beacon {
                    public_key: pk,
                    quic_port,
                    unix_ms: ms,
                    signature: sig,
                }) {
                    let mut pkt = MAGIC.to_vec();
                    pkt.extend_from_slice(&body);
                    for t in &targets {
                        let _ = sock.send_to(&pkt, t).await;
                    }
                }
                tokio::time::sleep(interval).await;
            }
        }));
        Ok(Lan {
            peers,
            expiry: cfg.expiry,
            tasks,
        })
    }

    pub fn contacts(&self) -> Vec<Contact> {
        self.peers.contacts(self.expiry)
    }
}

impl Drop for Lan {
    fn drop(&mut self) {
        for t in &self.tasks {
            t.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn nodes_discover_each_other_and_reject_forgeries() {
        // two sockets on loopback beaconing to each other's address
        let a_id = Identity::generate().unwrap();
        let b_id = Identity::generate().unwrap();
        let a_addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
        // bind first to learn ports
        let probe_a = UdpSocket::bind(a_addr).await.unwrap();
        let probe_b = UdpSocket::bind(a_addr).await.unwrap();
        let (pa, pb) = (probe_a.local_addr().unwrap(), probe_b.local_addr().unwrap());
        drop((probe_a, probe_b));
        let fast = Duration::from_millis(50);
        let la = Lan::start(
            a_id.clone(),
            4001,
            LanConfig {
                bind: pa,
                targets: vec![pb],
                interval: fast,
                expiry: Duration::from_secs(5),
            },
        )
        .await
        .unwrap();
        let lb = Lan::start(
            b_id.clone(),
            4002,
            LanConfig {
                bind: pb,
                targets: vec![pa],
                interval: fast,
                expiry: Duration::from_secs(5),
            },
        )
        .await
        .unwrap();
        for _ in 0..40 {
            if !la.contacts().is_empty() && !lb.contacts().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let seen_by_a = la.contacts();
        assert_eq!(seen_by_a.len(), 1);
        assert_eq!(seen_by_a[0].id, b_id.id);
        assert_eq!(seen_by_a[0].addr.port(), 4002);
        assert!(
            lb.contacts()
                .iter()
                .any(|c| c.id == a_id.id && c.addr.port() == 4001)
        );

        // a forged beacon (valid layout, wrong signature) is ignored
        let attacker = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let evil = Identity::generate().unwrap();
        let mut b = Beacon {
            public_key: evil.public_key(),
            quic_port: 9,
            unix_ms: now_ms(),
            signature: vec![0; 64],
        };
        b.signature[0] = 1;
        let mut pkt = MAGIC.to_vec();
        pkt.extend(postcard::to_stdvec(&b).unwrap());
        attacker.send_to(&pkt, pa).await.unwrap();
        attacker.send_to(b"WSLBgarbage", pa).await.unwrap();
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!la.peers.contains(&evil.id));
        assert_eq!(la.contacts().len(), 1);
    }
}
