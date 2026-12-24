//! Availability auditing, proof-of-storage challenges and repair.

use std::collections::BTreeSet;

use ws_core::{Error, ObjectId, Result};
use ws_erasure::Commitment;
use ws_net::dht::{LookupOptions, now_unix};
use ws_net::{Contact, ProviderKind, Request, Response};

use crate::placement::{Candidate, assign_fragments};
use crate::swarm::Swarm;

/// How many distinct fragment indexes are currently provided, against what
/// the plan requires.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkHealth {
    pub chunk: ObjectId,
    pub k: usize,
    pub n: usize,
    pub live: BTreeSet<u16>,
    pub whole_providers: usize,
}

impl ChunkHealth {
    /// Live fragments beyond what reconstruction needs (may be negative).
    pub fn margin(&self) -> i64 {
        self.live.len() as i64 - self.k as i64
    }
    pub fn missing(&self) -> Vec<u16> {
        (0..self.n as u16)
            .filter(|i| !self.live.contains(i))
            .collect()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RepairReport {
    pub audited: usize,
    pub healthy: usize,
    pub repaired_chunks: usize,
    pub fragments_placed: usize,
    pub unrecoverable: Vec<ObjectId>,
}

impl Swarm {
    pub async fn audit_chunk(&self, chunk: &ObjectId) -> Result<ChunkHealth> {
        let c = self
            .commitments
            .get(chunk)
            .ok_or_else(|| Error::NotFound(format!("no trusted plan covers chunk {chunk}")))?;
        let recs = self
            .dht
            .find_providers(&self.node, chunk, &LookupOptions { paths: 2 })
            .await;
        let mut live = BTreeSet::new();
        let mut whole = 0;
        let now = now_unix();
        // Provider records outlive their nodes until the TTL lapses, so only
        // count providers that answer right now.
        let candidates: Vec<_> = recs
            .iter()
            .filter(|r| r.expires_unix > now && r.node != self.node.id())
            .collect();
        let alive: std::collections::HashSet<ws_net::NodeId> =
            futures::future::join_all(candidates.iter().map(|r| async move {
                let c = Contact {
                    id: r.node,
                    addr: r.addr,
                };
                matches!(
                    self.node.request(&c, &Request::Ping { nonce: 1 }).await,
                    Ok(Response::Pong { .. })
                )
                .then_some(r.node)
            }))
            .await
            .into_iter()
            .flatten()
            .collect();
        for r in candidates.into_iter().filter(|r| alive.contains(&r.node)) {
            match &r.kind {
                ProviderKind::Whole => whole += 1,
                ProviderKind::Fragments(idx) => {
                    live.extend(idx.iter().copied().filter(|i| *i < c.params.n))
                }
            }
        }
        // our own fragments count too
        live.extend(self.frags.indexes(chunk)?);
        Ok(ChunkHealth {
            chunk: *chunk,
            k: c.params.k as usize,
            n: c.params.n as usize,
            live,
            whole_providers: whole,
        })
    }

    /// Proof-of-storage: asks `holder` for fragment `index` and checks the
    /// answer against the plan's commitment. The result feeds the ledger.
    pub async fn challenge(&self, holder: &Contact, commitment: &Commitment, index: u16) -> bool {
        let nonce: [u8; 16] = rand_nonce();
        let ok = match self
            .node
            .request(
                holder,
                &Request::Challenge {
                    chunk: commitment.chunk,
                    index,
                    nonce,
                },
            )
            .await
        {
            Ok(Response::Proof {
                fragment,
                nonce: echoed,
            }) => echoed == nonce && fragment.index == index && fragment.verify(commitment),
            _ => false,
        };
        self.ledger.record_challenge(holder.id, ok, now_unix());
        ok
    }

    /// Audits a random provider of `chunk` (one fragment it claims). Returns
    /// `None` when there is nobody to challenge.
    pub async fn challenge_a_provider(&self, chunk: &ObjectId) -> Option<(Contact, bool)> {
        let c = self.commitments.get(chunk)?;
        let recs = self
            .dht
            .find_providers(&self.node, chunk, &LookupOptions::default())
            .await;
        let pick = recs.iter().find(|r| {
            r.node != self.node.id()
                && matches!(&r.kind, ProviderKind::Fragments(i) if !i.is_empty())
        })?;
        let ProviderKind::Fragments(idx) = &pick.kind else {
            return None;
        };
        let index = idx[(rand_nonce()[0] as usize) % idx.len()];
        let contact = Contact {
            id: pick.node,
            addr: pick.addr,
        };
        Some((contact, self.challenge(&contact, &c, index).await))
    }

    /// Rebuilds missing fragments of `chunk` and places them. Needs `k`
    /// fragments (or a whole copy) reachable to reconstruct from.
    pub async fn repair_chunk(&self, chunk: &ObjectId, target_margin: i64) -> Result<usize> {
        let health = self.audit_chunk(chunk).await?;
        if health.margin() >= target_margin {
            return Ok(0);
        }
        let commitment = self
            .commitments
            .get(chunk)
            .expect("audited chunk has a commitment");
        let data = self
            .fetch_chunk_bytes(chunk)
            .await?
            .ok_or(Error::Unavailable(*chunk))?;
        let (frags, c) = ws_erasure::encode(chunk, &data, commitment.params)
            .map_err(|e| Error::Store(e.to_string()))?;
        if c.root != commitment.root {
            return Err(Error::Integrity {
                id: *chunk,
                reason: "re-encoded fragments do not match the plan commitment".into(),
            });
        }
        let candidates = self.neighbourhood(chunk).await;
        let assignment = assign_fragments(
            chunk,
            commitment.params,
            &candidates,
            1,
            (commitment.params.k as usize).saturating_sub(1),
        );
        let mut placed = 0;
        for i in health.missing() {
            for h in &assignment[i as usize] {
                if self.place_fragment(h, &frags[i as usize]).await {
                    placed += 1;
                }
            }
        }
        Ok(placed)
    }

    pub async fn repair(&self, chunks: &[ObjectId], target_margin: i64) -> RepairReport {
        let mut rep = RepairReport::default();
        for chunk in chunks {
            let Ok(health) = self.audit_chunk(chunk).await else {
                continue;
            };
            rep.audited += 1;
            if health.margin() >= target_margin {
                rep.healthy += 1;
                continue;
            }
            match self.repair_chunk(chunk, target_margin).await {
                Ok(n) if n > 0 => {
                    rep.repaired_chunks += 1;
                    rep.fragments_placed += n;
                }
                Ok(_) => {}
                Err(_) => rep.unrecoverable.push(*chunk),
            }
        }
        rep
    }

    /// Whether a node answers, asked at most every ten seconds.
    async fn answers(&self, id: ws_net::NodeId) -> bool {
        if id == self.node.id() {
            return true;
        }
        let seen = |m: &std::collections::HashMap<ws_net::NodeId, (std::time::Instant, bool)>| {
            m.get(&id)
                .filter(|(at, _)| at.elapsed() < std::time::Duration::from_secs(10))
                .map(|(_, up)| *up)
        };
        if let Some(up) = seen(&self.reachable.lock().unwrap_or_else(|p| p.into_inner())) {
            return up;
        }
        let up = match self.contact_of(&id) {
            Some(c) => matches!(
                self.node.request(&c, &Request::Ping { nonce: 2 }).await,
                Ok(Response::Pong { .. })
            ),
            None => false,
        };
        let mut m = self.reachable.lock().unwrap_or_else(|p| p.into_inner());
        if m.len() > 4096 {
            m.clear();
        }
        m.insert(id, (std::time::Instant::now(), up));
        up
    }

    pub(crate) async fn neighbourhood(&self, chunk: &ObjectId) -> Vec<Candidate> {
        let mut c: Vec<Candidate> = self
            .dht
            .lookup_nodes(&self.node, *chunk.as_bytes(), &LookupOptions { paths: 1 })
            .await
            .into_iter()
            .map(|c| Candidate {
                id: c.id,
                weight: 1.0,
            })
            .collect();
        // others may still list a node that has gone; what is assigned to it would be lost
        let up = futures::future::join_all(c.iter().map(|x| self.answers(x.id))).await;
        let mut up = up.into_iter();
        c.retain(|_| up.next() == Some(true));
        if !c.iter().any(|x| x.id == self.node.id()) {
            c.push(Candidate {
                id: self.node.id(),
                weight: 1.0,
            });
        }
        c
    }
}

fn rand_nonce() -> [u8; 16] {
    use rand_core::{OsRng, RngCore};
    let mut n = [0u8; 16];
    OsRng.fill_bytes(&mut n);
    n
}
