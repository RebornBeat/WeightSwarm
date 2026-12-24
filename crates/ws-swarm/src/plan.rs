//! Erasure plans: signed per-chunk fragment commitments published alongside
//! a manifest. They are the trust root for fragment verification — a peer
//! accepts, serves and audits fragments only against a plan signed by a
//! trusted key.

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};
use ws_core::signing::{Keypair, PublicKey, SignatureEntry, sign_digest, valid_signers_of};
use ws_core::{Error, Manifest, ObjectId, Result};
use ws_erasure::{Commitment, Fragment, Params};

const PLAN_DOMAIN: &[u8] = b"weightswarm.plan.v1\0";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanEntry {
    pub chunk: ObjectId,
    pub root: ObjectId,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErasurePlan {
    pub manifest: ObjectId,
    pub params: Params,
    /// Sorted by chunk id.
    pub entries: Vec<PlanEntry>,
    pub created_unix: u64,
}

impl ErasurePlan {
    pub fn digest(&self) -> Result<ObjectId> {
        let bytes = serde_json::to_vec(self)?;
        let mut h = blake3::Hasher::new();
        h.update(PLAN_DOMAIN);
        h.update(&bytes);
        Ok(h.finalize().into())
    }

    pub fn commitment(&self, chunk: &ObjectId) -> Option<Commitment> {
        let i = self.entries.binary_search_by(|e| e.chunk.cmp(chunk)).ok()?;
        Some(Commitment {
            chunk: *chunk,
            params: self.params,
            root: self.entries[i].root,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedPlan {
    pub plan: ErasurePlan,
    #[serde(default)]
    pub signatures: Vec<SignatureEntry>,
}

/// Which signers a node accepts for plans.
#[derive(Clone, Debug)]
pub enum TrustPolicy {
    /// At least `threshold` distinct signatures from `keys`.
    Keys {
        keys: Vec<PublicKey>,
        threshold: usize,
    },
    /// Accept any validly *structured* plan. For closed test swarms only.
    Anyone,
}

impl TrustPolicy {
    pub fn single(key: PublicKey) -> Self {
        TrustPolicy::Keys {
            keys: vec![key],
            threshold: 1,
        }
    }
}

impl SignedPlan {
    pub fn unsigned(plan: ErasurePlan) -> Self {
        SignedPlan {
            plan,
            signatures: Vec::new(),
        }
    }

    pub fn sign(&mut self, key: &Keypair) -> Result<()> {
        let entry = sign_digest(key, PLAN_DOMAIN, &self.plan.digest()?);
        self.signatures.retain(|s| s.key != entry.key);
        self.signatures.push(entry);
        Ok(())
    }

    pub fn valid_signers(&self) -> Result<BTreeSet<PublicKey>> {
        Ok(valid_signers_of(
            PLAN_DOMAIN,
            &self.plan.digest()?,
            &self.signatures,
        ))
    }

    pub fn check(&self, policy: &TrustPolicy) -> Result<()> {
        if self
            .plan
            .entries
            .windows(2)
            .any(|w| w[0].chunk >= w[1].chunk)
        {
            return Err(Error::InvalidManifest(
                "plan entries are not strictly sorted".into(),
            ));
        }
        match policy {
            TrustPolicy::Anyone => Ok(()),
            TrustPolicy::Keys { keys, threshold } => {
                let good = self
                    .valid_signers()?
                    .into_iter()
                    .filter(|k| keys.contains(k))
                    .count();
                if *threshold == 0 || good < *threshold {
                    Err(Error::Signature(format!(
                        "plan has {good} trusted signature(s), {} required",
                        (*threshold).max(1)
                    )))
                } else {
                    Ok(())
                }
            }
        }
    }
}

fn erasure_err(e: ws_erasure::ErasureError) -> Error {
    Error::Store(format!("erasure: {e}"))
}

/// Encodes every unique chunk of `manifest` in parallel. `read_chunk`
/// supplies chunk bytes; `on_fragments` receives each chunk's fragments (on
/// the calling thread, so it may do I/O freely). Returns the plan.
pub fn build_plan(
    manifest: &Manifest,
    params: Params,
    created_unix: u64,
    read_chunk: &(dyn Fn(&ObjectId) -> Result<Vec<u8>> + Sync),
    mut on_fragments: impl FnMut(&ObjectId, Vec<Fragment>) -> Result<()>,
) -> Result<ErasurePlan> {
    let ids: Vec<ObjectId> = {
        let mut v: Vec<_> = manifest.unique_chunk_ids().into_iter().collect();
        v.sort();
        v
    };
    let next = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .min(16);
    let (tx, rx) =
        std::sync::mpsc::sync_channel::<Result<(ObjectId, ObjectId, Vec<Fragment>)>>(workers * 2);
    let failed = std::sync::atomic::AtomicBool::new(false);
    let mut entries = Vec::with_capacity(ids.len());
    let mut result: Result<()> = Ok(());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let tx = tx.clone();
            let (next, failed, ids) = (&next, &failed, &ids);
            scope.spawn(move || {
                loop {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(id) = ids.get(i) else { return };
                    let out = read_chunk(id).and_then(|data| {
                        if ObjectId::of(&data) != *id {
                            return Err(Error::Integrity {
                                id: *id,
                                reason: "source chunk does not match its id".into(),
                            });
                        }
                        let (frags, c) =
                            ws_erasure::encode(id, &data, params).map_err(erasure_err)?;
                        Ok((*id, c.root, frags))
                    });
                    if tx.send(out).is_err() {
                        return;
                    }
                }
            });
        }
        drop(tx);
        for msg in rx {
            match msg {
                Ok((id, root, frags)) => {
                    if let Err(e) = on_fragments(&id, frags) {
                        failed.store(true, Ordering::Relaxed);
                        result = Err(e);
                        break;
                    }
                    entries.push(PlanEntry { chunk: id, root });
                }
                Err(e) => {
                    failed.store(true, Ordering::Relaxed);
                    result = Err(e);
                    break;
                }
            }
        }
    });
    result?;
    entries.sort_by_key(|e| e.chunk);
    Ok(ErasurePlan {
        manifest: manifest.root_id()?,
        params,
        entries,
        created_unix,
    })
}

/// Chunk → commitment lookup over every trusted plan this node knows.
#[derive(Default)]
pub struct CommitmentBook {
    inner: Mutex<std::collections::HashMap<ObjectId, Commitment>>,
}

impl CommitmentBook {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&self, plan: &SignedPlan, policy: &TrustPolicy) -> Result<usize> {
        plan.check(policy)?;
        let mut m = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        for e in &plan.plan.entries {
            m.insert(
                e.chunk,
                Commitment {
                    chunk: e.chunk,
                    params: plan.plan.params,
                    root: e.root,
                },
            );
        }
        Ok(plan.plan.entries.len())
    }

    pub fn get(&self, chunk: &ObjectId) -> Option<Commitment> {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(chunk)
            .copied()
    }

    /// Every chunk with a commitment, in a stable order.
    pub fn chunks(&self) -> Vec<ObjectId> {
        let mut v: Vec<ObjectId> = self
            .inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .keys()
            .copied()
            .collect();
        v.sort();
        v
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_core::builder::{ImportOptions, NullSink, import_path};
    use ws_core::format::testing::random_bytes;

    fn manifest_with_chunks() -> (tempfile::TempDir, Manifest) {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("w.bin"), random_bytes(1_500_000, 3)).unwrap();
        let opts = ImportOptions {
            name: "p".into(),
            revision: "1".into(),
            license: None,
            source: None,
            created_unix: 1,
            base: None,
        };
        let m = import_path(d.path(), &opts, &mut NullSink)
            .unwrap()
            .manifest;
        (d, m)
    }

    #[test]
    fn build_sign_check_roundtrip() {
        let (dir, m) = manifest_with_chunks();
        let file = std::fs::read(dir.path().join("w.bin")).unwrap();
        let mut offsets = std::collections::HashMap::new();
        let mut o = 0usize;
        for c in &m.files[0].chunks {
            offsets.insert(c.id, (o, c.len as usize));
            o += c.len as usize;
        }
        let read = |id: &ObjectId| -> Result<Vec<u8>> {
            let (o, l) = offsets[id];
            Ok(file[o..o + l].to_vec())
        };
        let params = Params::new(4, 7).unwrap();
        let mut seen = 0;
        let plan = build_plan(&m, params, 9, &read, |id, frags| {
            assert_eq!(frags.len(), 7);
            assert!(frags.iter().all(|f| f.chunk == *id));
            seen += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, m.unique_chunk_ids().len());
        assert_eq!(plan.entries.len(), seen);
        assert!(plan.entries.windows(2).all(|w| w[0].chunk < w[1].chunk));

        let k = Keypair::generate();
        let mut sp = SignedPlan::unsigned(plan.clone());
        assert!(sp.check(&TrustPolicy::single(k.public())).is_err());
        sp.sign(&k).unwrap();
        assert!(sp.check(&TrustPolicy::single(k.public())).is_ok());
        assert!(
            sp.check(&TrustPolicy::single(Keypair::generate().public()))
                .is_err()
        );
        assert!(sp.check(&TrustPolicy::Anyone).is_ok());
        let mut tampered = sp.clone();
        tampered.plan.entries[0].root = ObjectId::of(b"evil");
        assert!(tampered.check(&TrustPolicy::single(k.public())).is_err());

        let book = CommitmentBook::new();
        assert_eq!(
            book.add(&sp, &TrustPolicy::single(k.public())).unwrap(),
            seen
        );
        let first = plan.entries[0].chunk;
        assert_eq!(book.get(&first).unwrap().root, plan.entries[0].root);
        assert!(
            book.add(&tampered, &TrustPolicy::single(k.public()))
                .is_err()
        );
        assert_eq!(plan.commitment(&first), book.get(&first));
    }

    #[test]
    fn build_aborts_on_corrupt_source_and_callback_errors() {
        let (_d, m) = manifest_with_chunks();
        let params = Params::new(2, 3).unwrap();
        let bad = |_: &ObjectId| -> Result<Vec<u8>> { Ok(vec![1, 2, 3]) };
        assert!(matches!(
            build_plan(&m, params, 0, &bad, |_, _| Ok(())),
            Err(Error::Integrity { .. })
        ));
        let missing = |id: &ObjectId| -> Result<Vec<u8>> { Err(Error::Unavailable(*id)) };
        assert!(build_plan(&m, params, 0, &missing, |_, _| Ok(())).is_err());
    }
}
