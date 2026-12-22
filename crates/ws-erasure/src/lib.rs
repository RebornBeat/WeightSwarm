//! Erasure coding for chunk fragments.
//!
//! A chunk is split into `k` data shards and `n - k` parity shards (any `k`
//! of the `n` reconstruct it). Every fragment carries a Merkle proof against
//! a per-chunk commitment root, so a fragment can be verified on receipt —
//! before it can poison a decode — and a storage-proof challenge can be
//! answered and checked without holding the whole chunk.

use reed_solomon_erasure::galois_16::ReedSolomon;
use serde::{Deserialize, Serialize};
use ws_core::ObjectId;

pub const MAX_SHARDS: usize = 65_535;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ErasureError {
    #[error("invalid parameters: {0}")]
    InvalidParams(String),
    #[error("not enough valid fragments: have {have}, need {need}")]
    NotEnough { have: usize, need: usize },
    #[error("fragment {index} failed verification")]
    BadFragment { index: u16 },
    #[error("decoded data does not match the chunk id")]
    DecodeMismatch,
    #[error("reed-solomon error: {0}")]
    Codec(String),
}

pub type Result<T> = std::result::Result<T, ErasureError>;

/// `k` of `n` redundancy parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Params {
    pub k: u16,
    pub n: u16,
}

impl Params {
    pub fn new(k: u16, n: u16) -> Result<Self> {
        if k == 0 || n < k || n as usize > MAX_SHARDS {
            return Err(ErasureError::InvalidParams(format!("k={k}, n={n}")));
        }
        Ok(Params { k, n })
    }
    pub fn parity(&self) -> usize {
        (self.n - self.k) as usize
    }
    /// Storage overhead factor n/k.
    pub fn overhead(&self) -> f64 {
        self.n as f64 / self.k as f64
    }
}

/// Redundancy tiers from the design (illustrative defaults, tunable).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tier {
    A,
    B,
    C,
}

impl Tier {
    pub fn params(self) -> Params {
        match self {
            Tier::A => Params { k: 150, n: 300 },
            Tier::B => Params { k: 150, n: 225 },
            Tier::C => Params { k: 100, n: 120 },
        }
    }
}

/// One erasure-coded piece of a chunk, with its Merkle proof.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fragment {
    pub chunk: ObjectId,
    pub index: u16,
    pub params: Params,
    /// Length of the original chunk in bytes.
    pub chunk_len: u32,
    pub data: Vec<u8>,
    /// Sibling hashes from leaf to root.
    pub proof: Vec<[u8; 32]>,
}

// ───────────────────────────── merkle ─────────────────────────────

fn leaf_hash(chunk: &ObjectId, index: u16, data: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"weightswarm.frag.leaf.v1\0");
    h.update(chunk.as_bytes());
    h.update(&index.to_le_bytes());
    h.update(data);
    *h.finalize().as_bytes()
}

fn node_hash(l: &[u8; 32], r: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"weightswarm.frag.node.v1\0");
    h.update(l);
    h.update(r);
    *h.finalize().as_bytes()
}

/// Builds all tree levels; an odd node is promoted unchanged.
fn build_levels(leaves: Vec<[u8; 32]>) -> Vec<Vec<[u8; 32]>> {
    let mut levels = vec![leaves];
    while levels.last().unwrap().len() > 1 {
        let prev = levels.last().unwrap();
        let next = prev
            .chunks(2)
            .map(|p| {
                if p.len() == 2 {
                    node_hash(&p[0], &p[1])
                } else {
                    p[0]
                }
            })
            .collect();
        levels.push(next);
    }
    levels
}

fn proof_for(levels: &[Vec<[u8; 32]>], mut idx: usize) -> Vec<[u8; 32]> {
    let mut proof = Vec::new();
    for level in &levels[..levels.len() - 1] {
        let sib = idx ^ 1;
        if sib < level.len() {
            proof.push(level[sib]);
        }
        idx /= 2;
    }
    proof
}

/// Recomputes the root from a leaf and its proof. `n` is the leaf count and
/// is needed to know where odd nodes were promoted.
fn root_from_proof(
    mut hash: [u8; 32],
    mut idx: usize,
    n: usize,
    proof: &[[u8; 32]],
) -> Option<[u8; 32]> {
    let mut width = n;
    let mut p = proof.iter();
    while width > 1 {
        let sib = idx ^ 1;
        if sib < width {
            let s = p.next()?;
            hash = if idx.is_multiple_of(2) {
                node_hash(&hash, s)
            } else {
                node_hash(s, &hash)
            };
        }
        idx /= 2;
        width = width.div_ceil(2);
    }
    if p.next().is_some() { None } else { Some(hash) }
}

/// Commitment to the full set of fragments of one chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Commitment {
    pub chunk: ObjectId,
    pub params: Params,
    pub root: ObjectId,
}

impl Fragment {
    /// Verifies the fragment against a commitment (without decoding).
    pub fn verify(&self, c: &Commitment) -> bool {
        if self.chunk != c.chunk || self.params != c.params || self.index >= c.params.n {
            return false;
        }
        let leaf = leaf_hash(&self.chunk, self.index, &self.data);
        root_from_proof(leaf, self.index as usize, c.params.n as usize, &self.proof)
            .is_some_and(|r| &r == c.root.as_bytes())
    }
}

// ───────────────────────────── codec ─────────────────────────────

fn to_symbols(bytes: &[u8]) -> Vec<[u8; 2]> {
    bytes.as_chunks::<2>().0.to_vec()
}

fn from_symbols(symbols: &[[u8; 2]]) -> Vec<u8> {
    symbols.iter().flatten().copied().collect()
}

fn shard_len(chunk_len: usize, k: usize) -> usize {
    let s = chunk_len.div_ceil(k).max(1);
    s + (s & 1) // GF(2^16) symbols are two bytes
}

/// Encodes `data` (whose id is `chunk`) into `params.n` verifiable fragments.
pub fn encode(
    chunk: &ObjectId,
    data: &[u8],
    params: Params,
) -> Result<(Vec<Fragment>, Commitment)> {
    let (k, n) = (params.k as usize, params.n as usize);
    if data.is_empty() {
        return Err(ErasureError::InvalidParams("empty chunk".into()));
    }
    let sl = shard_len(data.len(), k);
    let mut shards: Vec<Vec<u8>> = Vec::with_capacity(n);
    for i in 0..k {
        let mut s = vec![0u8; sl];
        let start = i * (data.len().div_ceil(k));
        if start < data.len() {
            let end = (start + data.len().div_ceil(k)).min(data.len());
            s[..end - start].copy_from_slice(&data[start..end]);
        }
        shards.push(s);
    }
    shards.resize(n, vec![0u8; sl]);
    if n > k {
        let rs = ReedSolomon::new(k, n - k).map_err(|e| ErasureError::Codec(e.to_string()))?;
        let mut symbols: Vec<Vec<[u8; 2]>> = shards.iter().map(|s| to_symbols(s)).collect();
        rs.encode(&mut symbols)
            .map_err(|e| ErasureError::Codec(e.to_string()))?;
        shards = symbols.iter().map(|s| from_symbols(s)).collect();
    }
    let leaves: Vec<[u8; 32]> = shards
        .iter()
        .enumerate()
        .map(|(i, s)| leaf_hash(chunk, i as u16, s))
        .collect();
    let levels = build_levels(leaves);
    let root = ObjectId::from_bytes(levels.last().unwrap()[0]);
    let frags = shards
        .into_iter()
        .enumerate()
        .map(|(i, data_i)| Fragment {
            chunk: *chunk,
            index: i as u16,
            params,
            chunk_len: data.len() as u32,
            data: data_i,
            proof: proof_for(&levels, i),
        })
        .collect();
    Ok((
        frags,
        Commitment {
            chunk: *chunk,
            params,
            root,
        },
    ))
}

/// Reconstructs a chunk from at least `k` fragments. Fragments are checked
/// against `commitment` when given; without one, the decoded bytes are still
/// checked against the chunk id.
pub fn decode(
    chunk: &ObjectId,
    fragments: &[Fragment],
    commitment: Option<&Commitment>,
) -> Result<Vec<u8>> {
    let first = fragments
        .first()
        .ok_or(ErasureError::NotEnough { have: 0, need: 1 })?;
    let params = first.params;
    let (k, n) = (params.k as usize, params.n as usize);
    let chunk_len = first.chunk_len as usize;
    let sl = shard_len(chunk_len, k);

    let mut shards: Vec<Option<Vec<u8>>> = vec![None; n];
    let mut have = 0;
    for f in fragments {
        if f.chunk != *chunk
            || f.params != params
            || f.chunk_len as usize != chunk_len
            || f.index as usize >= n
            || f.data.len() != sl
        {
            continue;
        }
        if let Some(c) = commitment
            && !f.verify(c)
        {
            continue;
        }
        if shards[f.index as usize].is_none() {
            shards[f.index as usize] = Some(f.data.clone());
            have += 1;
        }
    }
    if have < k {
        return Err(ErasureError::NotEnough { have, need: k });
    }
    if shards[..k].iter().any(Option::is_none) {
        let rs = ReedSolomon::new(k, n - k).map_err(|e| ErasureError::Codec(e.to_string()))?;
        let mut symbols: Vec<Option<Vec<[u8; 2]>>> = shards
            .iter()
            .map(|s| s.as_ref().map(|b| to_symbols(b)))
            .collect();
        rs.reconstruct_data(&mut symbols)
            .map_err(|e| ErasureError::Codec(e.to_string()))?;
        shards = symbols
            .iter()
            .map(|s| s.as_ref().map(|v| from_symbols(v)))
            .collect();
    }
    let per = chunk_len.div_ceil(k);
    let mut out = Vec::with_capacity(per * k);
    for s in shards.iter().take(k) {
        let s = s.as_ref().expect("data shards reconstructed");
        out.extend_from_slice(&s[..per.min(s.len())]);
    }
    out.truncate(chunk_len);
    if ObjectId::of(&out) != *chunk {
        return Err(ErasureError::DecodeMismatch);
    }
    Ok(out)
}

/// Deterministically recomputes a single fragment from the whole chunk (used
/// when repairing: any holder of the chunk can regenerate any fragment).
pub fn regenerate(chunk: &ObjectId, data: &[u8], params: Params, index: u16) -> Result<Fragment> {
    let (frags, _) = encode(chunk, data, params)?;
    frags
        .into_iter()
        .nth(index as usize)
        .ok_or_else(|| ErasureError::InvalidParams(format!("index {index} >= n")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_core::format::testing::random_bytes;

    fn setup(len: usize, k: u16, n: u16) -> (ObjectId, Vec<u8>, Vec<Fragment>, Commitment) {
        let data = random_bytes(len, len as u64 + k as u64);
        let id = ObjectId::of(&data);
        let (f, c) = encode(&id, &data, Params::new(k, n).unwrap()).unwrap();
        (id, data, f, c)
    }

    #[test]
    fn roundtrip_from_any_k_subset() {
        let (id, data, frags, c) = setup(100_000, 10, 25);
        assert_eq!(frags.len(), 25);
        // data shards only, parity shards only, and a mixed subset
        for pick in [
            (0..10).collect::<Vec<_>>(),
            (15..25).collect(),
            vec![0, 2, 4, 6, 8, 11, 13, 17, 19, 24],
        ] {
            let subset: Vec<_> = pick.iter().map(|i| frags[*i].clone()).collect();
            assert_eq!(decode(&id, &subset, Some(&c)).unwrap(), data);
            assert_eq!(decode(&id, &subset, None).unwrap(), data);
        }
    }

    #[test]
    fn odd_sizes_and_tiny_chunks() {
        for len in [1usize, 2, 3, 17, 999, 65_537, 262_145] {
            let (id, data, frags, c) = setup(len, 7, 12);
            let subset: Vec<_> = frags[5..12].to_vec();
            assert_eq!(decode(&id, &subset, Some(&c)).unwrap(), data, "len {len}");
        }
    }

    #[test]
    fn paper_tier_parameters_work() {
        // k=100/n=120 (tier C) on a realistically sized chunk
        let (id, data, frags, c) = setup(300_000, 100, 120);
        let mut subset = frags.clone();
        subset.drain(0..20); // lose the first 20 (all data shards among them)
        assert_eq!(subset.len(), 100);
        assert_eq!(decode(&id, &subset, Some(&c)).unwrap(), data);
        assert!((Tier::A.params().overhead() - 2.0).abs() < 1e-9);
    }

    #[test]
    fn too_few_fragments_is_an_error() {
        let (id, _, frags, c) = setup(5000, 8, 12);
        assert_eq!(
            decode(&id, &frags[..7], Some(&c)),
            Err(ErasureError::NotEnough { have: 7, need: 8 })
        );
        assert!(decode(&id, &[], None).is_err());
    }

    #[test]
    fn merkle_proofs_verify_for_every_fragment_and_every_n() {
        for n in [1u16, 2, 3, 5, 8, 13, 31] {
            let k = n.div_ceil(2).max(1);
            let (_, _, frags, c) = setup(4000, k, n);
            for f in &frags {
                assert!(f.verify(&c), "n={n} index={}", f.index);
            }
        }
    }

    #[test]
    fn tampered_fragments_are_rejected_and_skipped() {
        let (id, data, mut frags, c) = setup(50_000, 8, 16);
        frags[3].data[0] ^= 1;
        assert!(!frags[3].verify(&c));
        let mut wrong_index = frags[4].clone();
        wrong_index.index = 5;
        assert!(!wrong_index.verify(&c));
        let mut bad_proof = frags[6].clone();
        bad_proof.proof[0][0] ^= 1;
        assert!(!bad_proof.verify(&c));
        // a decode offered the bad fragments plus enough good ones succeeds
        let mut offered = vec![frags[3].clone(), bad_proof];
        offered.extend(frags[8..16].iter().cloned());
        assert_eq!(decode(&id, &offered, Some(&c)).unwrap(), data);
        // without a commitment the poisoned decode is caught by the chunk id
        let poisoned: Vec<_> = frags[..8].to_vec();
        assert_eq!(
            decode(&id, &poisoned, None),
            Err(ErasureError::DecodeMismatch)
        );
    }

    #[test]
    fn commitment_binds_chunk_and_params() {
        let (_, _, frags, c) = setup(3000, 4, 8);
        let mut other_chunk = c;
        other_chunk.chunk = ObjectId::of(b"other");
        assert!(!frags[0].verify(&other_chunk));
        let mut other_params = c;
        other_params.params = Params::new(4, 9).unwrap();
        assert!(!frags[0].verify(&other_params));
    }

    #[test]
    fn regenerate_matches_original_fragment() {
        let (id, data, frags, c) = setup(40_000, 6, 10);
        let again = regenerate(&id, &data, c.params, 8).unwrap();
        assert_eq!(again, frags[8]);
        assert!(again.verify(&c));
        assert!(regenerate(&id, &data, c.params, 10).is_err());
    }

    #[test]
    fn param_validation() {
        assert!(Params::new(0, 4).is_err());
        assert!(Params::new(5, 4).is_err());
        assert!(Params::new(4, 4).is_ok());
        // n == k: no parity, still decodable from all
        let (id, data, frags, c) = setup(1000, 4, 4);
        assert_eq!(decode(&id, &frags, Some(&c)).unwrap(), data);
    }
}
