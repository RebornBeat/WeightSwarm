//! The manifest: the authoritative, content-addressed description of a model.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::id::ObjectId;

/// Schema 1 mixed the name, origin and time of import into the id, so equal files got different ids. Schema 2 hashes content only.
pub const SCHEMA_VERSION: u32 = 2;
const ROOT_DOMAIN_1: &[u8] = b"weightswarm.manifest.v1\0";
const ROOT_DOMAIN: &[u8] = b"weightswarm.manifest.v2\0";
const CARD_DOMAIN: &[u8] = b"weightswarm.card.v2\0";
const WEIGHTS_DOMAIN: &[u8] = b"weightswarm.weights.v2\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    Safetensors,
    Gguf,
    Opaque,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRef {
    pub id: ObjectId,
    pub len: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEntry {
    /// Relative path using `/` separators.
    pub path: String,
    pub kind: FileKind,
    pub size: u64,
    /// BLAKE3 of the complete file: end-to-end check after reconstruction.
    pub blake3: ObjectId,
    /// Ordered chunks covering `[0, size)`.
    pub chunks: Vec<ChunkRef>,
    /// Format-level metadata (safetensors `__metadata__`, selected GGUF keys).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    /// Index into `Manifest::files`.
    pub file: u32,
    pub offset: u64,
    pub len: u64,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Quantisation scheme when the dtype is a quantised block format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Architecture {
    pub family: Option<String>,
    #[serde(default)]
    pub parameters: BTreeMap<String, String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    /// Re-encoding of the referenced model (e.g. a quantisation).
    Variant,
    /// Fine-tune or adapter relative to the referenced base.
    Derived,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaseRef {
    pub manifest: ObjectId,
    pub relation: Relation,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    pub source: Option<String>,
    pub tool: String,
    pub created_unix: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: u32,
    pub name: String,
    pub revision: String,
    pub license: Option<String>,
    pub architecture: Architecture,
    pub base: Option<BaseRef>,
    pub files: Vec<FileEntry>,
    pub tensors: Vec<TensorEntry>,
    pub provenance: Provenance,
}

impl Manifest {
    /// Canonical serialisation of what the id covers: everything read from the files, and nothing said about them. Field
    /// order is fixed and all maps are `BTreeMap`s, so this is deterministic.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        #[derive(Serialize)]
        struct Content<'a> {
            schema: u32,
            architecture: &'a Architecture,
            files: &'a [FileEntry],
            tensors: &'a [TensorEntry],
        }
        Ok(serde_json::to_vec(&Content {
            schema: self.schema,
            architecture: &self.architecture,
            files: &self.files,
            tensors: &self.tensors,
        })?)
    }

    /// The package's identity: the same files give the same id, whoever imports them, whenever, from wherever.
    pub fn root_id(&self) -> Result<ObjectId> {
        let mut h = blake3::Hasher::new();
        h.update(ROOT_DOMAIN);
        h.update(&self.canonical_bytes()?);
        Ok(h.finalize().into())
    }

    /// The id this manifest had under schema 1.
    pub fn legacy_root_id(&self) -> Result<ObjectId> {
        let mut h = blake3::Hasher::new();
        h.update(ROOT_DOMAIN_1);
        h.update(&serde_json::to_vec(self)?);
        Ok(h.finalize().into())
    }

    /// Digest of what is *said* about the package: name, revision, licence, base and origin. Signatures cover it together with
    /// the id, so nobody can pass on a signed package under another name or licence.
    pub fn card_digest(&self) -> Result<ObjectId> {
        let card = (
            &self.name,
            &self.revision,
            &self.license,
            &self.base,
            &self.provenance,
        );
        let mut h = blake3::Hasher::new();
        h.update(CARD_DOMAIN);
        h.update(&serde_json::to_vec(&card)?);
        Ok(h.finalize().into())
    }

    /// The identity of the weights alone: the same tensors give the same id however they are ordered or split over files.
    /// `None` for packages without tensors.
    pub fn weights_id(&self) -> Result<Option<ObjectId>> {
        if self.tensors.is_empty() {
            return Ok(None);
        }
        let mut lines = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let Some(f) = self.files.get(t.file as usize) else {
                return Err(Error::InvalidManifest("tensor without a file".into()));
            };
            // chunks are cut anew at every tensor, so a tensor's chunk list depends on its content alone
            let (mut at, mut content) = (0u64, blake3::Hasher::new());
            for c in &f.chunks {
                if at >= t.offset && at + u64::from(c.len) <= t.offset + t.len {
                    content.update(c.id.as_bytes());
                }
                at += u64::from(c.len);
            }
            let content = ObjectId::from(content.finalize());
            lines.push(serde_json::to_vec(&(
                &t.name, &t.dtype, &t.shape, &t.quant, t.len, content,
            ))?);
        }
        lines.sort_unstable();
        let mut h = blake3::Hasher::new();
        h.update(WEIGHTS_DOMAIN);
        for l in &lines {
            h.update(&(l.len() as u64).to_le_bytes());
            h.update(l);
        }
        Ok(Some(h.finalize().into()))
    }

    pub fn total_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    pub fn chunk_ids(&self) -> impl Iterator<Item = &ChunkRef> {
        self.files.iter().flat_map(|f| f.chunks.iter())
    }

    /// What the package takes on disk: chunks that occur more than once are stored once.
    pub fn unique_bytes(&self) -> u64 {
        let mut seen = std::collections::HashSet::new();
        self.chunk_ids()
            .filter(|c| seen.insert(c.id))
            .map(|c| u64::from(c.len))
            .sum()
    }

    pub fn unique_chunk_ids(&self) -> HashSet<ObjectId> {
        self.chunk_ids().map(|c| c.id).collect()
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorEntry> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn file_index(&self, path: &str) -> Option<usize> {
        self.files.iter().position(|f| f.path == path)
    }

    /// Structural validation. Run on every manifest received from outside.
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::InvalidManifest(m));
        if self.schema != SCHEMA_VERSION {
            return bad(format!("unsupported schema version {}", self.schema));
        }
        if self.name.is_empty() || self.revision.is_empty() {
            return bad("name and revision must be non-empty".into());
        }
        let mut seen = HashSet::new();
        for (i, f) in self.files.iter().enumerate() {
            validate_rel_path(&f.path)?;
            if !seen.insert(f.path.as_str()) {
                return bad(format!("duplicate file path '{}'", f.path));
            }
            let mut sum = 0u64;
            for c in &f.chunks {
                if c.len == 0 || c.len as usize > crate::chunker::MAX_CHUNK {
                    return bad(format!("file {i} has chunk of illegal length {}", c.len));
                }
                sum += c.len as u64;
            }
            if sum != f.size {
                return bad(format!(
                    "file '{}' chunk lengths sum to {sum}, size is {}",
                    f.path, f.size
                ));
            }
        }
        let mut names = HashSet::new();
        for t in &self.tensors {
            if !names.insert(t.name.as_str()) {
                return bad(format!("duplicate tensor '{}'", t.name));
            }
            let Some(f) = self.files.get(t.file as usize) else {
                return bad(format!(
                    "tensor '{}' references missing file {}",
                    t.name, t.file
                ));
            };
            match t.offset.checked_add(t.len) {
                Some(end) if end <= f.size => {}
                _ => return bad(format!("tensor '{}' exceeds its file", t.name)),
            }
        }
        Ok(())
    }
}

/// Rejects absolute paths, `..`, empty components, backslashes and NULs so a
/// hostile manifest cannot escape the export directory.
pub fn validate_rel_path(p: &str) -> Result<()> {
    let bad = |why: &str| {
        Err(Error::InvalidManifest(format!(
            "illegal file path '{p}': {why}"
        )))
    };
    if p.is_empty() {
        return bad("empty");
    }
    if p.contains('\\') || p.contains('\0') || p.starts_with('/') {
        return bad("must be a relative '/'-separated path");
    }
    for comp in p.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            return bad("contains an empty, '.' or '..' component");
        }
        if comp.len() >= 2 && comp.as_bytes()[1] == b':' && comp.as_bytes()[0].is_ascii_alphabetic()
        {
            return bad("drive-like component");
        }
    }
    Ok(())
}

/// A contiguous piece of one chunk covering part of a requested byte range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkSpan {
    pub chunk_index: usize,
    pub id: ObjectId,
    pub chunk_len: u32,
    /// Absolute offset of the chunk within its file.
    pub chunk_start: u64,
    /// First wanted byte inside the chunk.
    pub skip: u32,
    /// Number of wanted bytes inside the chunk.
    pub take: u32,
}

/// Precomputed chunk start offsets for fast range → chunk resolution.
#[derive(Clone, Debug)]
pub struct ManifestIndex {
    starts: Vec<Vec<u64>>,
}

impl ManifestIndex {
    pub fn new(m: &Manifest) -> Self {
        let starts = m
            .files
            .iter()
            .map(|f| {
                let mut acc = 0u64;
                f.chunks
                    .iter()
                    .map(|c| {
                        let s = acc;
                        acc += c.len as u64;
                        s
                    })
                    .collect()
            })
            .collect();
        ManifestIndex { starts }
    }

    pub fn spans(
        &self,
        m: &Manifest,
        file: usize,
        offset: u64,
        len: u64,
    ) -> Result<Vec<ChunkSpan>> {
        let f = m
            .files
            .get(file)
            .ok_or_else(|| Error::OutOfRange(format!("file index {file}")))?;
        let end = offset
            .checked_add(len)
            .filter(|e| *e <= f.size)
            .ok_or_else(|| {
                Error::OutOfRange(format!(
                    "{}..+{} in '{}' (size {})",
                    offset, len, f.path, f.size
                ))
            })?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let starts = &self.starts[file];
        let first = starts.partition_point(|&s| s <= offset) - 1;
        let mut out = Vec::new();
        for (idx, (&cs, &c)) in starts.iter().zip(f.chunks.iter()).enumerate().skip(first) {
            if cs >= end {
                break;
            }
            let lo = offset.max(cs);
            let hi = end.min(cs + c.len as u64);
            out.push(ChunkSpan {
                chunk_index: idx,
                id: c.id,
                chunk_len: c.len,
                chunk_start: cs,
                skip: (lo - cs) as u32,
                take: (hi - lo) as u32,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn sample() -> Manifest {
        let c = |b: u8, len: u32| ChunkRef {
            id: ObjectId::of(&[b]),
            len,
        };
        Manifest {
            schema: SCHEMA_VERSION,
            name: "demo".into(),
            revision: "r1".into(),
            license: Some("apache-2.0".into()),
            architecture: Architecture::default(),
            base: None,
            files: vec![FileEntry {
                path: "model.safetensors".into(),
                kind: FileKind::Safetensors,
                size: 300,
                blake3: ObjectId::of(b"file"),
                chunks: vec![c(1, 100), c(2, 100), c(3, 100)],
                metadata: BTreeMap::new(),
            }],
            tensors: vec![TensorEntry {
                name: "w".into(),
                file: 0,
                offset: 50,
                len: 200,
                dtype: "F16".into(),
                shape: vec![100],
                quant: None,
            }],
            provenance: Provenance {
                source: None,
                tool: "test".into(),
                created_unix: 1,
            },
        }
    }

    #[test]
    fn root_id_is_stable_and_sensitive() {
        let m = sample();
        assert_eq!(m.root_id().unwrap(), m.clone().root_id().unwrap());
        let mut m2 = m.clone();
        m2.revision = "r2".into();
        m2.provenance.created_unix = 99;
        m2.license = Some("x".into());
        // what is said about the files is not part of the id, but signatures cover it
        assert_eq!(m.root_id().unwrap(), m2.root_id().unwrap());
        assert_ne!(m.card_digest().unwrap(), m2.card_digest().unwrap());
        m2.tensors[0].dtype = "BF16".into();
        assert_ne!(m.root_id().unwrap(), m2.root_id().unwrap());
    }

    #[test]
    fn validate_catches_errors() {
        assert!(sample().validate().is_ok());
        let mut m = sample();
        m.files[0].size = 299;
        assert!(m.validate().is_err());
        let mut m = sample();
        m.tensors[0].len = 1000;
        assert!(m.validate().is_err());
        let mut m = sample();
        m.files[0].path = "../evil".into();
        assert!(m.validate().is_err());
        let mut m = sample();
        m.tensors.push(m.tensors[0].clone());
        assert!(m.validate().is_err());
    }

    #[test]
    fn path_validation() {
        for ok in ["a", "a/b.bin", "dir/sub/file.gguf"] {
            assert!(validate_rel_path(ok).is_ok(), "{ok}");
        }
        for bad in ["", "/abs", "a//b", "a/../b", "./a", "a\\b", "C:/x", "a/\0"] {
            assert!(validate_rel_path(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn spans_cover_ranges_exactly() {
        let m = sample();
        let idx = ManifestIndex::new(&m);
        let spans = idx.spans(&m, 0, 50, 200).unwrap();
        assert_eq!(spans.len(), 3);
        assert_eq!((spans[0].skip, spans[0].take), (50, 50));
        assert_eq!((spans[1].skip, spans[1].take), (0, 100));
        assert_eq!((spans[2].skip, spans[2].take), (0, 50));
        assert_eq!(spans.iter().map(|s| s.take as u64).sum::<u64>(), 200);
        // exactly on a boundary
        let spans = idx.spans(&m, 0, 100, 100).unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].chunk_index, 1);
        assert!(idx.spans(&m, 0, 0, 0).unwrap().is_empty());
        assert!(idx.spans(&m, 0, 250, 51).is_err());
        assert!(idx.spans(&m, 1, 0, 1).is_err());
    }
}
