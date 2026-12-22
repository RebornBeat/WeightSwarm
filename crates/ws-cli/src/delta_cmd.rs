//! `delta`: ship a fine-tune as a compressed difference from its base.
//!
//! File: `"WSDP1\n" | header_len u64 | header JSON | blobs`. Float tensors
//! present in both models become XOR deltas; new or reshaped tensors and the
//! non-tensor bytes (headers, padding, config files) are stored compressed.
//! Applying a delta reproduces the target's files bit for bit, checked
//! against the manifest's end-to-end hashes.

use std::path::Path;

use serde::{Deserialize, Serialize};
use ws_compress::{
    Dtype, compress_tensor, decompress_tensor_limited, delta_apply_limited, delta_compress,
};
use ws_core::signing::Envelope;
use ws_core::{Error, ObjectId, Result};
use ws_provider::{Lane, ReadOptions, WeightProvider};

const MAGIC: &[u8; 6] = b"WSDP1\n";

/// Lifts a compression error into the store's error type.
fn cz<T>(r: ws_compress::Result<T>) -> Result<T> {
    r.map_err(|e| Error::Store(format!("compression: {e}")))
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Piece {
    /// XOR delta against the base tensor `name`.
    Delta {
        name: String,
        dtype: String,
        offset: u64,
        len: u64,
        blob: (u64, u64),
    },
    /// A tensor stored on its own.
    Full {
        dtype: String,
        offset: u64,
        len: u64,
        blob: (u64, u64),
    },
    /// Bytes between tensors (headers, padding) or an opaque file.
    Raw {
        offset: u64,
        len: u64,
        blob: (u64, u64),
    },
}

#[derive(Serialize, Deserialize)]
struct FileRecipe {
    path: String,
    pieces: Vec<Piece>,
}

#[derive(Serialize, Deserialize)]
struct Header {
    base: ObjectId,
    target: Envelope,
    files: Vec<FileRecipe>,
}

pub struct Created {
    pub delta_bytes: u64,
    pub target_bytes: u64,
    pub delta_tensors: usize,
    pub full_tensors: usize,
}

pub async fn create(
    base: &WeightProvider,
    base_root: &ObjectId,
    target: &WeightProvider,
    target_env: &Envelope,
    out: &Path,
) -> Result<Created> {
    let tm = &target_env.manifest;
    let mut blobs: Vec<u8> = Vec::new();
    let mut store = |data: &[u8]| -> (u64, u64) {
        let r = (blobs.len() as u64, data.len() as u64);
        blobs.extend_from_slice(data);
        r
    };
    let (mut delta_tensors, mut full_tensors) = (0, 0);
    let mut files = Vec::new();
    for (fi, f) in tm.files.iter().enumerate() {
        let mut tensors: Vec<_> = tm
            .tensors
            .iter()
            .filter(|t| t.file as usize == fi)
            .collect();
        tensors.sort_by_key(|t| t.offset);
        let mut pieces = Vec::new();
        let mut cursor = 0u64;
        let gap = |from: u64,
                   to: u64,
                   pieces: &mut Vec<Piece>,
                   store: &mut dyn FnMut(&[u8]) -> (u64, u64),
                   raw: Vec<u8>|
         -> Result<()> {
            if to > from {
                let c = cz(compress_tensor(Dtype::Bytes, &raw))?;
                let b = if c.len() < raw.len() { c } else { raw };
                pieces.push(Piece::Raw {
                    offset: from,
                    len: to - from,
                    blob: store(&b),
                });
            }
            Ok(())
        };
        for t in tensors {
            if t.offset > cursor {
                let raw = target
                    .read_range(
                        &f.path,
                        cursor,
                        t.offset - cursor,
                        ReadOptions::lane(Lane::Background),
                    )
                    .await?
                    .to_bytes()
                    .to_vec();
                gap(cursor, t.offset, &mut pieces, &mut store, raw)?;
            }
            let data = target
                .read_tensor(&t.name, ReadOptions::lane(Lane::Background))
                .await?
                .data
                .to_bytes()
                .to_vec();
            let dtype = Dtype::parse(&t.dtype);
            let full = cz(compress_tensor(dtype, &data))?;
            // is there a same-shaped tensor in the base to diff against?
            let delta = match base.tensor_info(&t.name) {
                Ok(bt)
                    if bt.dtype == t.dtype
                        && bt.len == t.len
                        && bt.shape == t.shape
                        && dtype != Dtype::Bytes =>
                {
                    let b = base
                        .read_tensor(&t.name, ReadOptions::lane(Lane::Background))
                        .await?
                        .data
                        .to_bytes();
                    Some(cz(delta_compress(dtype, &b, &data))?)
                }
                _ => None,
            };
            match delta {
                Some(d) if d.len() < full.len() => {
                    delta_tensors += 1;
                    pieces.push(Piece::Delta {
                        name: t.name.clone(),
                        dtype: t.dtype.clone(),
                        offset: t.offset,
                        len: t.len,
                        blob: store(&d),
                    });
                }
                _ => {
                    full_tensors += 1;
                    let b = if full.len() < data.len() {
                        full
                    } else {
                        compress_tensor(Dtype::Bytes, &data)
                            .ok()
                            .filter(|c| c.len() < data.len())
                            .unwrap_or(data.clone())
                    };
                    // a raw (uncompressed) blob is recognisable by length
                    pieces.push(Piece::Full {
                        dtype: t.dtype.clone(),
                        offset: t.offset,
                        len: t.len,
                        blob: store(&b),
                    });
                }
            }
            cursor = t.offset + t.len;
        }
        if cursor < f.size {
            let raw = target
                .read_range(
                    &f.path,
                    cursor,
                    f.size - cursor,
                    ReadOptions::lane(Lane::Background),
                )
                .await?
                .to_bytes()
                .to_vec();
            gap(cursor, f.size, &mut pieces, &mut store, raw)?;
        }
        files.push(FileRecipe {
            path: f.path.clone(),
            pieces,
        });
    }
    let header = serde_json::to_vec(&Header {
        base: *base_root,
        target: target_env.clone(),
        files,
    })?;
    let mut file = Vec::with_capacity(blobs.len() + header.len() + 32);
    file.extend_from_slice(MAGIC);
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(&header);
    file.extend_from_slice(&blobs);
    std::fs::write(out, &file)?;
    Ok(Created {
        delta_bytes: file.len() as u64,
        target_bytes: tm.total_size(),
        delta_tensors,
        full_tensors,
    })
}

fn is_compressed(blob: &[u8]) -> bool {
    blob.len() >= 4 && &blob[..4] == b"WSZ1"
}

/// Rebuilds the target's files under `out_dir`; returns the target envelope.
pub async fn apply(
    base: &WeightProvider,
    delta: &Path,
    out_dir: &Path,
) -> Result<(Envelope, ObjectId)> {
    let bytes = std::fs::read(delta)?;
    if bytes.len() < 14 || &bytes[..6] != MAGIC {
        return Err(Error::Store("not a WeightSwarm delta file".into()));
    }
    let hlen = u64::from_le_bytes(bytes[6..14].try_into().unwrap()) as usize;
    let header: Header = serde_json::from_slice(
        bytes
            .get(14..14 + hlen)
            .ok_or_else(|| Error::Store("delta header is truncated".into()))?,
    )?;
    let body = &bytes[14 + hlen..];
    header.target.manifest.validate()?;
    let blob = |b: (u64, u64)| -> Result<&[u8]> {
        body.get(b.0 as usize..(b.0 + b.1) as usize)
            .ok_or_else(|| Error::Store("delta blob lies outside the file".into()))
    };

    for fr in &header.files {
        let entry = header
            .target
            .manifest
            .files
            .iter()
            .find(|f| f.path == fr.path)
            .ok_or_else(|| Error::Store(format!("recipe for unknown file '{}'", fr.path)))?;
        let mut out: Vec<u8> = Vec::with_capacity(entry.size as usize);
        for p in &fr.pieces {
            let (offset, len) = match p {
                Piece::Delta { offset, len, .. }
                | Piece::Full { offset, len, .. }
                | Piece::Raw { offset, len, .. } => (*offset, *len),
            };
            if offset != out.len() as u64 {
                return Err(Error::Store(format!(
                    "delta recipe for '{}' has a gap or overlap at {offset}",
                    fr.path
                )));
            }
            let piece = match p {
                Piece::Delta { name, blob: b, .. } => {
                    let base_bytes = base
                        .read_tensor(name, ReadOptions::lane(Lane::Background))
                        .await?
                        .data
                        .to_bytes();
                    cz(delta_apply_limited(&base_bytes, blob(*b)?, len as usize))?
                }
                Piece::Full { blob: b, .. } | Piece::Raw { blob: b, .. } => {
                    let raw = blob(*b)?;
                    if is_compressed(raw) {
                        cz(decompress_tensor_limited(raw, len as usize))?
                    } else {
                        raw.to_vec()
                    }
                }
            };
            if piece.len() as u64 != len {
                return Err(Error::Store(format!(
                    "piece at {offset} of '{}' decoded to {} bytes, expected {len}",
                    fr.path,
                    piece.len()
                )));
            }
            out.extend_from_slice(&piece);
        }
        if out.len() as u64 != entry.size || ObjectId::from(blake3::hash(&out)) != entry.blake3 {
            return Err(Error::Integrity {
                id: entry.blake3,
                reason: format!(
                    "reconstructed '{}' does not match the target manifest",
                    fr.path
                ),
            });
        }
        let dest = fr
            .path
            .split('/')
            .fold(out_dir.to_path_buf(), |p, c| p.join(c));
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(dest, out)?;
    }
    Ok((header.target, header.base))
}
