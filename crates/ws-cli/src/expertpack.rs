//! `expertpack`: build, verify and benchmark execution-oriented expert packs.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use ws_core::{Error, Result};
use ws_moe::ExpertKey;
use ws_moe::naming::{Kind, Role, classify};
use ws_moe::pack::{ExpertSource, PackReader, ReadMode, SourcePart, write_pack};
use ws_provider::{Lane, ReadOptions, WeightProvider};

/// Groups a model's expert tensors per `(layer, expert)` and writes them as
/// aligned blocks. Handles per-expert tensors and stacked expert tensors.
pub async fn build(provider: &WeightProvider, out: &Path, align: u64) -> Result<(usize, u64)> {
    let m = provider.manifest();
    let mut grouped: BTreeMap<ExpertKey, Vec<SourcePart>> = BTreeMap::new();
    for t in &m.tensors {
        let Some(c) = classify(&t.name) else { continue };
        match c.kind {
            Kind::PerExpert { expert, role } => {
                let view = provider
                    .read_tensor(&t.name, ReadOptions::lane(Lane::Background))
                    .await?;
                grouped
                    .entry(ExpertKey::new(c.layer as usize, expert as usize))
                    .or_default()
                    .push(SourcePart {
                        role,
                        tensor: t.name.clone(),
                        dtype: t.dtype.clone(),
                        shape: t.shape.clone(),
                        bytes: view.data.to_bytes().to_vec(),
                    });
            }
            Kind::Stacked { role } => {
                // experts are the outermost axis, i.e. the last GGUF dimension
                let n = *t.shape.last().ok_or_else(|| {
                    Error::Store(format!("stacked tensor '{}' has no shape", t.name))
                })?;
                if n == 0 || t.len % n != 0 {
                    return Err(Error::Store(format!(
                        "stacked tensor '{}' does not split into {n} equal experts",
                        t.name
                    )));
                }
                let slice = t.len / n;
                let file = &m.files[t.file as usize].path;
                for e in 0..n {
                    let seg = provider
                        .read_range(
                            file,
                            t.offset + e * slice,
                            slice,
                            ReadOptions::lane(Lane::Background),
                        )
                        .await?;
                    grouped
                        .entry(ExpertKey::new(c.layer as usize, e as usize))
                        .or_default()
                        .push(SourcePart {
                            role,
                            tensor: t.name.clone(),
                            dtype: t.dtype.clone(),
                            shape: t.shape[..t.shape.len() - 1].to_vec(),
                            bytes: seg.to_bytes().to_vec(),
                        });
                }
            }
            Kind::Shared => {}
        }
    }
    if grouped.is_empty() {
        return Err(Error::Store("no expert tensors found in this model".into()));
    }
    let mut experts = Vec::with_capacity(grouped.len());
    for (key, mut parts) in grouped {
        parts.sort_by_key(|p| Role::ALL.iter().position(|r| *r == p.role));
        experts.push(ExpertSource { key, parts });
    }
    let n = experts.len();
    let entries = write_pack(out, align, experts)?;
    Ok((n, entries.iter().map(|e| e.padded_len).sum()))
}

/// Verifies every block of a pack; returns the number of experts checked.
pub fn verify(path: &Path) -> Result<usize> {
    let r = PackReader::open_buffered(path)?;
    let mut buf = r.buffer();
    for e in r.entries() {
        r.read(e.key, &mut buf)?;
    }
    Ok(r.entries().len())
}

pub struct BenchRow {
    pub mode: &'static str,
    pub seconds: f64,
    pub mb_per_s: f64,
}

/// Reads every expert `rounds` times in each available mode.
pub fn bench(path: &Path, rounds: usize) -> Result<Vec<BenchRow>> {
    let mut rows = Vec::new();
    let readers = [
        ("buffered", PackReader::open_buffered(path)?),
        ("direct", PackReader::open(path)?),
    ];
    for (name, r) in readers {
        if name == "direct" && r.mode() != ReadMode::Direct {
            continue; // the filesystem refused O_DIRECT; do not mislabel buffered reads
        }
        let mut buf = r.buffer();
        let total: u64 = r.entries().iter().map(|e| e.len).sum::<u64>() * rounds as u64;
        let start = Instant::now();
        for _ in 0..rounds {
            for e in r.entries() {
                r.read(e.key, &mut buf)?;
            }
        }
        let secs = start.elapsed().as_secs_f64().max(1e-9);
        rows.push(BenchRow {
            mode: name,
            seconds: secs,
            mb_per_s: total as f64 / 1e6 / secs,
        });
    }
    Ok(rows)
}
