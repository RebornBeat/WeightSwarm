//! The attention KV cache. Rows of `head_dim` values are stored per
//! (layer, position, kv head), as floats, Q8_0 blocks, Q4_0 blocks or scaled FP8 (E4M3/E5M2). It can be truncated,
//! which is what lets speculative decoding discard rejected drafts and lets a
//! chat reuse the shared prefix of its previous turn.
//!
//! Storage is paged: each layer's keys (and values) live in fixed blocks of [`BLOCK`] positions held
//! behind `Arc`s. Forking a cache with [`prefix`](KvCache::prefix) shares every full block and copies
//! only the partial last one; a block is copied lazily the first time a holder writes into it
//! (copy-on-write), so many conversations that share a long system prompt hold it once.

use std::sync::Arc;

use crate::Config;
use ws_quant::formats::{Format, dequantize_row, quantize_weighted};
use ws_quant::fp8::Fp8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    F32,
    /// 8-bit blocks: about 3.8× smaller, error well below attention noise.
    Q8_0,
    /// 4-bit blocks: about 7× smaller than floats. Visible but small quality cost; for very long contexts.
    Q4_0,
    /// FP8 E4M3 with a per-row scale: 1 byte per value (about 3.9× smaller than floats), more precision
    /// near zero than Q8_0 integers give outliers, no block-size constraint on `head_dim`.
    Fp8E4M3,
    /// FP8 E5M2 with a per-row scale: same size, wider range and one less mantissa bit.
    Fp8E5M2,
    /// Float keys stored in tiles of 8 positions (`[head_dim][8]`, so one SIMD register holds one dimension of
    /// 8 keys): attention scores for 8 positions come from one pass with no horizontal sums. 1.3-3x faster
    /// scoring on AVX2 in the micro-benchmark. Scores are summed in dimension order (a multiply then an add
    /// per step), which differs from the default float path's lane-split sum in the last bits. Values stay row-major floats.
    Tiled,
}

impl KvFormat {
    /// The block format of the quantised variants.
    fn block(self) -> Option<Format> {
        match self {
            KvFormat::Q8_0 => Some(Format::Q8_0),
            KvFormat::Q4_0 => Some(Format::Q4_0),
            _ => None,
        }
    }

    fn fp8(self) -> Option<Fp8> {
        match self {
            KvFormat::Fp8E4M3 => Some(Fp8::E4M3),
            KvFormat::Fp8E5M2 => Some(Fp8::E5M2),
            _ => None,
        }
    }
}

/// Positions per block.
pub const BLOCK: usize = 64;

#[derive(Clone)]
enum Store {
    F32(Vec<Arc<Vec<f32>>>),
    Quant(Vec<Arc<Vec<u8>>>),
    /// Keys in 8-position tiles; blocks are allocated whole (see [`KvFormat::Tiled`]).
    Tiled(Vec<Arc<Vec<f32>>>),
}

#[derive(Clone)]
struct LayerKv {
    k: Store,
    v: Store,
    /// Positions pushed to this layer so far: a pass pushes every token of its chunk before `commit` advances
    /// the cache's length, and tiled keys need the position to place each one.
    pushed: usize,
}

#[derive(Clone)]
pub struct KvCache {
    format: KvFormat,
    kv_heads: usize,
    head_dim: usize,
    max_seq: usize,
    len: usize,
    layers: Vec<LayerKv>,
}

fn row_bytes(f: Format, head_dim: usize) -> usize {
    f.row_bytes(head_dim)
}

impl KvCache {
    /// The quantised formats require `head_dim` to be a multiple of 32; otherwise floats are used.
    pub fn new(cfg: &Config, format: KvFormat) -> KvCache {
        let format = if format.block().is_some() && !cfg.head_dim.is_multiple_of(32) {
            KvFormat::F32
        } else {
            format
        };
        let mk = || match format {
            KvFormat::F32 | KvFormat::Tiled => Store::F32(Vec::new()),
            _ => Store::Quant(Vec::new()),
        };
        KvCache {
            format,
            kv_heads: cfg.kv_heads,
            head_dim: cfg.head_dim,
            max_seq: cfg.max_seq,
            len: 0,
            layers: (0..cfg.layers)
                .map(|_| LayerKv {
                    k: if format == KvFormat::Tiled {
                        Store::Tiled(Vec::new())
                    } else {
                        mk()
                    },
                    v: mk(),
                    pushed: 0,
                })
                .collect(),
        }
    }

    pub fn format(&self) -> KvFormat {
        self.format
    }

    /// Positions currently cached.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.max_seq
    }

    /// Elements (floats, or bytes) one position occupies in a layer's keys or values.
    fn unit(&self) -> usize {
        match (self.format.block(), self.format.fp8()) {
            (Some(f), _) => self.kv_heads * row_bytes(f, self.head_dim),
            (None, Some(_)) => self.kv_heads * Fp8::row_bytes(self.head_dim),
            (None, None) => self.kv_heads * self.head_dim,
        }
    }

    /// Drops everything after position `len`.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        let (unit, blocks, tail) = (self.unit(), len.div_ceil(BLOCK), len % BLOCK);
        for l in &mut self.layers {
            for s in [&mut l.k, &mut l.v] {
                match s {
                    Store::F32(v) => cut(v, blocks, tail, unit),
                    Store::Quant(v) => cut(v, blocks, tail, unit),
                    Store::Tiled(v) => v.truncate(blocks),
                }
            }
        }
        self.len = len;
        for l in &mut self.layers {
            l.pushed = len;
        }
    }

    /// After a token-tree pass (`Model::forward_tree`) that fed nodes at positions `base..`, keeps only
    /// the chosen branch: `nodes` are indices into the tree, strictly increasing, each node an ancestor
    /// of the next. Their keys and values (already rotated for their depth, which on a branch equals
    /// their new position) move down to `base`, `base + 1`, …, and everything after is dropped.
    pub fn keep_path(&mut self, base: usize, nodes: &[usize]) {
        assert!(
            nodes.windows(2).all(|w| w[0] < w[1]),
            "a branch lists its nodes in increasing order"
        );
        assert!(
            nodes.last().is_none_or(|n| base + n < self.len),
            "every kept node was fed"
        );
        let unit = self.unit();
        for l in &mut self.layers {
            for s in [&mut l.k, &mut l.v] {
                match s {
                    Store::F32(v) => compact(v, base, nodes, unit),
                    Store::Quant(v) => compact(v, base, nodes, unit),
                    Store::Tiled(v) => compact_tiled(v, base, nodes, self.kv_heads, self.head_dim),
                }
            }
        }
        self.truncate(base + nodes.len());
    }

    /// A new cache holding only the first `len` positions of this one. Full blocks are shared (no copy);
    /// only the partial last block is copied. Writes by either cache afterwards never reach the other.
    pub fn prefix(&self, len: usize) -> KvCache {
        let mut c = self.clone();
        c.truncate(len.min(self.len));
        c
    }

    /// Blocks (across all layers, keys and values) currently shared with another cache.
    pub fn shared_blocks(&self) -> usize {
        fn count<T>(v: &[Arc<Vec<T>>]) -> usize {
            v.iter().filter(|b| Arc::strong_count(b) > 1).count()
        }
        self.layers
            .iter()
            .map(|l| {
                [&l.k, &l.v]
                    .iter()
                    .map(|s| match s {
                        Store::F32(v) => count(v),
                        Store::Quant(v) => count(v),
                        Store::Tiled(v) => count(v),
                    })
                    .sum::<usize>()
            })
            .sum()
    }

    /// Bytes this cache addresses (shared blocks are counted in full by every holder).
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                [&l.k, &l.v]
                    .iter()
                    .map(|s| match s {
                        Store::F32(v) => v.iter().map(|b| b.len() * 4).sum::<usize>(),
                        Store::Quant(v) => v.iter().map(|b| b.len()).sum::<usize>(),
                        Store::Tiled(v) => v.iter().map(|b| b.len() * 4).sum::<usize>(),
                    })
                    .sum::<usize>()
            })
            .sum()
    }

    /// Appends one position's K and V (`kv_heads × head_dim` each) for `layer`.
    /// The position counter advances with [`commit`](Self::commit) once every layer has pushed.
    pub(crate) fn push(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let (hd, unit, kv_heads, f, q8) = (
            self.head_dim,
            self.unit(),
            self.kv_heads,
            self.format.block(),
            self.format.fp8(),
        );
        let l = &mut self.layers[layer];
        let pos = l.pushed;
        l.pushed += 1;
        for (store, src) in [(&mut l.k, k), (&mut l.v, v)] {
            match store {
                Store::Tiled(d) => {
                    let blk = pos / BLOCK;
                    while d.len() <= blk {
                        d.push(Arc::new(vec![0.0; BLOCK * unit]));
                    }
                    let b = Arc::make_mut(&mut d[blk]);
                    for h in 0..kv_heads {
                        let base = tile_base(pos, h, kv_heads, hd);
                        for dd in 0..hd {
                            b[base + dd * 8 + pos % 8] = src[h * hd + dd];
                        }
                    }
                }
                Store::F32(d) => {
                    if d.last().is_none_or(|b| b.len() >= BLOCK * unit) {
                        d.push(Arc::new(Vec::with_capacity(BLOCK * unit)));
                    }
                    Arc::make_mut(d.last_mut().expect("a block was just ensured"))
                        .extend_from_slice(src);
                }
                Store::Quant(d) => {
                    if d.last().is_none_or(|b| b.len() >= BLOCK * unit) {
                        d.push(Arc::new(Vec::with_capacity(BLOCK * unit)));
                    }
                    let blk = Arc::make_mut(d.last_mut().expect("a block was just ensured"));
                    for h in 0..kv_heads {
                        let row = &src[h * hd..(h + 1) * hd];
                        match q8 {
                            Some(p) => p.quantize_row(row, blk),
                            None => blk.extend_from_slice(&quantize_weighted(
                                f.unwrap_or(Format::Q8_0),
                                row,
                                hd,
                                None,
                            )),
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn commit(&mut self) {
        self.len += 1;
    }

    /// Reads the K (or V) row of (`layer`, `pos`, `head`) into `out`.
    pub(crate) fn read(&self, layer: usize, key: bool, pos: usize, head: usize, out: &mut [f32]) {
        let hd = self.head_dim;
        let (blk, inner) = (pos / BLOCK, (pos % BLOCK) * self.kv_heads + head);
        match if key {
            &self.layers[layer].k
        } else {
            &self.layers[layer].v
        } {
            Store::F32(d) => out.copy_from_slice(&d[blk][inner * hd..(inner + 1) * hd]),
            Store::Tiled(d) => {
                let base = tile_base(pos, head, self.kv_heads, hd);
                for (dd, o) in out.iter_mut().enumerate() {
                    *o = d[blk][base + dd * 8 + pos % 8];
                }
            }
            Store::Quant(d) => match self.format.fp8() {
                Some(p) => {
                    let rb = Fp8::row_bytes(hd);
                    p.dequantize_row(&d[blk][inner * rb..(inner + 1) * rb], out);
                }
                None => {
                    let f = self.format.block().unwrap_or(Format::Q8_0);
                    let rb = row_bytes(f, hd);
                    dequantize_row(f, &d[blk][inner * rb..(inner + 1) * rb], out);
                }
            },
        }
    }

    /// Whether keys are stored in tiles (see [`KvFormat::Tiled`]).
    pub(crate) fn tiled_keys(&self) -> bool {
        self.format == KvFormat::Tiled
    }

    /// Raw scores `q · k` for positions `from..to` of (`layer`, `head`) into `out[..to - from]`, 8 positions
    /// per pass. Only for tiled keys.
    pub(crate) fn tile_scores(
        &self,
        layer: usize,
        head: usize,
        q: &[f32],
        from: usize,
        to: usize,
        out: &mut [f32],
    ) {
        let (hd, kvh) = (self.head_dim, self.kv_heads);
        let Store::Tiled(d) = &self.layers[layer].k else {
            unreachable!("tile_scores on untiled keys")
        };
        let mut t = from / 8;
        while t * 8 < to {
            let p0 = t * 8;
            let base = tile_base(p0, head, kvh, hd);
            let tile = &d[p0 / BLOCK][base..base + hd * 8];
            let mut lanes = [0f32; 8];
            ws_quant::simd::tile_scores8(q, tile, &mut lanes);
            for (l, v) in lanes.iter().enumerate() {
                let p = p0 + l;
                if p >= from && p < to {
                    out[p - from] = *v;
                }
            }
            t += 1;
        }
    }

    /// The raw score of one position, bit-identical to what [`tile_scores`](Self::tile_scores) gives it.
    pub(crate) fn tile_score(&self, layer: usize, head: usize, q: &[f32], pos: usize) -> f32 {
        let (hd, kvh) = (self.head_dim, self.kv_heads);
        let Store::Tiled(d) = &self.layers[layer].k else {
            unreachable!("tile_score on untiled keys")
        };
        let base = tile_base(pos, head, kvh, hd);
        ws_quant::simd::tile_score_one(q, &d[pos / BLOCK][base..base + hd * 8], pos % 8)
    }

    /// Direct float access for the common F32 case (avoids a copy per key).
    pub(crate) fn row_f32(
        &self,
        layer: usize,
        key: bool,
        pos: usize,
        head: usize,
    ) -> Option<&[f32]> {
        let hd = self.head_dim;
        let (blk, inner) = (pos / BLOCK, (pos % BLOCK) * self.kv_heads + head);
        match if key {
            &self.layers[layer].k
        } else {
            &self.layers[layer].v
        } {
            Store::F32(d) => Some(&d[blk][inner * hd..(inner + 1) * hd]),
            Store::Quant(_) | Store::Tiled(_) => None,
        }
    }
}

/// Offset, in a block, of the tile holding `pos` for key/value head `head`: tiles of 8 positions, then heads,
/// then dimensions, then the 8 lanes.
fn tile_base(pos: usize, head: usize, kv_heads: usize, hd: usize) -> usize {
    (((pos % BLOCK) / 8) * kv_heads + head) * hd * 8
}

/// [`compact`] for tiled keys: moves every head's `hd` values of the position of node `nodes[j]` to `base + j`.
fn compact_tiled(
    blocks: &mut [Arc<Vec<f32>>],
    base: usize,
    nodes: &[usize],
    kv_heads: usize,
    hd: usize,
) {
    for (j, &a) in nodes.iter().enumerate() {
        if a == j {
            continue;
        }
        let (src, dst) = (base + a, base + j);
        for h in 0..kv_heads {
            let (sb, db) = (
                tile_base(src, h, kv_heads, hd),
                tile_base(dst, h, kv_heads, hd),
            );
            let col: Vec<f32> = (0..hd)
                .map(|d| blocks[src / BLOCK][sb + d * 8 + src % 8])
                .collect();
            let b = Arc::make_mut(&mut blocks[dst / BLOCK]);
            for (d, v) in col.iter().enumerate() {
                b[db + d * 8 + dst % 8] = *v;
            }
        }
    }
}

/// Moves the entry of tree node `nodes[j]` (stored at position `base + nodes[j]`) to position `base + j`.
/// Destinations never lie past their sources and sources are visited in increasing order, so nothing is
/// overwritten before it is read.
fn compact<T: Clone>(blocks: &mut [Arc<Vec<T>>], base: usize, nodes: &[usize], unit: usize) {
    for (j, &a) in nodes.iter().enumerate() {
        if a == j {
            continue;
        }
        let (src, dst) = (base + a, base + j);
        let moved: Vec<T> =
            blocks[src / BLOCK][(src % BLOCK) * unit..(src % BLOCK + 1) * unit].to_vec();
        Arc::make_mut(&mut blocks[dst / BLOCK])[(dst % BLOCK) * unit..(dst % BLOCK + 1) * unit]
            .clone_from_slice(&moved);
    }
}

/// Keeps the first `blocks` blocks, the last of which holds `tail` positions (0 meaning full).
fn cut<T: Clone>(v: &mut Vec<Arc<Vec<T>>>, blocks: usize, tail: usize, unit: usize) {
    v.truncate(blocks);
    if tail > 0
        && let Some(last) = v.last_mut()
        && last.len() > tail * unit
    {
        // copy-on-write: a shared block is copied before it is shortened
        Arc::make_mut(last).truncate(tail * unit);
    }
}
