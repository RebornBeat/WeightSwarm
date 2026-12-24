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
    /// 5-bit blocks: about 5.8× smaller than floats.
    Q5_0,
    /// Half-precision floats.
    F16,
    /// A format for each layer (the last repeats): what [`plan`] returns. The slice lives as long as the process, so that a
    /// format stays a plain value; a plan is made once per model.
    PerLayer(&'static [KvFormat]),
}

impl KvFormat {
    /// What layer `li` uses.
    pub fn layer(self, li: usize) -> KvFormat {
        match self {
            KvFormat::PerLayer(p) => *p.get(li).or(p.last()).unwrap_or(&KvFormat::F32),
            f => f,
        }
    }

    /// Elements (floats, or bytes) one position of `kv_heads × head_dim` values occupies.
    fn unit(self, kv_heads: usize, head_dim: usize) -> usize {
        match (self.block(), self.fp8()) {
            (Some(f), _) => kv_heads * f.row_bytes(head_dim),
            (None, Some(_)) => kv_heads * Fp8::row_bytes(head_dim),
            (None, None) => kv_heads * head_dim,
        }
    }

    /// The block format of the quantised variants.
    fn block(self) -> Option<Format> {
        match self {
            KvFormat::Q8_0 => Some(Format::Q8_0),
            KvFormat::Q4_0 => Some(Format::Q4_0),
            KvFormat::Q5_0 => Some(Format::Q5_0),
            KvFormat::F16 => Some(Format::F16),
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
    format: KvFormat,
    /// Values per row.
    width: usize,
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
    /// How many of `layers` hold keys and values, one for every execution of a layer; the rest hold sparse attention's index keys.
    banks: usize,
    /// False for latent attention, whose key rows are the values too: `v` stays empty then.
    values: bool,
    max_seq: usize,
    len: usize,
    layers: Vec<LayerKv>,
    /// When set, every query scored against a layer is kept here (`[layer][token]`, all heads), for [`plan`].
    probe: Option<Vec<Vec<Vec<f32>>>>,
}

impl KvCache {
    /// The block formats other than F16 require `head_dim` to be a multiple of 32; otherwise floats are used.
    pub fn new(cfg: &Config, format: KvFormat) -> KvCache {
        let (kv_heads, head_dim, values) = cfg.kv_shape();
        let layer = |li: usize, head_dim: usize, index: bool| {
            let f = match format.layer(li) {
                // index keys are scored one by one
                KvFormat::Tiled if index => KvFormat::F32,
                f => f,
            };
            let blocky = f.block().is_some_and(|b| b.block_elems() > 1);
            let f = if blocky && !head_dim.is_multiple_of(32) {
                KvFormat::F32
            } else {
                f
            };
            let floats = matches!(f, KvFormat::F32 | KvFormat::Tiled);
            let mk = || {
                if floats {
                    Store::F32(Vec::new())
                } else {
                    Store::Quant(Vec::new())
                }
            };
            LayerKv {
                format: f,
                width: head_dim,
                k: if f == KvFormat::Tiled {
                    Store::Tiled(Vec::new())
                } else {
                    mk()
                },
                v: mk(),
                pushed: 0,
            }
        };
        let banks = cfg.slots();
        let mut layers: Vec<LayerKv> = (0..banks).map(|i| layer(i, head_dim, false)).collect();
        if let Some(ix) = cfg.selects() {
            let n = ix.full.iter().filter(|f| **f).count();
            layers.extend((0..n).map(|i| layer(banks + i, ix.head_dim, true)));
        }
        KvCache {
            format: match format {
                KvFormat::PerLayer(_) => format,
                _ => layers.first().map_or(format, |l| l.format),
            },
            kv_heads,
            banks,
            values,
            max_seq: cfg.max_seq,
            len: 0,
            layers,
            probe: None,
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

    /// Drops everything after position `len`.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        let (blocks, tail) = (len.div_ceil(BLOCK), len % BLOCK);
        for l in &mut self.layers {
            let unit = l.format.unit(self.kv_heads, l.width);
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
        for l in &mut self.layers {
            let unit = l.format.unit(self.kv_heads, l.width);
            for s in [&mut l.k, &mut l.v] {
                match s {
                    Store::F32(v) => compact(v, base, nodes, unit),
                    Store::Quant(v) => compact(v, base, nodes, unit),
                    Store::Tiled(v) => compact_tiled(v, base, nodes, self.kv_heads, l.width),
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

    /// Positions `i·BLOCK .. (i+1)·BLOCK` alone, sharing their storage: the unit the prefix bridge keeps. `None` when the
    /// block is not complete yet.
    pub fn block(&self, i: usize) -> Option<KvCache> {
        if (i + 1) * BLOCK > self.len {
            return None;
        }
        let one = |s: &Store| match s {
            Store::F32(v) => Store::F32(v.get(i).cloned().into_iter().collect()),
            Store::Quant(v) => Store::Quant(v.get(i).cloned().into_iter().collect()),
            Store::Tiled(v) => Store::Tiled(v.get(i).cloned().into_iter().collect()),
        };
        Some(KvCache {
            len: BLOCK,
            layers: self
                .layers
                .iter()
                .map(|l| LayerKv {
                    format: l.format,
                    width: l.width,
                    k: one(&l.k),
                    v: one(&l.v),
                    pushed: BLOCK,
                })
                .collect(),
            ..self.shell()
        })
    }

    /// How long the [`to_bytes`](Self::to_bytes) of one block of this cache are.
    pub fn block_bytes(&self) -> u64 {
        let one = |s: &Store, unit: usize| match s {
            Store::Quant(_) => unit,
            _ => unit * 4,
        };
        self.layers
            .iter()
            .map(|l| {
                let unit = BLOCK * l.format.unit(self.kv_heads, l.width);
                one(&l.k, unit) + if self.values { one(&l.v, unit) } else { 0 }
            })
            .sum::<usize>() as u64
    }

    /// A block's keys and values as bytes, layer by layer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bytes());
        for l in &self.layers {
            for s in [&l.k, &l.v] {
                match s {
                    Store::F32(v) | Store::Tiled(v) => {
                        for b in v {
                            out.extend(b.iter().flat_map(|x| x.to_le_bytes()));
                        }
                    }
                    Store::Quant(v) => v.iter().for_each(|b| out.extend_from_slice(b)),
                }
            }
        }
        out
    }

    /// The block [`to_bytes`](Self::to_bytes) was called on, given any cache of the same model and format. `None` when the
    /// length does not fit.
    pub fn block_from_bytes(&self, mut bytes: &[u8]) -> Option<KvCache> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let n = BLOCK * l.format.unit(self.kv_heads, l.width);
            let mut one = |like: &Store, present: bool| -> Option<Store> {
                let floats = !matches!(like, Store::Quant(_));
                let len = if !present {
                    0
                } else if floats {
                    n * 4
                } else {
                    n
                };
                let (mine, rest) = bytes.split_at_checked(len)?;
                bytes = rest;
                let f = || -> Vec<Arc<Vec<f32>>> {
                    let v: Vec<f32> = mine
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    if present {
                        vec![Arc::new(v)]
                    } else {
                        Vec::new()
                    }
                };
                Some(match like {
                    Store::F32(_) => Store::F32(f()),
                    Store::Tiled(_) => Store::Tiled(f()),
                    Store::Quant(_) if present => Store::Quant(vec![Arc::new(mine.to_vec())]),
                    Store::Quant(_) => Store::Quant(Vec::new()),
                })
            };
            layers.push(LayerKv {
                format: l.format,
                width: l.width,
                k: one(&l.k, true)?,
                v: one(&l.v, self.values)?,
                pushed: BLOCK,
            });
        }
        bytes.is_empty().then(|| KvCache {
            len: BLOCK,
            layers,
            ..self.shell()
        })
    }

    /// Joins consecutive blocks (from [`Self::block`]) back into one cache without copying them.
    pub fn from_blocks(blocks: &[KvCache]) -> Option<KvCache> {
        let mut out = blocks.first()?.clone();
        for b in &blocks[1..] {
            if b.format != out.format || b.layers.len() != out.layers.len() {
                return None;
            }
            for (o, l) in out.layers.iter_mut().zip(&b.layers) {
                for (a, s) in [(&mut o.k, &l.k), (&mut o.v, &l.v)] {
                    match (a, s) {
                        (Store::F32(x), Store::F32(y)) => x.extend(y.iter().cloned()),
                        (Store::Quant(x), Store::Quant(y)) => x.extend(y.iter().cloned()),
                        (Store::Tiled(x), Store::Tiled(y)) => x.extend(y.iter().cloned()),
                        _ => return None,
                    }
                }
                o.pushed += l.pushed;
            }
            out.len += b.len;
        }
        Some(out)
    }

    /// The same shape with no positions.
    fn shell(&self) -> KvCache {
        KvCache {
            format: self.format,
            kv_heads: self.kv_heads,
            banks: self.banks,
            values: self.values,
            max_seq: self.max_seq,
            len: 0,
            layers: Vec::new(),
            probe: None,
        }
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

    /// Where the index keys of the `n`th layer that has some are.
    pub(crate) fn index_layer(&self, n: usize) -> usize {
        self.banks + n
    }

    /// Appends one position's K and V (`kv_heads × head_dim` each) for `layer`.
    /// The position counter advances with [`commit`](Self::commit) once every layer has pushed.
    pub(crate) fn push(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let l = &mut self.layers[layer];
        let (hd, unit, kv_heads, f, q8) = (
            l.width,
            l.format.unit(self.kv_heads, l.width),
            self.kv_heads,
            l.format.block(),
            l.format.fp8(),
        );
        let pos = l.pushed;
        l.pushed += 1;
        for (store, src) in [(&mut l.k, k), (&mut l.v, v)]
            .into_iter()
            .take(if self.values { 2 } else { 1 })
        {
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

    /// Keeps a token's queries at `layer` while a plan is being made.
    pub(crate) fn note_queries(&mut self, layer: usize, q: &[f32]) {
        if let Some(p) = &mut self.probe {
            p[layer].push(q.to_vec());
        }
    }

    pub(crate) fn commit(&mut self) {
        self.len += 1;
    }

    /// Reads the K (or V) row of (`layer`, `pos`, `head`) into `out`.
    pub(crate) fn read(&self, layer: usize, key: bool, pos: usize, head: usize, out: &mut [f32]) {
        let hd = self.layers[layer].width;
        let (blk, inner) = (pos / BLOCK, (pos % BLOCK) * self.kv_heads + head);
        match if key || !self.values {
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
            Store::Quant(d) => match self.layers[layer].format.fp8() {
                Some(p) => {
                    let rb = Fp8::row_bytes(hd);
                    p.dequantize_row(&d[blk][inner * rb..(inner + 1) * rb], out);
                }
                None => {
                    let f = self.layers[layer].format.block().unwrap_or(Format::Q8_0);
                    let rb = f.row_bytes(hd);
                    dequantize_row(f, &d[blk][inner * rb..(inner + 1) * rb], out);
                }
            },
        }
    }

    /// Whether keys are stored in tiles (see [`KvFormat::Tiled`]).
    pub(crate) fn tiled_keys(&self, layer: usize) -> bool {
        self.layers[layer].format == KvFormat::Tiled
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
        let (hd, kvh) = (self.layers[layer].width, self.kv_heads);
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
        let (hd, kvh) = (self.layers[layer].width, self.kv_heads);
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
        let hd = self.layers[layer].width;
        let (blk, inner) = (pos / BLOCK, (pos % BLOCK) * self.kv_heads + head);
        match if key || !self.values {
            &self.layers[layer].k
        } else {
            &self.layers[layer].v
        } {
            Store::F32(d) => Some(&d[blk][inner * hd..(inner + 1) * hd]),
            Store::Quant(_) | Store::Tiled(_) => None,
        }
    }
}

impl KvCache {
    /// The float values of (`layer`, `head`) from `pos` to the end of its block: a slice that starts at `pos`'s row, and the
    /// distance between consecutive positions. `None` when values are not stored as floats.
    pub(crate) fn run_f32(&self, layer: usize, pos: usize, head: usize) -> Option<(&[f32], usize)> {
        let l = &self.layers[layer];
        let (hd, stride) = (l.width, self.kv_heads * l.width);
        match if self.values { &l.v } else { &l.k } {
            Store::F32(d) => {
                let b = &d[pos / BLOCK];
                let end = b.len() / stride * stride - (self.kv_heads - 1 - head) * hd;
                Some((&b[(pos % BLOCK) * stride + head * hd..end], stride))
            }
            Store::Quant(_) | Store::Tiled(_) => None,
        }
    }
}

/// Chooses a cache format per layer so that a full context fits in `budget` bytes with the least total error in the
/// attention scores, measured on what the model's own queries and keys do on `tokens` (a few hundred of ordinary text).
pub fn plan(model: &crate::Model, tokens: &[u32], budget: u64) -> crate::Result<KvFormat> {
    use ws_kv::quant::{HeadSample, LayerProbe, plan_layers};
    let c = &model.cfg;
    let (kv_rows, hd, _) = c.kv_shape();
    if !hd.is_multiple_of(32) {
        return Err(crate::Error::Config(format!(
            "a cache plan needs heads whose width is a multiple of 32, not {}; choose f16 or fp8",
            hd
        )));
    }
    let mut cache = KvCache::new(c, KvFormat::F32);
    let banks = c.slots();
    cache.probe = Some(vec![Vec::new(); banks]);
    for chunk in tokens.chunks(32) {
        model.forward(chunk, &mut cache, crate::Want::None)?;
    }
    let queries = cache.probe.take().unwrap_or_default();
    let group = c.heads / kv_rows;
    let probes: Vec<LayerProbe> = (0..banks)
        .map(|li| LayerProbe {
            layer: li,
            samples: (0..kv_rows)
                .map(|h| HeadSample {
                    keys: (0..cache.len)
                        .flat_map(|t| {
                            let mut row = vec![0.0; hd];
                            cache.read(li, true, t, h, &mut row);
                            row
                        })
                        .collect(),
                    // a spread of the tokens' queries from the first head that reads these keys
                    queries: queries[li]
                        .iter()
                        .step_by(queries[li].len().div_ceil(16).max(1))
                        .map(|q| q[h * group * hd..(h * group + 1) * hd].to_vec())
                        .collect(),
                })
                .collect(),
            head_dim: hd,
            tokens_at_capacity: c.max_seq as u64,
            heads: kv_rows as u64,
        })
        .collect();
    let formats = plan_layers(&probes, budget).map_err(|e| {
        crate::Error::Config(format!(
            "a cache of {} positions does not fit in {budget} bytes: {e}",
            c.max_seq
        ))
    })?;
    let formats: Vec<KvFormat> = formats
        .into_iter()
        .map(|f| match f {
            Format::Q4_0 => KvFormat::Q4_0,
            Format::Q5_0 => KvFormat::Q5_0,
            Format::Q8_0 => KvFormat::Q8_0,
            _ => KvFormat::F16,
        })
        .collect();
    Ok(KvFormat::PerLayer(Box::leak(formats.into_boxed_slice())))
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
    if blocks.is_empty() {
        return; // latent attention keeps no separate values
    }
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
