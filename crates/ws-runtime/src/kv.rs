//! The attention KV cache. Rows of `head_dim` values are stored per
//! (layer, position, kv head), as floats or Q8_0 blocks. It can be truncated,
//! which is what lets speculative decoding discard rejected drafts and lets a
//! chat reuse the shared prefix of its previous turn.

use crate::Config;
use ws_quant::formats::{Format, dequantize_row, quantize_weighted};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    F32,
    /// 8-bit blocks: about 3.8× smaller, error well below attention noise.
    Q8_0,
}

#[derive(Clone)]
enum Store {
    F32(Vec<f32>),
    Q8(Vec<u8>),
}

#[derive(Clone)]
struct LayerKv {
    k: Store,
    v: Store,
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

fn row_bytes(head_dim: usize) -> usize {
    Format::Q8_0.row_bytes(head_dim)
}

impl KvCache {
    /// `Q8_0` requires `head_dim` to be a multiple of 32; otherwise floats are used.
    pub fn new(cfg: &Config, format: KvFormat) -> KvCache {
        let format = if format == KvFormat::Q8_0 && !cfg.head_dim.is_multiple_of(32) { KvFormat::F32 } else { format };
        let mk = || match format {
            KvFormat::F32 => Store::F32(Vec::new()),
            KvFormat::Q8_0 => Store::Q8(Vec::new()),
        };
        KvCache { format, kv_heads: cfg.kv_heads, head_dim: cfg.head_dim, max_seq: cfg.max_seq, len: 0, layers: (0..cfg.layers).map(|_| LayerKv { k: mk(), v: mk() }).collect() }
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
        let rows = len * self.kv_heads;
        for l in &mut self.layers {
            for s in [&mut l.k, &mut l.v] {
                match s {
                    Store::F32(v) => v.truncate(rows * self.head_dim),
                    Store::Q8(v) => v.truncate(rows * row_bytes(self.head_dim)),
                }
            }
        }
        self.len = len;
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| [&l.k, &l.v].iter().map(|s| match s { Store::F32(v) => v.len() * 4, Store::Q8(v) => v.len() }).sum::<usize>())
            .sum()
    }

    /// Appends one position's K and V (`kv_heads × head_dim` each) for `layer`.
    /// The position counter advances with [`commit`](Self::commit) once every layer has pushed.
    pub(crate) fn push(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let hd = self.head_dim;
        let l = &mut self.layers[layer];
        for (store, src) in [(&mut l.k, k), (&mut l.v, v)] {
            match store {
                Store::F32(d) => d.extend_from_slice(src),
                Store::Q8(d) => {
                    for h in 0..self.kv_heads {
                        d.extend_from_slice(&quantize_weighted(Format::Q8_0, &src[h * hd..(h + 1) * hd], hd, None));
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
        let idx = pos * self.kv_heads + head;
        let store = if key { &self.layers[layer].k } else { &self.layers[layer].v };
        match store {
            Store::F32(d) => out.copy_from_slice(&d[idx * hd..(idx + 1) * hd]),
            Store::Q8(d) => {
                let rb = row_bytes(hd);
                dequantize_row(Format::Q8_0, &d[idx * rb..(idx + 1) * rb], out);
            }
        }
    }

    /// Direct float access for the common F32 case (avoids a copy per key).
    pub(crate) fn row_f32(&self, layer: usize, key: bool, pos: usize, head: usize) -> Option<&[f32]> {
        let hd = self.head_dim;
        let idx = pos * self.kv_heads + head;
        match if key { &self.layers[layer].k } else { &self.layers[layer].v } {
            Store::F32(d) => Some(&d[idx * hd..(idx + 1) * hd]),
            Store::Q8(_) => None,
        }
    }
}
