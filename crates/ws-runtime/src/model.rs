use crate::kv::KvCache;
use crate::matrix::Matrix;
use crate::ops::{dot, gelu_tanh, rmsnorm, rmsnorm_plain, rope, rope_freqs, silu, softmax};
use crate::config::Activation;
use crate::{Config, Error, Result};
use std::sync::Arc;

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub wq: Matrix,
    pub wk: Matrix,
    pub wv: Matrix,
    pub wo: Matrix,
    pub ffn_norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
    /// Norm on the attention output before it joins the residual stream (Gemma 2/3).
    pub post_attn_norm: Option<Vec<f32>>,
    /// Norm on the FFN output before it joins the residual stream (Gemma 2/3).
    pub post_ffn_norm: Option<Vec<f32>>,
    /// Per-head RMS norms on queries and keys (Gemma 3).
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// Biases on the query/key/value projections (Qwen 2).
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    /// The attention output gate's projection (Muse Glimmer).
    pub attn_gate: Option<Matrix>,
}

/// Where layer weights come from: all in memory, or streamed on demand.
pub trait LayerSource: Send + Sync {
    fn count(&self) -> usize;
    /// Layer `i`, ready to use (norm offsets already folded in).
    fn get(&self, i: usize) -> Result<Arc<Layer>>;
    /// Bytes of layer weights currently held in memory.
    fn resident_bytes(&self) -> usize;
}

/// Every layer in memory.
pub struct Resident(pub Vec<Arc<Layer>>);

impl LayerSource for Resident {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn get(&self, i: usize) -> Result<Arc<Layer>> {
        self.0.get(i).cloned().ok_or_else(|| Error::Config(format!("no layer {i}")))
    }
    fn resident_bytes(&self) -> usize {
        self.0.iter().map(|l| l.bytes()).sum()
    }
}

impl Layer {
    pub fn bytes(&self) -> usize {
        [&self.wq, &self.wk, &self.wv, &self.wo, &self.gate, &self.up, &self.down].iter().map(|m| m.bytes()).sum::<usize>()
            + 4 * (self.attn_norm.len() + self.ffn_norm.len() + [&self.post_attn_norm, &self.post_ffn_norm, &self.q_norm, &self.k_norm].iter().map(|v| v.as_ref().map_or(0, |v| v.len())).sum::<usize>())
    }

    /// Checks every shape against the configuration.
    pub fn validate(&self, cfg: &Config, i: usize) -> Result<()> {
        let shape = |m: &Matrix, r: usize, c: usize, n: &str| if m.rows() == r && m.cols() == c { Ok(()) } else { Err(Error::Config(format!("layer {i} {n} is {}×{}, expected {r}×{c}", m.rows(), m.cols()))) };
        shape(&self.wq, cfg.q_dim(), cfg.dim, "wq")?;
        shape(&self.wk, cfg.kv_dim(), cfg.dim, "wk")?;
        shape(&self.wv, cfg.kv_dim(), cfg.dim, "wv")?;
        shape(&self.wo, cfg.dim, cfg.q_dim(), "wo")?;
        shape(&self.gate, cfg.ffn, cfg.dim, "gate")?;
        shape(&self.up, cfg.ffn, cfg.dim, "up")?;
        shape(&self.down, cfg.dim, cfg.ffn, "down")?;
        if self.attn_norm.len() != cfg.dim || self.ffn_norm.len() != cfg.dim {
            return Err(Error::Config(format!("layer {i} norm weights have the wrong length")));
        }
        let want = |opt: &Option<Vec<f32>>, len: usize, name: &str, needed: bool| match (opt, needed) {
            (Some(v), true) if v.len() == len => Ok(()),
            (None, false) => Ok(()),
            _ => Err(Error::Config(format!("layer {i}: {name} is {} but the architecture {} it", if opt.is_some() { "present" } else { "missing" }, if needed { "requires" } else { "does not use" }))),
        };
        want(&self.post_attn_norm, cfg.dim, "post-attention norm", cfg.arch.post_norms)?;
        want(&self.post_ffn_norm, cfg.dim, "post-FFN norm", cfg.arch.post_norms)?;
        want(&self.q_norm, cfg.head_dim, "query norm", cfg.arch.qk_norm)?;
        want(&self.k_norm, cfg.head_dim, "key norm", cfg.arch.qk_norm)?;
        match (&self.attn_gate, cfg.arch.gated_attention) {
            (Some(g), true) => shape(g, cfg.q_dim(), cfg.dim, "attention gate")?,
            (None, false) => {}
            _ => return Err(Error::Config(format!("layer {i}: the attention gate does not match the architecture"))),
        }
        for (b, len, name) in [(&self.bq, cfg.q_dim(), "query bias"), (&self.bk, cfg.kv_dim(), "key bias"), (&self.bv, cfg.kv_dim(), "value bias")] {
            if b.as_ref().is_some_and(|v| v.len() != len) {
                return Err(Error::Config(format!("layer {i}: {name} has the wrong length")));
            }
        }
        Ok(())
    }

    /// Folds Gemma's "+1" into the norm weights once, so the forward pass is the same for every family.
    pub fn fold_norm_offset(&mut self) {
        let bump = |v: &mut Vec<f32>| v.iter_mut().for_each(|x| *x += 1.0);
        bump(&mut self.attn_norm);
        bump(&mut self.ffn_norm);
        for v in [&mut self.post_attn_norm, &mut self.post_ffn_norm, &mut self.q_norm, &mut self.k_norm].into_iter().flatten() {
            bump(v);
        }
    }
}

pub struct Model {
    pub cfg: Config,
    pub embed: Matrix,
    pub source: Box<dyn LayerSource>,
    pub final_norm: Vec<f32>,
    /// `None` when the embedding matrix is tied to the output.
    pub output: Option<Matrix>,
    pub threads: usize,
    freqs: Vec<f32>,
    freqs_local: Vec<f32>,
    /// Multiplier applied to rotated queries and keys (LongRoPE attention scaling).
    rope_mscale: f32,
}

/// Which positions' logits to compute (the output projection is the
/// largest single matvec, so skipping it for prompt tokens matters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    None,
    Last,
    All,
}

impl Model {
    /// A model with every layer in memory.
    pub fn new(cfg: Config, embed: Matrix, mut layers: Vec<Layer>, final_norm: Vec<f32>, output: Option<Matrix>, threads: usize) -> Result<Model> {
        if layers.len() != cfg.layers {
            return Err(Error::Config(format!("{} layers supplied, config says {}", layers.len(), cfg.layers)));
        }
        cfg.validate()?;
        for (i, l) in layers.iter().enumerate() {
            l.validate(&cfg, i)?;
        }
        if cfg.arch.norm_plus_one {
            layers.iter_mut().for_each(Layer::fold_norm_offset);
        }
        Model::with_source(cfg, embed, Box::new(Resident(layers.into_iter().map(Arc::new).collect())), final_norm, output, threads)
    }

    /// A model whose layers come from `source` (which must already have validated them
    /// and folded any norm offset).
    pub fn with_source(cfg: Config, embed: Matrix, source: Box<dyn LayerSource>, mut final_norm: Vec<f32>, output: Option<Matrix>, threads: usize) -> Result<Model> {
        cfg.validate()?;
        let shape = |m: &Matrix, r: usize, c: usize, n: &str| if m.rows() == r && m.cols() == c { Ok(()) } else { Err(Error::Config(format!("{n} is {}×{}, expected {r}×{c}", m.rows(), m.cols()))) };
        shape(&embed, cfg.vocab, cfg.dim, "embedding")?;
        if source.count() != cfg.layers {
            return Err(Error::Config(format!("{} layers supplied, config says {}", source.count(), cfg.layers)));
        }
        if final_norm.len() != cfg.dim {
            return Err(Error::Config("final norm has the wrong length".into()));
        }
        match (&output, cfg.tie_embeddings) {
            (Some(o), _) => shape(o, cfg.vocab, cfg.dim, "output")?,
            (None, true) => {}
            (None, false) => return Err(Error::Config("no output matrix and embeddings are not tied".into())),
        }
        if cfg.arch.norm_plus_one && !cfg.arch.final_norm_plain {
            final_norm.iter_mut().for_each(|x| *x += 1.0);
        }
        let rotary = cfg.arch.rotary_dim.unwrap_or(cfg.head_dim);
        if rotary == 0 || rotary > cfg.head_dim || !rotary.is_multiple_of(2) {
            return Err(Error::Config(format!("rotary dimension {rotary} must be even and at most the head size {}", cfg.head_dim)));
        }
        let mut freqs: Vec<f32> = rope_freqs(rotary, cfg.rope_theta).into_iter().map(|f| f / cfg.arch.rope_linear_factor).collect();
        if let Some(lr) = &cfg.arch.longrope {
            let factors = if cfg.max_seq > lr.original_max_position { &lr.long } else { &lr.short };
            if factors.len() != freqs.len() {
                return Err(Error::Config(format!("longrope has {} factors, expected {}", factors.len(), freqs.len())));
            }
            freqs.iter_mut().zip(factors).for_each(|(f, d)| *f /= d);
        }
        if let Some(l3) = &cfg.arch.rope_llama3 {
            l3.apply(&mut freqs);
        }
        if let Some(fac) = &cfg.arch.rope_freq_factors {
            if fac.len() != freqs.len() {
                return Err(Error::Config(format!("rope_freqs has {} entries, expected {}", fac.len(), freqs.len())));
            }
            freqs.iter_mut().zip(fac).for_each(|(f, d)| *f /= d);
        }
        let freqs_local = rope_freqs(rotary, cfg.arch.rope_local_theta.unwrap_or(cfg.rope_theta));
        let rope_mscale = cfg.arch.longrope.as_ref().map_or(1.0, |l| l.attention_factor);
        Ok(Model { cfg, embed, source, final_norm, output, threads: threads.max(1), freqs, freqs_local, rope_mscale })
    }

    /// Layer `i` (shared; streamed models load it on demand).
    pub fn layer(&self, i: usize) -> Result<Arc<Layer>> {
        self.source.get(i)
    }

    /// Resident weight bytes.
    pub fn bytes(&self) -> usize {
        self.source.resident_bytes() + self.embed.bytes() + self.output.as_ref().map_or(0, |m| m.bytes())
    }

    /// Runs one new token for each sequence in `slots` through every layer
    /// (each at its own cache position), leaving the final hidden states in
    /// `s.x`. Weight matrices are applied to all sequences at once.
    fn step_batch(&self, caches: &mut [&mut KvCache], items: &[(usize, u32)], s: &mut Scratch) -> Result<()> {
        let c = &self.cfg;
        let bn = items.len();
        // an item's position is its cache's length plus the number of earlier items on the same cache,
        // so one sequence may contribute several consecutive tokens (prompt chunks) to a single pass
        let base: Vec<usize> = caches.iter().map(|k| k.len()).collect();
        let mut seen = vec![0usize; caches.len()];
        let mut positions = Vec::with_capacity(bn);
        for (ci, token) in items {
            let pos = base[*ci] + seen[*ci];
            if pos >= c.max_seq.min(caches[*ci].capacity()) {
                return Err(Error::Context(format!("context is full ({pos} positions)")));
            }
            if *token as usize >= c.vocab {
                return Err(Error::Context(format!("token {token} is outside the vocabulary of {}", c.vocab)));
            }
            positions.push(pos);
            seen[*ci] += 1;
        }
        let (dim, qd, kvd) = (c.dim, c.q_dim(), c.kv_dim());
        for (b, (_, token)) in items.iter().enumerate() {
            let x = &mut s.x[b * dim..(b + 1) * dim];
            self.embed.row(*token as usize, x);
            if let Some(k) = c.arch.embed_scale {
                x.iter_mut().for_each(|v| *v *= k);
            }
            if c.arch.embed_norm {
                s.row2.copy_from_slice(x);
                rmsnorm_plain(x, &s.row2, c.norm_eps);
            }
        }
        let group = c.heads / c.kv_heads;
        let scale = c.arch.attn_scale.unwrap_or(1.0 / (c.head_dim as f32).sqrt());
        for li in 0..self.source.count() {
            let layer = self.source.get(li)?;
            let l = &*layer;
            let local = c.arch.is_local(li);
            let freqs = if local { &self.freqs_local } else { &self.freqs };
            // attention
            for b in 0..bn {
                rmsnorm(&mut s.xb[b * dim..(b + 1) * dim], &s.x[b * dim..(b + 1) * dim], &l.attn_norm, c.norm_eps);
            }
            l.wq.matmul(&s.xb[..bn * dim], bn, &mut s.q[..bn * qd], self.threads);
            l.wk.matmul(&s.xb[..bn * dim], bn, &mut s.k[..bn * kvd], self.threads);
            l.wv.matmul(&s.xb[..bn * dim], bn, &mut s.v[..bn * kvd], self.threads);
            for (bias, buf, width) in [(&l.bq, &mut s.q, qd), (&l.bk, &mut s.k, kvd), (&l.bv, &mut s.v, kvd)] {
                if let Some(bv) = bias {
                    for b in 0..bn {
                        buf[b * width..(b + 1) * width].iter_mut().zip(bv).for_each(|(x, y)| *x += y);
                    }
                }
            }
            for (b, (ci, _)) in items.iter().enumerate() {
                let pos = positions[b];
                let cache: &mut KvCache = &mut *caches[*ci];
                // sliding-window layers see only the most recent `window` positions
                let first = match (local, c.arch.sliding_window) {
                    (true, Some(w)) => (pos + 1).saturating_sub(w),
                    _ => 0,
                };
                let (q, k, v) = (&mut s.q[b * qd..(b + 1) * qd], &mut s.k[b * kvd..(b + 1) * kvd], &s.v[b * kvd..(b + 1) * kvd]);
                if let (Some(qn), Some(kn)) = (&l.q_norm, &l.k_norm) {
                    for h in q.chunks_exact_mut(c.head_dim) {
                        s.row.copy_from_slice(h);
                        rmsnorm(h, &s.row, qn, c.norm_eps);
                    }
                    for h in k.chunks_exact_mut(c.head_dim) {
                        s.row.copy_from_slice(h);
                        rmsnorm(h, &s.row, kn, c.norm_eps);
                    }
                }
                if c.arch.qk_plain_norm {
                    for h in q.chunks_exact_mut(c.head_dim) {
                        s.row.copy_from_slice(h);
                        rmsnorm_plain(h, &s.row, c.norm_eps);
                    }
                    for h in k.chunks_exact_mut(c.head_dim) {
                        s.row.copy_from_slice(h);
                        rmsnorm_plain(h, &s.row, c.norm_eps);
                    }
                }
                if let Some(qs) = c.arch.q_scale {
                    q.iter_mut().for_each(|v| *v *= qs);
                }
                if c.arch.rope_layers.as_ref().is_none_or(|r| r.get(li).copied().unwrap_or(true)) {
                    rope(q, c.heads, c.head_dim, pos, freqs, c.rope_interleaved);
                    rope(k, c.kv_heads, c.head_dim, pos, freqs, c.rope_interleaved);
                    if self.rope_mscale != 1.0 {
                        q.iter_mut().for_each(|v| *v *= self.rope_mscale);
                        k.iter_mut().for_each(|v| *v *= self.rope_mscale);
                    }
                }
                cache.push(li, k, v);
                let n = pos + 1;
                for h in 0..c.heads {
                    let kvh = h / group;
                    let qh = &q[h * c.head_dim..(h + 1) * c.head_dim];
                    let scores = &mut s.scores[..n - first];
                    for (i, sc) in scores.iter_mut().enumerate() {
                        let t = first + i;
                        let raw = match cache.row_f32(li, true, t, kvh) {
                            Some(kr) => dot(qh, kr),
                            None => {
                                cache.read(li, true, t, kvh, &mut s.row);
                                dot(qh, &s.row)
                            }
                        } * scale;
                        *sc = match c.arch.attn_softcap {
                            Some(cap) => cap * (raw / cap).tanh(),
                            None => raw,
                        };
                    }
                    softmax(scores);
                    let out = &mut s.att[b * qd + h * c.head_dim..b * qd + (h + 1) * c.head_dim];
                    out.fill(0.0);
                    for (i, w) in scores.iter().enumerate() {
                        let t = first + i;
                        match cache.row_f32(li, false, t, kvh) {
                            Some(vr) => out.iter_mut().zip(vr).for_each(|(o, x)| *o += w * x),
                            None => {
                                cache.read(li, false, t, kvh, &mut s.row);
                                out.iter_mut().zip(&s.row).for_each(|(o, x)| *o += w * x);
                            }
                        }
                    }
                }
            }
            if let Some(g) = &l.attn_gate {
                // the gate reads the same normalised input the projections did (still in `xb`)
                g.matmul(&s.xb[..bn * dim], bn, &mut s.gate[..bn * qd], self.threads);
                s.att[..bn * qd].iter_mut().zip(&s.gate[..bn * qd]).for_each(|(a, gv)| *a *= 1.0 / (1.0 + (-gv).exp()));
            }
            l.wo.matmul(&s.att[..bn * qd], bn, &mut s.xb[..bn * dim], self.threads);
            for b in 0..bn {
                let xb = &mut s.xb[b * dim..(b + 1) * dim];
                if let Some(pn) = &l.post_attn_norm {
                    s.row2.copy_from_slice(xb);
                    rmsnorm(xb, &s.row2, pn, c.arch.post_norm_eps.unwrap_or(c.norm_eps));
                }
                s.x[b * dim..(b + 1) * dim].iter_mut().zip(xb.iter()).for_each(|(a, v)| *a += v);
            }
            // feed-forward
            for b in 0..bn {
                rmsnorm(&mut s.xb[b * dim..(b + 1) * dim], &s.x[b * dim..(b + 1) * dim], &l.ffn_norm, c.norm_eps);
            }
            l.gate.matmul(&s.xb[..bn * dim], bn, &mut s.hb[..bn * c.ffn], self.threads);
            l.up.matmul(&s.xb[..bn * dim], bn, &mut s.hb2[..bn * c.ffn], self.threads);
            match c.arch.activation {
                Activation::Silu => s.hb[..bn * c.ffn].iter_mut().zip(&s.hb2[..bn * c.ffn]).for_each(|(g, u)| *g = silu(*g) * u),
                Activation::GeluTanh => s.hb[..bn * c.ffn].iter_mut().zip(&s.hb2[..bn * c.ffn]).for_each(|(g, u)| *g = gelu_tanh(*g) * u),
            }
            l.down.matmul(&s.hb[..bn * c.ffn], bn, &mut s.xb[..bn * dim], self.threads);
            for b in 0..bn {
                let xb = &mut s.xb[b * dim..(b + 1) * dim];
                if let Some(pn) = &l.post_ffn_norm {
                    s.row2.copy_from_slice(xb);
                    rmsnorm(xb, &s.row2, pn, c.arch.post_norm_eps.unwrap_or(c.norm_eps));
                }
                s.x[b * dim..(b + 1) * dim].iter_mut().zip(xb.iter()).for_each(|(a, v)| *a += v);
            }
        }
        for (ci, n) in seen.iter().enumerate() {
            for _ in 0..*n {
                caches[ci].commit();
            }
        }
        Ok(())
    }

    /// Output logits for the hidden states in `s.x` at `rows`.
    fn logits_batch(&self, s: &mut Scratch, rows: &[usize]) -> Vec<Vec<f32>> {
        let (dim, vocab) = (self.cfg.dim, self.cfg.vocab);
        let bn = rows.len();
        let mut normed = vec![0.0f32; bn * dim];
        for (i, b) in rows.iter().enumerate() {
            rmsnorm(&mut normed[i * dim..(i + 1) * dim], &s.x[b * dim..(b + 1) * dim], &self.final_norm, self.cfg.norm_eps);
        }
        let mut out = vec![0.0; bn * vocab];
        self.output.as_ref().unwrap_or(&self.embed).matmul(&normed, bn, &mut out, self.threads);
        if let Some(m) = self.cfg.arch.output_multiplier {
            out.iter_mut().for_each(|v| *v *= m);
        }
        if let Some(cap) = self.cfg.arch.logit_softcap {
            out.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
        }
        out.chunks_exact(vocab).map(|c| c.to_vec()).collect()
    }

    /// Feeds `tokens` after whatever the cache holds and returns the logits
    /// requested by `want` (none, the last position, or one per token).
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, want: Want) -> Result<Vec<Vec<f32>>> {
        // prompt tokens go through in chunks: each chunk reads every layer's weights once
        const CHUNK: usize = 64;
        let mut out = Vec::new();
        let mut s = Scratch::new(&self.cfg, CHUNK.min(tokens.len().max(1)));
        let chunks: Vec<&[u32]> = tokens.chunks(CHUNK).collect();
        for (ci, chunk) in chunks.iter().enumerate() {
            let items: Vec<(usize, u32)> = chunk.iter().map(|t| (0, *t)).collect();
            self.step_batch(&mut [&mut *cache], &items, &mut s)?;
            let rows: Vec<usize> = match want {
                Want::None => Vec::new(),
                Want::All => (0..chunk.len()).collect(),
                Want::Last if ci + 1 == chunks.len() => vec![chunk.len() - 1],
                Want::Last => Vec::new(),
            };
            if !rows.is_empty() {
                out.extend(self.logits_batch(&mut s, &rows));
            }
        }
        Ok(out)
    }

    /// Advances several independent sequences by one token each in a single
    /// pass over the weights, returning each sequence's next-token logits.
    /// Equivalent — bit for bit — to calling [`forward`](Self::forward) on
    /// each sequence separately, but the weights are read once.
    pub fn decode_batch(&self, slots: &mut [Slot<'_>]) -> Result<Vec<Vec<f32>>> {
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        let mut s = Scratch::new(&self.cfg, slots.len());
        let items: Vec<(usize, u32)> = slots.iter().enumerate().map(|(i, sl)| (i, sl.token)).collect();
        let mut caches: Vec<&mut KvCache> = slots.iter_mut().map(|sl| &mut *sl.cache).collect();
        self.step_batch(&mut caches, &items, &mut s)?;
        let rows: Vec<usize> = (0..slots.len()).collect();
        Ok(self.logits_batch(&mut s, &rows))
    }
}

/// One sequence's next token to feed, with the cache it extends.
pub struct Slot<'a> {
    pub cache: &'a mut KvCache,
    pub token: u32,
}

struct Scratch {
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    scores: Vec<f32>,
    row: Vec<f32>,
    row2: Vec<f32>,
    gate: Vec<f32>,
}

impl Scratch {
    fn new(c: &Config, batch: usize) -> Scratch {
        Scratch {
            x: vec![0.0; batch * c.dim],
            xb: vec![0.0; batch * c.dim],
            q: vec![0.0; batch * c.q_dim()],
            k: vec![0.0; batch * c.kv_dim()],
            v: vec![0.0; batch * c.kv_dim()],
            att: vec![0.0; batch * c.q_dim()],
            hb: vec![0.0; batch * c.ffn],
            hb2: vec![0.0; batch * c.ffn],
            scores: vec![0.0; c.max_seq],
            row: vec![0.0; c.head_dim],
            row2: vec![0.0; c.dim],
            gate: vec![0.0; if c.arch.gated_attention { batch * c.q_dim() } else { 0 }],
        }
    }
}
