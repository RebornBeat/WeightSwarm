use crate::kv::KvCache;
use crate::matrix::Matrix;
use crate::ops::{dot, gelu_tanh, rmsnorm, rope, rope_freqs, silu, softmax};
use crate::config::Activation;
use crate::{Config, Error, Result};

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
}

pub struct Model {
    pub cfg: Config,
    pub embed: Matrix,
    pub layers: Vec<Layer>,
    pub final_norm: Vec<f32>,
    /// `None` when the embedding matrix is tied to the output.
    pub output: Option<Matrix>,
    pub threads: usize,
    freqs: Vec<f32>,
    freqs_local: Vec<f32>,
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
    pub fn new(cfg: Config, embed: Matrix, mut layers: Vec<Layer>, mut final_norm: Vec<f32>, output: Option<Matrix>, threads: usize) -> Result<Model> {
        cfg.validate()?;
        let shape = |m: &Matrix, r: usize, c: usize, n: &str| if m.rows() == r && m.cols() == c { Ok(()) } else { Err(Error::Config(format!("{n} is {}×{}, expected {r}×{c}", m.rows(), m.cols()))) };
        shape(&embed, cfg.vocab, cfg.dim, "embedding")?;
        if layers.len() != cfg.layers {
            return Err(Error::Config(format!("{} layers supplied, config says {}", layers.len(), cfg.layers)));
        }
        for (i, l) in layers.iter().enumerate() {
            shape(&l.wq, cfg.q_dim(), cfg.dim, &format!("layer {i} wq"))?;
            shape(&l.wk, cfg.kv_dim(), cfg.dim, &format!("layer {i} wk"))?;
            shape(&l.wv, cfg.kv_dim(), cfg.dim, &format!("layer {i} wv"))?;
            shape(&l.wo, cfg.dim, cfg.q_dim(), &format!("layer {i} wo"))?;
            shape(&l.gate, cfg.ffn, cfg.dim, &format!("layer {i} gate"))?;
            shape(&l.up, cfg.ffn, cfg.dim, &format!("layer {i} up"))?;
            shape(&l.down, cfg.dim, cfg.ffn, &format!("layer {i} down"))?;
            if l.attn_norm.len() != cfg.dim || l.ffn_norm.len() != cfg.dim {
                return Err(Error::Config(format!("layer {i} norm weights have the wrong length")));
            }
        }
        if final_norm.len() != cfg.dim {
            return Err(Error::Config("final norm has the wrong length".into()));
        }
        match (&output, cfg.tie_embeddings) {
            (Some(o), _) => shape(o, cfg.vocab, cfg.dim, "output")?,
            (None, true) => {}
            (None, false) => return Err(Error::Config("no output matrix and embeddings are not tied".into())),
        }
        for (i, l) in layers.iter().enumerate() {
            let want = |opt: &Option<Vec<f32>>, len: usize, name: &str, needed: bool| match (opt, needed) {
                (Some(v), true) if v.len() == len => Ok(()),
                (None, false) => Ok(()),
                _ => Err(Error::Config(format!("layer {i}: {name} is {} but the architecture {} it", if opt.is_some() { "present" } else { "missing" }, if needed { "requires" } else { "does not use" }))),
            };
            want(&l.post_attn_norm, cfg.dim, "post-attention norm", cfg.arch.post_norms)?;
            want(&l.post_ffn_norm, cfg.dim, "post-FFN norm", cfg.arch.post_norms)?;
            want(&l.q_norm, cfg.head_dim, "query norm", cfg.arch.qk_norm)?;
            want(&l.k_norm, cfg.head_dim, "key norm", cfg.arch.qk_norm)?;
        }
        if cfg.arch.norm_plus_one {
            // fold the "+1" into the stored weights once, so the forward pass is the same for every family
            let bump = |v: &mut Vec<f32>| v.iter_mut().for_each(|x| *x += 1.0);
            bump(&mut final_norm);
            for l in &mut layers {
                bump(&mut l.attn_norm);
                bump(&mut l.ffn_norm);
                for v in [&mut l.post_attn_norm, &mut l.post_ffn_norm, &mut l.q_norm, &mut l.k_norm].into_iter().flatten() {
                    bump(v);
                }
            }
        }
        let freqs: Vec<f32> = rope_freqs(cfg.head_dim, cfg.rope_theta).into_iter().map(|f| f / cfg.arch.rope_linear_factor).collect();
        let freqs_local = rope_freqs(cfg.head_dim, cfg.arch.rope_local_theta.unwrap_or(cfg.rope_theta));
        Ok(Model { cfg, embed, layers, final_norm, output, threads: threads.max(1), freqs, freqs_local })
    }

    /// Resident weight bytes.
    pub fn bytes(&self) -> usize {
        let l: usize = self.layers.iter().map(|l| [&l.wq, &l.wk, &l.wv, &l.wo, &l.gate, &l.up, &l.down].iter().map(|m| m.bytes()).sum::<usize>()).sum();
        l + self.embed.bytes() + self.output.as_ref().map_or(0, |m| m.bytes())
    }

    /// Runs one new token for each sequence in `slots` through every layer
    /// (each at its own cache position), leaving the final hidden states in
    /// `s.x`. Weight matrices are applied to all sequences at once.
    fn step_batch(&self, slots: &mut [Slot<'_>], s: &mut Scratch) -> Result<()> {
        let c = &self.cfg;
        let bn = slots.len();
        for sl in slots.iter() {
            let pos = sl.cache.len();
            if pos >= c.max_seq.min(sl.cache.capacity()) {
                return Err(Error::Context(format!("context is full ({pos} positions)")));
            }
            if sl.token as usize >= c.vocab {
                return Err(Error::Context(format!("token {} is outside the vocabulary of {}", sl.token, c.vocab)));
            }
        }
        let (dim, qd, kvd) = (c.dim, c.q_dim(), c.kv_dim());
        for (b, sl) in slots.iter().enumerate() {
            let x = &mut s.x[b * dim..(b + 1) * dim];
            self.embed.row(sl.token as usize, x);
            if let Some(k) = c.arch.embed_scale {
                x.iter_mut().for_each(|v| *v *= k);
            }
        }
        let group = c.heads / c.kv_heads;
        let scale = c.arch.attn_scale.unwrap_or(1.0 / (c.head_dim as f32).sqrt());
        for (li, l) in self.layers.iter().enumerate() {
            let local = c.arch.is_local(li);
            let freqs = if local { &self.freqs_local } else { &self.freqs };
            // attention
            for b in 0..bn {
                rmsnorm(&mut s.xb[b * dim..(b + 1) * dim], &s.x[b * dim..(b + 1) * dim], &l.attn_norm, c.norm_eps);
            }
            l.wq.matmul(&s.xb[..bn * dim], bn, &mut s.q[..bn * qd], self.threads);
            l.wk.matmul(&s.xb[..bn * dim], bn, &mut s.k[..bn * kvd], self.threads);
            l.wv.matmul(&s.xb[..bn * dim], bn, &mut s.v[..bn * kvd], self.threads);
            for (b, sl) in slots.iter_mut().enumerate() {
                let pos = sl.cache.len();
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
                rope(q, c.heads, c.head_dim, pos, freqs, c.rope_interleaved);
                rope(k, c.kv_heads, c.head_dim, pos, freqs, c.rope_interleaved);
                sl.cache.push(li, k, v);
                let n = pos + 1;
                for h in 0..c.heads {
                    let kvh = h / group;
                    let qh = &q[h * c.head_dim..(h + 1) * c.head_dim];
                    let scores = &mut s.scores[..n - first];
                    for (i, sc) in scores.iter_mut().enumerate() {
                        let t = first + i;
                        let raw = match sl.cache.row_f32(li, true, t, kvh) {
                            Some(kr) => dot(qh, kr),
                            None => {
                                sl.cache.read(li, true, t, kvh, &mut s.row);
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
                        match sl.cache.row_f32(li, false, t, kvh) {
                            Some(vr) => out.iter_mut().zip(vr).for_each(|(o, x)| *o += w * x),
                            None => {
                                sl.cache.read(li, false, t, kvh, &mut s.row);
                                out.iter_mut().zip(&s.row).for_each(|(o, x)| *o += w * x);
                            }
                        }
                    }
                }
            }
            l.wo.matmul(&s.att[..bn * qd], bn, &mut s.xb[..bn * dim], self.threads);
            for b in 0..bn {
                let xb = &mut s.xb[b * dim..(b + 1) * dim];
                if let Some(pn) = &l.post_attn_norm {
                    s.row2.copy_from_slice(xb);
                    rmsnorm(xb, &s.row2, pn, c.norm_eps);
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
                    rmsnorm(xb, &s.row2, pn, c.norm_eps);
                }
                s.x[b * dim..(b + 1) * dim].iter_mut().zip(xb.iter()).for_each(|(a, v)| *a += v);
            }
        }
        for sl in slots.iter_mut() {
            sl.cache.commit();
        }
        Ok(())
    }

    /// Output logits for the first `bn` hidden states in `s.x`.
    fn logits_batch(&self, s: &mut Scratch, bn: usize) -> Vec<Vec<f32>> {
        let (dim, vocab) = (self.cfg.dim, self.cfg.vocab);
        for b in 0..bn {
            rmsnorm(&mut s.xb[b * dim..(b + 1) * dim], &s.x[b * dim..(b + 1) * dim], &self.final_norm, self.cfg.norm_eps);
        }
        let mut out = vec![0.0; bn * vocab];
        self.output.as_ref().unwrap_or(&self.embed).matmul(&s.xb[..bn * dim], bn, &mut out, self.threads);
        if let Some(cap) = self.cfg.arch.logit_softcap {
            out.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
        }
        out.chunks_exact(vocab).map(|c| c.to_vec()).collect()
    }

    /// Feeds `tokens` after whatever the cache holds and returns the logits
    /// requested by `want` (none, the last position, or one per token).
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, want: Want) -> Result<Vec<Vec<f32>>> {
        let mut s = Scratch::new(&self.cfg, 1);
        let mut out = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            self.step_batch(&mut [Slot { cache: &mut *cache, token: *t }], &mut s)?;
            let last = i + 1 == tokens.len();
            if want == Want::All || (want == Want::Last && last) {
                out.extend(self.logits_batch(&mut s, 1));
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
        self.step_batch(slots, &mut s)?;
        Ok(self.logits_batch(&mut s, slots.len()))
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
        }
    }
}
