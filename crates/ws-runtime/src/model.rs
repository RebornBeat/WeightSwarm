use crate::config::Activation;
use crate::kv::KvCache;
use crate::matrix::Matrix;
use crate::ops::{
    dot, gelu, gelu_tanh, layernorm, rmsnorm, rmsnorm_plain, rope, rope_freqs, silu, softmax,
};
use crate::{Config, Error, Result};
use std::sync::Arc;

/// Per-token final hidden states and logits from one pass.
pub type HiddenAndLogits = (Vec<Vec<f32>>, Vec<Vec<f32>>);

/// One feed-forward expert (a SwiGLU/GeGLU block).
pub struct Expert {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

impl Expert {
    pub fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
}

/// Where the experts of a mixture-of-experts model come from. A streaming source loads only the
/// experts the router picks, keeps the useful ones within a budget, and may read ahead.
pub trait ExpertSource: Send + Sync {
    fn get(&self, layer: usize, expert: usize) -> Result<Arc<Expert>>;
    /// The experts chosen for each token at `layer`, reported after routing so a source can learn
    /// routes and prefetch for the next layer.
    fn observe(&self, _layer: usize, _chosen: &[Vec<usize>]) {}
    /// Bytes of expert weights currently held in memory.
    fn resident_bytes(&self) -> usize;
}

/// Every expert in memory, indexed `[layer][expert]` (`None` for dense layers).
pub struct ResidentExperts(pub Vec<Vec<Arc<Expert>>>);

impl ExpertSource for ResidentExperts {
    fn get(&self, layer: usize, expert: usize) -> Result<Arc<Expert>> {
        self.0
            .get(layer)
            .and_then(|l| l.get(expert))
            .cloned()
            .ok_or_else(|| Error::Config(format!("no expert {expert} in layer {layer}")))
    }
    fn resident_bytes(&self) -> usize {
        self.0.iter().flatten().map(|e| e.bytes()).sum()
    }
}

/// An always-on expert added to the routed ones.
pub struct SharedExpert {
    pub expert: Expert,
    /// `[1, dim]`: the output is scaled by `sigmoid(gate · x)` (Qwen 2 MoE).
    pub gate: Option<Matrix>,
}

pub struct MoeFfn {
    pub layer: usize,
    pub router: Matrix,
    pub experts: Arc<dyn ExpertSource>,
    pub shared: Option<SharedExpert>,
}

pub enum Ffn {
    Dense {
        gate: Matrix,
        up: Matrix,
        down: Matrix,
    },
    /// No gate: `down(act(up(x)))`.
    Plain {
        up: Matrix,
        down: Matrix,
    },
    Moe(MoeFfn),
}

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub wq: Matrix,
    pub wk: Matrix,
    pub wv: Matrix,
    pub wo: Matrix,
    pub ffn_norm: Vec<f32>,
    /// LayerNorm biases (StableLM); `None` for RMS-norm families.
    pub attn_norm_bias: Option<Vec<f32>>,
    pub ffn_norm_bias: Option<Vec<f32>>,
    /// Biases on the attention output and the plain MLP's two projections (Starcoder2, Phi-2).
    pub bo: Option<Vec<f32>>,
    pub b_up: Option<Vec<f32>>,
    pub b_down: Option<Vec<f32>>,
    pub ffn: Ffn,
    /// Norm on the attention output before it joins the residual stream (Gemma 2/3).
    pub post_attn_norm: Option<Vec<f32>>,
    /// Norm on the FFN output before it joins the residual stream (Gemma 2/3).
    pub post_ffn_norm: Option<Vec<f32>>,
    /// Per-head RMS norms on queries and keys (Gemma 3).
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// Biases of those norms, for the shared-weight LayerNorm form (Phi `qk_layernorm`).
    pub q_norm_bias: Option<Vec<f32>>,
    pub k_norm_bias: Option<Vec<f32>>,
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
        self.0
            .get(i)
            .cloned()
            .ok_or_else(|| Error::Config(format!("no layer {i}")))
    }
    fn resident_bytes(&self) -> usize {
        self.0.iter().map(|l| l.bytes()).sum()
    }
}

impl Layer {
    pub fn bytes(&self) -> usize {
        [&self.wq, &self.wk, &self.wv, &self.wo]
            .iter()
            .map(|m| m.bytes())
            .sum::<usize>()
            + match &self.ffn {
                Ffn::Dense { gate, up, down } => gate.bytes() + up.bytes() + down.bytes(),
                Ffn::Plain { up, down } => up.bytes() + down.bytes(),
                Ffn::Moe(m) => {
                    m.router.bytes()
                        + m.shared.as_ref().map_or(0, |s| {
                            s.expert.bytes() + s.gate.as_ref().map_or(0, |g| g.bytes())
                        })
                }
            }
            + 4 * (self.attn_norm.len()
                + self.ffn_norm.len()
                + [
                    &self.post_attn_norm,
                    &self.post_ffn_norm,
                    &self.q_norm,
                    &self.k_norm,
                ]
                .iter()
                .map(|v| v.as_ref().map_or(0, |v| v.len()))
                .sum::<usize>())
    }

    /// Checks every shape against the configuration.
    pub fn validate(&self, cfg: &Config, i: usize) -> Result<()> {
        let shape = |m: &Matrix, r: usize, c: usize, n: &str| {
            if m.rows() == r && m.cols() == c {
                Ok(())
            } else {
                Err(Error::Config(format!(
                    "layer {i} {n} is {}×{}, expected {r}×{c}",
                    m.rows(),
                    m.cols()
                )))
            }
        };
        shape(&self.wq, cfg.q_dim(), cfg.dim, "wq")?;
        shape(&self.wk, cfg.kv_dim(), cfg.dim, "wk")?;
        shape(&self.wv, cfg.kv_dim(), cfg.dim, "wv")?;
        shape(&self.wo, cfg.dim, cfg.q_dim(), "wo")?;
        match (
            &self.ffn,
            cfg.arch
                .moe
                .as_ref()
                .is_some_and(|m| m.layers.get(i).copied().unwrap_or(false)),
        ) {
            (Ffn::Dense { gate, up, down }, false) => {
                shape(gate, cfg.ffn, cfg.dim, "gate")?;
                shape(up, cfg.ffn, cfg.dim, "up")?;
                shape(down, cfg.dim, cfg.ffn, "down")?;
            }
            (Ffn::Plain { up, down }, false) => {
                shape(up, cfg.ffn, cfg.dim, "up")?;
                shape(down, cfg.dim, cfg.ffn, "down")?;
            }
            (Ffn::Moe(m), true) => {
                let moe = cfg.arch.moe.as_ref().expect("checked");
                shape(&m.router, moe.experts, cfg.dim, "router")?;
                if let Some(sh) = &m.shared {
                    let w = moe.shared_ff.ok_or_else(|| {
                        Error::Config(format!(
                            "layer {i} has a shared expert the configuration does not describe"
                        ))
                    })?;
                    shape(&sh.expert.gate, w, cfg.dim, "shared gate")?;
                    shape(&sh.expert.up, w, cfg.dim, "shared up")?;
                    shape(&sh.expert.down, cfg.dim, w, "shared down")?;
                    if let Some(g) = &sh.gate {
                        shape(g, 1, cfg.dim, "shared expert gate")?;
                    }
                } else if moe.shared_ff.is_some() {
                    return Err(Error::Config(format!("layer {i} lacks its shared expert")));
                }
            }
            _ => {
                return Err(Error::Config(format!(
                    "layer {i}: the feed-forward kind does not match the configuration"
                )));
            }
        }
        if self.attn_norm.len() != cfg.dim || self.ffn_norm.len() != cfg.dim {
            return Err(Error::Config(format!(
                "layer {i} norm weights have the wrong length"
            )));
        }
        let want =
            |opt: &Option<Vec<f32>>, len: usize, name: &str, needed: bool| match (opt, needed) {
                (Some(v), true) if v.len() == len => Ok(()),
                (None, false) => Ok(()),
                _ => Err(Error::Config(format!(
                    "layer {i}: {name} is {} but the architecture {} it",
                    if opt.is_some() { "present" } else { "missing" },
                    if needed { "requires" } else { "does not use" }
                ))),
            };
        want(
            &self.post_attn_norm,
            cfg.dim,
            "post-attention norm",
            cfg.arch.post_norms,
        )?;
        want(
            &self.post_ffn_norm,
            cfg.dim,
            "post-FFN norm",
            cfg.arch.post_norms,
        )?;
        want(
            &self.q_norm,
            if cfg.arch.qk_norm_full || cfg.arch.qk_norm_heads {
                cfg.q_dim()
            } else {
                cfg.head_dim
            },
            "query norm",
            cfg.arch.qk_norm,
        )?;
        want(
            &self.k_norm,
            if cfg.arch.qk_norm_full || cfg.arch.qk_norm_heads {
                cfg.kv_dim()
            } else {
                cfg.head_dim
            },
            "key norm",
            cfg.arch.qk_norm,
        )?;
        want(
            &self.q_norm_bias,
            cfg.head_dim,
            "query norm bias",
            cfg.arch.qk_layernorm_shared,
        )?;
        want(
            &self.k_norm_bias,
            cfg.head_dim,
            "key norm bias",
            cfg.arch.qk_layernorm_shared,
        )?;
        match (&self.attn_gate, cfg.arch.gated_attention) {
            (Some(g), true) => shape(g, cfg.q_dim(), cfg.dim, "attention gate")?,
            (None, false) => {}
            _ => {
                return Err(Error::Config(format!(
                    "layer {i}: the attention gate does not match the architecture"
                )));
            }
        }
        for (b, len, name) in [
            (&self.bq, cfg.q_dim(), "query bias"),
            (&self.bk, cfg.kv_dim(), "key bias"),
            (&self.bv, cfg.kv_dim(), "value bias"),
        ] {
            if b.as_ref().is_some_and(|v| v.len() != len) {
                return Err(Error::Config(format!(
                    "layer {i}: {name} has the wrong length"
                )));
            }
        }
        Ok(())
    }

    /// Folds Gemma's "+1" into the norm weights once, so the forward pass is the same for every family.
    pub fn fold_norm_offset(&mut self) {
        let bump = |v: &mut Vec<f32>| v.iter_mut().for_each(|x| *x += 1.0);
        bump(&mut self.attn_norm);
        bump(&mut self.ffn_norm);
        for v in [
            &mut self.post_attn_norm,
            &mut self.post_ffn_norm,
            &mut self.q_norm,
            &mut self.k_norm,
        ]
        .into_iter()
        .flatten()
        {
            bump(v);
        }
    }
}

pub struct Model {
    pub cfg: Config,
    /// Shared by every MoE layer; kept here for memory accounting and statistics.
    pub experts: Option<Arc<dyn ExpertSource>>,
    pub embed: Matrix,
    pub source: Box<dyn LayerSource>,
    pub final_norm: Vec<f32>,
    pub final_norm_bias: Option<Vec<f32>>,
    /// A bias on the output head (Phi-2).
    pub output_bias: Option<Vec<f32>>,
    /// `None` when the embedding matrix is tied to the output.
    pub output: Option<Matrix>,
    pub threads: usize,
    freqs: Vec<f32>,
    freqs_local: Vec<f32>,
    /// Multiplier applied to rotated queries and keys (LongRoPE attention scaling).
    rope_mscale: f32,
    /// Skip the first layer's input norm (EAGLE draft layers have none).
    pub skip_first_attn_norm: bool,
    /// `forward_from_embeddings` returns the residual stream as it is, without the final norm (EAGLE).
    pub raw_output: bool,
}

/// Per-token concatenated layer features and per-token logits.
pub type FeaturesAndLogits = (Vec<Vec<f32>>, Vec<Vec<f32>>);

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
    pub fn new(
        cfg: Config,
        embed: Matrix,
        mut layers: Vec<Layer>,
        final_norm: Vec<f32>,
        output: Option<Matrix>,
        threads: usize,
    ) -> Result<Model> {
        if layers.len() != cfg.layers {
            return Err(Error::Config(format!(
                "{} layers supplied, config says {}",
                layers.len(),
                cfg.layers
            )));
        }
        cfg.validate()?;
        for (i, l) in layers.iter().enumerate() {
            l.validate(&cfg, i)?;
        }
        if cfg.arch.norm_plus_one {
            layers.iter_mut().for_each(Layer::fold_norm_offset);
        }
        Model::with_source(
            cfg,
            embed,
            Box::new(Resident(layers.into_iter().map(Arc::new).collect())),
            final_norm,
            output,
            threads,
        )
    }

    /// A model whose layers come from `source` (which must already have validated them
    /// and folded any norm offset).
    pub fn with_source(
        cfg: Config,
        embed: Matrix,
        source: Box<dyn LayerSource>,
        mut final_norm: Vec<f32>,
        output: Option<Matrix>,
        threads: usize,
    ) -> Result<Model> {
        cfg.validate()?;
        let shape = |m: &Matrix, r: usize, c: usize, n: &str| {
            if m.rows() == r && m.cols() == c {
                Ok(())
            } else {
                Err(Error::Config(format!(
                    "{n} is {}×{}, expected {r}×{c}",
                    m.rows(),
                    m.cols()
                )))
            }
        };
        shape(&embed, cfg.vocab, cfg.dim, "embedding")?;
        if source.count() != cfg.layers {
            return Err(Error::Config(format!(
                "{} layers supplied, config says {}",
                source.count(),
                cfg.layers
            )));
        }
        if final_norm.len() != cfg.dim {
            return Err(Error::Config("final norm has the wrong length".into()));
        }
        match (&output, cfg.tie_embeddings) {
            (Some(o), _) => shape(o, cfg.vocab, cfg.dim, "output")?,
            (None, true) => {}
            (None, false) => {
                return Err(Error::Config(
                    "no output matrix and embeddings are not tied".into(),
                ));
            }
        }
        if cfg.arch.norm_plus_one && !cfg.arch.final_norm_plain {
            final_norm.iter_mut().for_each(|x| *x += 1.0);
        }
        let rotary = cfg.arch.rotary_dim.unwrap_or(cfg.head_dim);
        if rotary == 0 || rotary > cfg.head_dim || !rotary.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "rotary dimension {rotary} must be even and at most the head size {}",
                cfg.head_dim
            )));
        }
        let mut freqs: Vec<f32> = rope_freqs(rotary, cfg.rope_theta)
            .into_iter()
            .map(|f| f / cfg.arch.rope_linear_factor)
            .collect();
        if let Some(lr) = &cfg.arch.longrope {
            let factors = if cfg.max_seq > lr.original_max_position {
                &lr.long
            } else {
                &lr.short
            };
            if factors.len() != freqs.len() {
                return Err(Error::Config(format!(
                    "longrope has {} factors, expected {}",
                    factors.len(),
                    freqs.len()
                )));
            }
            freqs.iter_mut().zip(factors).for_each(|(f, d)| *f /= d);
        }
        if let Some(l3) = &cfg.arch.rope_llama3 {
            l3.apply(&mut freqs);
        }
        if let Some(fac) = &cfg.arch.rope_freq_factors {
            if fac.len() != freqs.len() {
                return Err(Error::Config(format!(
                    "rope_freqs has {} entries, expected {}",
                    fac.len(),
                    freqs.len()
                )));
            }
            freqs.iter_mut().zip(fac).for_each(|(f, d)| *f /= d);
        }
        let freqs_local = rope_freqs(rotary, cfg.arch.rope_local_theta.unwrap_or(cfg.rope_theta));
        let rope_mscale = cfg
            .arch
            .longrope
            .as_ref()
            .map_or(1.0, |l| l.attention_factor);
        Ok(Model {
            cfg,
            experts: None,
            embed,
            source,
            final_norm,
            final_norm_bias: None,
            output_bias: None,
            output,
            threads: threads.max(1),
            freqs,
            freqs_local,
            rope_mscale,
            skip_first_attn_norm: false,
            raw_output: false,
        })
    }

    /// Attaches the model's expert store (for memory accounting).
    pub fn with_experts(mut self, experts: Arc<dyn ExpertSource>) -> Model {
        self.experts = Some(experts);
        self
    }

    /// Layer `i` (shared; streamed models load it on demand).
    pub fn layer(&self, i: usize) -> Result<Arc<Layer>> {
        self.source.get(i)
    }

    /// Resident weight bytes.
    pub fn bytes(&self) -> usize {
        self.source.resident_bytes()
            + self.experts.as_ref().map_or(0, |e| e.resident_bytes())
            + self.embed.bytes()
            + self.output.as_ref().map_or(0, |m| m.bytes())
    }

    /// Runs one new token for each sequence in `slots` through every layer
    /// (each at its own cache position), leaving the final hidden states in
    /// `s.x`. Weight matrices are applied to all sequences at once.
    fn step_batch(
        &self,
        caches: &mut [&mut KvCache],
        items: &[(usize, u32)],
        s: &mut Scratch,
        depth: usize,
        tree: Option<&TreeShape>,
    ) -> Result<()> {
        let c = &self.cfg;
        let bn = items.len();
        // an item's position is its cache's length plus the number of earlier items on the same cache,
        // so one sequence may contribute several consecutive tokens (prompt chunks) to a single pass
        let base: Vec<usize> = caches.iter().map(|k| k.len()).collect();
        let mut seen = vec![0usize; caches.len()];
        let mut positions = Vec::with_capacity(bn);
        for (b, (ci, token)) in items.iter().enumerate() {
            // the cache slot this item's key/value lands in; in a token tree the position the model
            // sees (rotary phase, sliding window) is the node's depth instead
            let slot = base[*ci] + seen[*ci];
            if slot >= c.max_seq.min(caches[*ci].capacity()) {
                return Err(Error::Context(format!(
                    "context is full ({slot} positions)"
                )));
            }
            let pos = match tree {
                Some(t) => base[*ci] + t.depth[b],
                None => slot,
            };
            if *token as usize >= c.vocab {
                return Err(Error::Context(format!(
                    "token {token} is outside the vocabulary of {}",
                    c.vocab
                )));
            }
            positions.push(pos);
            seen[*ci] += 1;
        }
        let (dim, qd, kvd) = (c.dim, c.q_dim(), c.kv_dim());
        let injected = s.inject.take();
        if let Some(rows) = &injected {
            s.x[..rows.len()].copy_from_slice(rows);
        }
        for (b, (_, token)) in items.iter().enumerate() {
            if injected.is_some() {
                break;
            }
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
        let scale = c
            .arch
            .attn_scale
            .unwrap_or(1.0 / (c.head_dim as f32).sqrt());
        for li in 0..depth.min(self.source.count()) {
            let layer = self.source.get(li)?;
            let l = &*layer;
            let local = c.arch.is_local(li);
            let freqs = if local {
                &self.freqs_local
            } else {
                &self.freqs
            };
            // attention
            for b in 0..bn {
                if li == 0 && self.skip_first_attn_norm {
                    s.xb[b * dim..(b + 1) * dim].copy_from_slice(&s.x[b * dim..(b + 1) * dim]);
                } else {
                    pre_norm(
                        c,
                        &mut s.xb[b * dim..(b + 1) * dim],
                        &s.x[b * dim..(b + 1) * dim],
                        &l.attn_norm,
                        l.attn_norm_bias.as_deref(),
                    );
                }
            }
            l.wq.matmul(&s.xb[..bn * dim], bn, &mut s.q[..bn * qd], self.threads);
            l.wk.matmul(&s.xb[..bn * dim], bn, &mut s.k[..bn * kvd], self.threads);
            l.wv.matmul(&s.xb[..bn * dim], bn, &mut s.v[..bn * kvd], self.threads);
            for (bias, buf, width) in [
                (&l.bq, &mut s.q, qd),
                (&l.bk, &mut s.k, kvd),
                (&l.bv, &mut s.v, kvd),
            ] {
                if let Some(bv) = bias {
                    for b in 0..bn {
                        buf[b * width..(b + 1) * width]
                            .iter_mut()
                            .zip(bv)
                            .for_each(|(x, y)| *x += y);
                    }
                }
            }
            if let Some(cl) = c.arch.clip_qkv {
                for buf in [
                    &mut s.q[..bn * qd],
                    &mut s.k[..bn * kvd],
                    &mut s.v[..bn * kvd],
                ] {
                    buf.iter_mut().for_each(|x| *x = x.clamp(-cl, cl));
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
                let (q, k, v) = (
                    &mut s.q[b * qd..(b + 1) * qd],
                    &mut s.k[b * kvd..(b + 1) * kvd],
                    &s.v[b * kvd..(b + 1) * kvd],
                );
                if let (Some(qn), Some(kn)) = (&l.q_norm, &l.k_norm) {
                    if c.arch.qk_norm_full {
                        // one norm over the whole projection, before it is split into heads
                        let (qc, kc) = (q.to_vec(), k.to_vec());
                        rmsnorm(q, &qc, qn, c.norm_eps);
                        rmsnorm(k, &kc, kn, c.norm_eps);
                    }
                    if c.arch.qk_norm_heads {
                        // a LayerNorm per head, each with its own weights
                        for (hi, h) in q.chunks_exact_mut(c.head_dim).enumerate() {
                            s.row.copy_from_slice(h);
                            layernorm(
                                h,
                                &s.row,
                                &qn[hi * c.head_dim..(hi + 1) * c.head_dim],
                                None,
                                c.norm_eps,
                            );
                        }
                        for (hi, h) in k.chunks_exact_mut(c.head_dim).enumerate() {
                            s.row.copy_from_slice(h);
                            layernorm(
                                h,
                                &s.row,
                                &kn[hi * c.head_dim..(hi + 1) * c.head_dim],
                                None,
                                c.norm_eps,
                            );
                        }
                    }
                    if c.arch.qk_layernorm_shared {
                        // the same LayerNorm (weight and bias) over every head
                        for h in q.chunks_exact_mut(c.head_dim) {
                            s.row.copy_from_slice(h);
                            layernorm(h, &s.row, qn, l.q_norm_bias.as_deref(), c.norm_eps);
                        }
                        for h in k.chunks_exact_mut(c.head_dim) {
                            s.row.copy_from_slice(h);
                            layernorm(h, &s.row, kn, l.k_norm_bias.as_deref(), c.norm_eps);
                        }
                    }
                    for h in q.chunks_exact_mut(c.head_dim).filter(|_| {
                        !c.arch.qk_norm_full && !c.arch.qk_norm_heads && !c.arch.qk_layernorm_shared
                    }) {
                        s.row.copy_from_slice(h);
                        rmsnorm(h, &s.row, qn, c.norm_eps);
                    }
                    for h in k.chunks_exact_mut(c.head_dim).filter(|_| {
                        !c.arch.qk_norm_full && !c.arch.qk_norm_heads && !c.arch.qk_layernorm_shared
                    }) {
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
                if c.arch
                    .rope_layers
                    .as_ref()
                    .is_none_or(|r| r.get(li).copied().unwrap_or(true))
                {
                    rope(q, c.heads, c.head_dim, pos, freqs, c.rope_interleaved);
                    rope(k, c.kv_heads, c.head_dim, pos, freqs, c.rope_interleaved);
                    if self.rope_mscale != 1.0 {
                        q.iter_mut().for_each(|v| *v *= self.rope_mscale);
                        k.iter_mut().for_each(|v| *v *= self.rope_mscale);
                    }
                }
                cache.push(li, k, v);
                let n = pos + 1;
                // In a token tree an item attends to the cache prefix and to its own ancestors only, in
                // position order, so its scores are summed exactly as if that branch had run alone.
                let visible: Option<&[usize]> = tree.map(|t| {
                    s.slots.clear();
                    s.slots.extend(first..base[*ci]);
                    s.slots.extend(
                        t.anc[b]
                            .iter()
                            .filter(|a| base[*ci] + t.depth[**a] >= first)
                            .map(|a| base[*ci] + a),
                    );
                    &s.slots[..]
                });
                let n_att = visible.map_or(n - first, <[usize]>::len);
                for h in 0..c.heads {
                    let kvh = h / group;
                    let qh = &q[h * c.head_dim..(h + 1) * c.head_dim];
                    let scores = &mut s.scores[..n_att];
                    if cache.tiled_keys() && visible.is_none() {
                        // 8 positions per pass from the tiled keys; the scale and soft-cap follow below
                        cache.tile_scores(li, kvh, qh, first, n, scores);
                    }
                    for (i, sc) in scores.iter_mut().enumerate() {
                        let t = visible.map_or(first + i, |v| v[i]);
                        let raw = if cache.tiled_keys() {
                            if visible.is_none() {
                                *sc
                            } else {
                                cache.tile_score(li, kvh, qh, t)
                            }
                        } else {
                            match cache.row_f32(li, true, t, kvh) {
                                Some(kr) => dot(qh, kr),
                                None => {
                                    cache.read(li, true, t, kvh, &mut s.row);
                                    dot(qh, &s.row)
                                }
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
                        let t = visible.map_or(first + i, |v| v[i]);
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
                s.att[..bn * qd]
                    .iter_mut()
                    .zip(&s.gate[..bn * qd])
                    .for_each(|(a, gv)| *a *= 1.0 / (1.0 + (-gv).exp()));
            }
            l.wo.matmul(&s.att[..bn * qd], bn, &mut s.xb[..bn * dim], self.threads);
            if let Some(bo) = &l.bo {
                s.xb[..bn * dim]
                    .chunks_exact_mut(dim)
                    .for_each(|row| row.iter_mut().zip(bo).for_each(|(x, y)| *x += y));
            }
            if c.arch.parallel_residual {
                // attention and feed-forward both read the block's input: norm it for the feed-forward now
                for b in 0..bn {
                    pre_norm(
                        c,
                        &mut s.pnorm[b * dim..(b + 1) * dim],
                        &s.x[b * dim..(b + 1) * dim],
                        &l.ffn_norm,
                        l.ffn_norm_bias.as_deref(),
                    );
                }
            }
            for b in 0..bn {
                let xb = &mut s.xb[b * dim..(b + 1) * dim];
                if let Some(pn) = &l.post_attn_norm {
                    s.row2.copy_from_slice(xb);
                    rmsnorm(xb, &s.row2, pn, c.arch.post_norm_eps.unwrap_or(c.norm_eps));
                }
                let rs = c.arch.residual_scale.unwrap_or(1.0);
                s.x[b * dim..(b + 1) * dim]
                    .iter_mut()
                    .zip(xb.iter())
                    .for_each(|(a, v)| *a += v * rs);
            }
            // feed-forward
            if c.arch.parallel_residual {
                s.xb[..bn * dim].copy_from_slice(&s.pnorm[..bn * dim]);
            } else {
                for b in 0..bn {
                    pre_norm(
                        c,
                        &mut s.xb[b * dim..(b + 1) * dim],
                        &s.x[b * dim..(b + 1) * dim],
                        &l.ffn_norm,
                        l.ffn_norm_bias.as_deref(),
                    );
                }
            }
            match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    gate.matmul(&s.xb[..bn * dim], bn, &mut s.hb[..bn * c.ffn], self.threads);
                    up.matmul(
                        &s.xb[..bn * dim],
                        bn,
                        &mut s.hb2[..bn * c.ffn],
                        self.threads,
                    );
                    activate(
                        c.arch.activation,
                        &mut s.hb[..bn * c.ffn],
                        &s.hb2[..bn * c.ffn],
                    );
                    down.matmul(&s.hb[..bn * c.ffn], bn, &mut s.xb[..bn * dim], self.threads);
                }
                Ffn::Plain { up, down } => {
                    up.matmul(&s.xb[..bn * dim], bn, &mut s.hb[..bn * c.ffn], self.threads);
                    if let Some(bu) = &l.b_up {
                        s.hb[..bn * c.ffn]
                            .chunks_exact_mut(c.ffn)
                            .for_each(|row| row.iter_mut().zip(bu).for_each(|(x, y)| *x += y));
                    }
                    activate_plain(c.arch.activation, &mut s.hb[..bn * c.ffn]);
                    down.matmul(&s.hb[..bn * c.ffn], bn, &mut s.xb[..bn * dim], self.threads);
                    if let Some(bd) = &l.b_down {
                        s.xb[..bn * dim]
                            .chunks_exact_mut(dim)
                            .for_each(|row| row.iter_mut().zip(bd).for_each(|(x, y)| *x += y));
                    }
                }
                Ffn::Moe(m) => self.moe_forward(m, bn, &mut s.xb[..bn * dim])?,
            }
            for b in 0..bn {
                let xb = &mut s.xb[b * dim..(b + 1) * dim];
                if let Some(pn) = &l.post_ffn_norm {
                    s.row2.copy_from_slice(xb);
                    rmsnorm(xb, &s.row2, pn, c.arch.post_norm_eps.unwrap_or(c.norm_eps));
                }
                let rs = c.arch.residual_scale.unwrap_or(1.0);
                s.x[b * dim..(b + 1) * dim]
                    .iter_mut()
                    .zip(xb.iter())
                    .for_each(|(a, v)| *a += v * rs);
            }
            if let Some(k) = s.capture.iter().position(|&id| id == li) {
                let width = s.capture.len() * dim;
                if s.captured.len() < bn * width {
                    s.captured.resize(bn * width, 0.0);
                }
                for b in 0..bn {
                    s.captured[b * width + k * dim..b * width + (k + 1) * dim]
                        .copy_from_slice(&s.x[b * dim..(b + 1) * dim]);
                }
            }
        }
        for (ci, n) in seen.iter().enumerate() {
            for _ in 0..*n {
                caches[ci].commit();
            }
        }
        Ok(())
    }

    /// The routed (and shared) feed-forward of a mixture-of-experts layer. `x` holds the `bn` normalised
    /// token vectors on entry and the block's output on return. Tokens that chose the same expert are
    /// processed together, so each expert's weights are decoded once per pass.
    fn moe_forward(&self, m: &MoeFfn, bn: usize, x: &mut [f32]) -> Result<()> {
        let c = &self.cfg;
        let moe = c
            .arch
            .moe
            .as_ref()
            .expect("a MoE layer implies a MoE configuration");
        let dim = c.dim;
        let mut logits = vec![0f32; bn * moe.experts];
        m.router.matmul(x, bn, &mut logits, self.threads);
        // route: softmax over all experts, keep the top-k, optionally renormalise
        let mut picks: Vec<Vec<(usize, f32)>> = Vec::with_capacity(bn);
        for l in logits.chunks_exact_mut(moe.experts) {
            softmax(l);
            let mut idx: Vec<usize> = (0..moe.experts).collect();
            idx.sort_by(|a, b| l[*b].total_cmp(&l[*a]).then(a.cmp(b)));
            idx.truncate(moe.top_k);
            let total: f32 = idx.iter().map(|i| l[*i]).sum();
            picks.push(
                idx.iter()
                    .map(|i| (*i, if moe.norm_topk { l[*i] / total } else { l[*i] }))
                    .collect(),
            );
        }
        m.experts.observe(
            m.layer,
            &picks
                .iter()
                .map(|p| p.iter().map(|(e, _)| *e).collect())
                .collect::<Vec<Vec<usize>>>(),
        );
        let mut acc = vec![0f32; bn * dim];
        let mut by_expert: std::collections::BTreeMap<usize, Vec<(usize, f32)>> =
            Default::default();
        for (b, p) in picks.iter().enumerate() {
            for (e, w) in p {
                by_expert.entry(*e).or_default().push((b, *w));
            }
        }
        for (e, tokens) in by_expert {
            let ex = m.experts.get(m.layer, e)?;
            let n = tokens.len();
            let mut xs = vec![0f32; n * dim];
            for (i, (b, _)) in tokens.iter().enumerate() {
                xs[i * dim..(i + 1) * dim].copy_from_slice(&x[b * dim..(b + 1) * dim]);
            }
            let out = self.run_expert(&ex, &xs, n);
            for (i, (b, w)) in tokens.iter().enumerate() {
                acc[b * dim..(b + 1) * dim]
                    .iter_mut()
                    .zip(&out[i * dim..(i + 1) * dim])
                    .for_each(|(a, v)| *a += w * v);
            }
        }
        if let Some(sh) = &m.shared {
            let out = self.run_expert(&sh.expert, x, bn);
            let scale: Vec<f32> = match &sh.gate {
                Some(g) => {
                    let mut gl = vec![0f32; bn];
                    g.matmul(x, bn, &mut gl, self.threads);
                    gl.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect()
                }
                None => vec![1.0; bn],
            };
            for b in 0..bn {
                acc[b * dim..(b + 1) * dim]
                    .iter_mut()
                    .zip(&out[b * dim..(b + 1) * dim])
                    .for_each(|(a, v)| *a += scale[b] * v);
            }
        }
        x.copy_from_slice(&acc);
        Ok(())
    }

    fn run_expert(&self, ex: &Expert, xs: &[f32], n: usize) -> Vec<f32> {
        let ff = ex.gate.rows();
        let mut h = vec![0f32; n * ff];
        let mut u = vec![0f32; n * ff];
        ex.gate.matmul(xs, n, &mut h, self.threads);
        ex.up.matmul(xs, n, &mut u, self.threads);
        activate(self.cfg.arch.activation, &mut h, &u);
        let mut out = vec![0f32; n * self.cfg.dim];
        ex.down.matmul(&h, n, &mut out, self.threads);
        out
    }

    /// Output logits for the hidden states in `s.x` at `rows`.
    fn logits_batch(&self, s: &mut Scratch, rows: &[usize]) -> Vec<Vec<f32>> {
        self.logits_and_hidden(s, rows).1
    }

    /// The final-normed hidden states in `s.x` at `rows` and the logits the output head gives them.
    fn logits_and_hidden(&self, s: &mut Scratch, rows: &[usize]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let dim = self.cfg.dim;
        let bn = rows.len();
        let mut normed = vec![0.0f32; bn * dim];
        for (i, b) in rows.iter().enumerate() {
            norm(
                &self.cfg,
                &mut normed[i * dim..(i + 1) * dim],
                &s.x[b * dim..(b + 1) * dim],
                &self.final_norm,
                self.final_norm_bias.as_deref(),
            );
        }
        let out = self.apply_head(&normed, bn);
        (
            normed.chunks_exact(dim).map(|c| c.to_vec()).collect(),
            out.chunks_exact(self.cfg.vocab)
                .map(|c| c.to_vec())
                .collect(),
        )
    }

    /// The output head (matrix, bias, multiplier, soft-cap) applied to `bn` final-normed hidden states.
    fn apply_head(&self, normed: &[f32], bn: usize) -> Vec<f32> {
        let vocab = self.cfg.vocab;
        let mut out = vec![0.0; bn * vocab];
        self.output
            .as_ref()
            .unwrap_or(&self.embed)
            .matmul(normed, bn, &mut out, self.threads);
        if let Some(bias) = &self.output_bias {
            out.chunks_exact_mut(vocab)
                .for_each(|row| row.iter_mut().zip(bias).for_each(|(o, b)| *o += b));
        }
        if let Some(m) = self.cfg.arch.output_multiplier {
            out.iter_mut().for_each(|v| *v *= m);
        }
        if let Some(cap) = self.cfg.arch.logit_softcap {
            out.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
        }
        out
    }

    /// Logits for one final-normed hidden state, as a draft head or other feature consumer produces it.
    pub fn logits_of_hidden(&self, normed: &[f32]) -> Vec<f32> {
        self.apply_head(normed, 1)
    }

    /// The gradient of a loss with respect to a final-normed hidden state, given the loss's gradient
    /// with respect to the *logits* `logits` produced from it: backpropagates through the soft-cap and
    /// multiplier, then through the output matrix (`Σ_v dlogit_v · row_v`).
    pub fn head_backward(&self, logits: &[f32], dlogits: &[f32], out: &mut [f32]) {
        let dim = self.cfg.dim;
        out.iter_mut().for_each(|o| *o = 0.0);
        let mult = self.cfg.arch.output_multiplier.unwrap_or(1.0);
        let m = self.output.as_ref().unwrap_or(&self.embed);
        let mut row = vec![0f32; dim];
        for (v, (&dl, &l)) in dlogits.iter().zip(logits).enumerate() {
            let through_cap = match self.cfg.arch.logit_softcap {
                Some(cap) => 1.0 - (l / cap) * (l / cap),
                None => 1.0,
            };
            let g = dl * mult * through_cap;
            if g == 0.0 {
                continue;
            }
            m.row(v, &mut row);
            out.iter_mut().zip(&row).for_each(|(o, r)| *o += g * r);
        }
    }

    /// Logits for every token plus, for each token, the residual stream after each layer in `layer_ids`
    /// (concatenated in that order; the pre-final-norm values a block-diffusion drafter reads).
    pub fn forward_features(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        layer_ids: &[usize],
    ) -> Result<FeaturesAndLogits> {
        const CHUNK: usize = 64;
        if let Some(bad) = layer_ids.iter().find(|i| **i >= self.cfg.layers) {
            return Err(Error::Context(format!(
                "layer {bad} does not exist (the model has {})",
                self.cfg.layers
            )));
        }
        let dim = self.cfg.dim;
        let width = layer_ids.len() * dim;
        let (mut feats, mut logits) = (
            Vec::with_capacity(tokens.len()),
            Vec::with_capacity(tokens.len()),
        );
        let mut s = Scratch::new(&self.cfg, CHUNK.min(tokens.len().max(1)));
        s.capture = layer_ids.to_vec();
        for chunk in tokens.chunks(CHUNK) {
            let items: Vec<(usize, u32)> = chunk.iter().map(|t| (0, *t)).collect();
            self.step_batch(&mut [&mut *cache], &items, &mut s, usize::MAX, None)?;
            for b in 0..chunk.len() {
                feats.push(s.captured[b * width..(b + 1) * width].to_vec());
            }
            let rows: Vec<usize> = (0..chunk.len()).collect();
            let (_, l) = self.logits_and_hidden(&mut s, &rows);
            logits.extend(l);
        }
        Ok((feats, logits))
    }

    /// Like [`forward`](Self::forward) with logits for every token, and the final-normed hidden state of
    /// each too (what draft heads read), from the same pass.
    pub fn forward_with_hidden(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
    ) -> Result<HiddenAndLogits> {
        const CHUNK: usize = 64;
        let (mut hidden, mut logits) = (Vec::new(), Vec::new());
        let mut s = Scratch::new(&self.cfg, CHUNK.min(tokens.len().max(1)));
        for chunk in tokens.chunks(CHUNK) {
            let items: Vec<(usize, u32)> = chunk.iter().map(|t| (0, *t)).collect();
            self.step_batch(&mut [&mut *cache], &items, &mut s, usize::MAX, None)?;
            let rows: Vec<usize> = (0..chunk.len()).collect();
            let (h, l) = self.logits_and_hidden(&mut s, &rows);
            hidden.extend(h);
            logits.extend(l);
        }
        Ok((hidden, logits))
    }

    /// Feeds `tokens` after whatever the cache holds and returns the logits
    /// requested by `want` (none, the last position, or one per token).
    pub fn forward(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        want: Want,
    ) -> Result<Vec<Vec<f32>>> {
        self.forward_depth(tokens, cache, want, usize::MAX)
    }

    /// Like [`forward`](Self::forward) but runs only the first `depth` layers before the output head
    /// (early exit). The cache fills only those layers, so it must not be shared with a full-depth run.
    pub fn forward_depth(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        want: Want,
        depth: usize,
    ) -> Result<Vec<Vec<f32>>> {
        // prompt tokens go through in chunks: each chunk reads every layer's weights once
        const CHUNK: usize = 64;
        let mut out = Vec::new();
        let mut s = Scratch::new(&self.cfg, CHUNK.min(tokens.len().max(1)));
        let chunks: Vec<&[u32]> = tokens.chunks(CHUNK).collect();
        for (ci, chunk) in chunks.iter().enumerate() {
            let items: Vec<(usize, u32)> = chunk.iter().map(|t| (0, *t)).collect();
            self.step_batch(&mut [&mut *cache], &items, &mut s, depth, None)?;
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

    /// Feeds a token *tree* after whatever the cache holds in a single pass and returns the logits of
    /// every node. Node `i` follows node `parents[i]` (`usize::MAX`: the cache end), which must precede
    /// it. A node sees the cache and its own ancestors, at positions given by its depth, so each branch
    /// gets exactly the logits it would get if it were fed alone. The cache afterwards holds all nodes in
    /// index order; keep the accepted branch with [`KvCache::keep_path`].
    pub fn forward_tree(
        &self,
        tokens: &[u32],
        parents: &[usize],
        cache: &mut KvCache,
    ) -> Result<Vec<Vec<f32>>> {
        let mut pass = self.forward_tree_lazy(tokens, parents, cache)?;
        let all: Vec<usize> = (0..tokens.len()).collect();
        Ok(pass.logits(&all))
    }

    /// Like [`forward_tree`](Self::forward_tree) but stops before the output head: the head (as costly as a
    /// quarter to a half of the whole model for large vocabularies) is applied only to the nodes the caller
    /// asks for. A tree is mostly branches that are never followed, so this is where its cost is saved.
    pub fn forward_tree_lazy(
        &self,
        tokens: &[u32],
        parents: &[usize],
        cache: &mut KvCache,
    ) -> Result<TreePass<'_>> {
        if tokens.len() != parents.len() {
            return Err(Error::Context(format!(
                "{} tokens but {} parents",
                tokens.len(),
                parents.len()
            )));
        }
        let mut s = Scratch::new(&self.cfg, tokens.len().max(1));
        if !tokens.is_empty() {
            let shape = TreeShape::new(parents)?;
            let items: Vec<(usize, u32)> = tokens.iter().map(|t| (0, *t)).collect();
            self.step_batch(&mut [&mut *cache], &items, &mut s, usize::MAX, Some(&shape))?;
        }
        Ok(TreePass {
            model: self,
            s,
            nodes: tokens.len(),
        })
    }

    /// The final-normed hidden state (the input of the output head) of every token fed, for draft
    /// heads, route predictors and other consumers of the model's internal features.
    pub fn forward_hidden(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<Vec<f32>>> {
        const CHUNK: usize = 64;
        let dim = self.cfg.dim;
        let mut out = Vec::with_capacity(tokens.len());
        let mut s = Scratch::new(&self.cfg, CHUNK.min(tokens.len().max(1)));
        for chunk in tokens.chunks(CHUNK) {
            let items: Vec<(usize, u32)> = chunk.iter().map(|t| (0, *t)).collect();
            self.step_batch(&mut [&mut *cache], &items, &mut s, usize::MAX, None)?;
            for b in 0..chunk.len() {
                let mut h = vec![0f32; dim];
                if self.raw_output {
                    h.copy_from_slice(&s.x[b * dim..(b + 1) * dim]);
                } else {
                    norm(
                        &self.cfg,
                        &mut h,
                        &s.x[b * dim..(b + 1) * dim],
                        &self.final_norm,
                        self.final_norm_bias.as_deref(),
                    );
                }
                out.push(h);
            }
        }
        Ok(out)
    }

    /// Writes the embedding the model gives `token` (scale and norm included) into `out`.
    pub fn embed_token(&self, token: u32, out: &mut [f32]) {
        let c = &self.cfg;
        self.embed.row(token as usize, out);
        if let Some(k) = c.arch.embed_scale {
            out.iter_mut().for_each(|v| *v *= k);
        }
        if c.arch.embed_norm {
            let tmp = out.to_vec();
            rmsnorm_plain(out, &tmp, c.norm_eps);
        }
    }

    /// Runs the layers on `rows` (`n × dim`, one row per position) instead of token embeddings, appending to
    /// `cache`, and returns the final-normed hidden state of every row. This is how a multi-token-prediction
    /// head's own decoder layer is driven.
    pub fn forward_from_embeddings(
        &self,
        rows: &[f32],
        cache: &mut KvCache,
    ) -> Result<Vec<Vec<f32>>> {
        const CHUNK: usize = 64;
        let dim = self.cfg.dim;
        if rows.is_empty() || !rows.len().is_multiple_of(dim) {
            return Err(Error::Context(format!(
                "expected a whole number of {dim}-wide rows, got {} values",
                rows.len()
            )));
        }
        let n = rows.len() / dim;
        let mut out = Vec::with_capacity(n);
        let mut s = Scratch::new(&self.cfg, CHUNK.min(n));
        for chunk in rows.chunks(CHUNK * dim) {
            let m = chunk.len() / dim;
            s.inject = Some(chunk.to_vec());
            let items: Vec<(usize, u32)> = (0..m).map(|_| (0, 0)).collect();
            self.step_batch(&mut [&mut *cache], &items, &mut s, usize::MAX, None)?;
            for b in 0..m {
                let mut h = vec![0f32; dim];
                norm(
                    &self.cfg,
                    &mut h,
                    &s.x[b * dim..(b + 1) * dim],
                    &self.final_norm,
                    self.final_norm_bias.as_deref(),
                );
                out.push(h);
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
        let items: Vec<(usize, u32)> = slots
            .iter()
            .enumerate()
            .map(|(i, sl)| (i, sl.token))
            .collect();
        let mut caches: Vec<&mut KvCache> = slots.iter_mut().map(|sl| &mut *sl.cache).collect();
        self.step_batch(&mut caches, &items, &mut s, usize::MAX, None)?;
        let rows: Vec<usize> = (0..slots.len()).collect();
        Ok(self.logits_batch(&mut s, &rows))
    }
}

/// The norm in front of attention / the feed-forward: none at all in post-norm-only blocks (OLMo-2).
fn pre_norm(c: &Config, out: &mut [f32], x: &[f32], w: &[f32], bias: Option<&[f32]>) {
    if c.arch.no_pre_norm {
        out.copy_from_slice(x)
    } else {
        norm(c, out, x, w, bias)
    }
}

/// The layer/final norm of the architecture: RMS norm, or LayerNorm for the families that use it.
fn norm(c: &Config, out: &mut [f32], x: &[f32], w: &[f32], bias: Option<&[f32]>) {
    if c.arch.layer_norm {
        layernorm(out, x, w, bias, c.norm_eps)
    } else {
        rmsnorm(out, x, w, c.norm_eps)
    }
}

/// `x ← act(x)`, element-wise (feed-forwards without a gate).
fn activate_plain(a: Activation, x: &mut [f32]) {
    match a {
        Activation::Silu => x.iter_mut().for_each(|v| *v = silu(*v)),
        Activation::GeluTanh => x.iter_mut().for_each(|v| *v = gelu_tanh(*v)),
        Activation::Gelu => x.iter_mut().for_each(|v| *v = gelu(*v)),
        Activation::Relu => x.iter_mut().for_each(|v| *v = v.max(0.0)),
    }
}

/// `gate ← act(gate) · up`, element-wise.
fn activate(a: Activation, gate: &mut [f32], up: &[f32]) {
    match a {
        Activation::Silu => gate.iter_mut().zip(up).for_each(|(g, u)| *g = silu(*g) * u),
        Activation::GeluTanh => gate
            .iter_mut()
            .zip(up)
            .for_each(|(g, u)| *g = gelu_tanh(*g) * u),
        Activation::Gelu => gate.iter_mut().zip(up).for_each(|(g, u)| *g = gelu(*g) * u),
        Activation::Relu => gate
            .iter_mut()
            .zip(up)
            .for_each(|(g, u)| *g = g.max(0.0) * u),
    }
}

/// A finished token-tree pass whose output head has not been applied yet.
pub struct TreePass<'m> {
    model: &'m Model,
    s: Scratch,
    nodes: usize,
}

impl TreePass<'_> {
    pub fn len(&self) -> usize {
        self.nodes
    }

    pub fn is_empty(&self) -> bool {
        self.nodes == 0
    }

    /// The logits of `nodes` (one row each, in the order given). Bit-identical to what a full
    /// [`Model::forward_tree`] returns for them.
    pub fn logits(&mut self, nodes: &[usize]) -> Vec<Vec<f32>> {
        assert!(nodes.iter().all(|n| *n < self.nodes), "node out of range");
        self.model.logits_batch(&mut self.s, nodes)
    }
}

/// The shape of a token tree fed in one pass: node `i`'s parent is `parents[i]` (`usize::MAX` for a node
/// that follows the cache directly), always an earlier node.
pub struct TreeShape {
    /// Distance from the cache end: the position the model sees for the node.
    depth: Vec<usize>,
    /// Each node's ancestors and itself, in increasing order.
    anc: Vec<Vec<usize>>,
}

impl TreeShape {
    pub fn new(parents: &[usize]) -> Result<TreeShape> {
        let mut depth = Vec::with_capacity(parents.len());
        let mut anc: Vec<Vec<usize>> = Vec::with_capacity(parents.len());
        for (i, &p) in parents.iter().enumerate() {
            if p == usize::MAX {
                depth.push(0);
                anc.push(vec![i]);
            } else if p < i {
                depth.push(depth[p] + 1);
                let mut a = anc[p].clone();
                a.push(i);
                anc.push(a);
            } else {
                return Err(Error::Context(format!(
                    "tree node {i} names parent {p}, which does not precede it"
                )));
            }
        }
        Ok(TreeShape { depth, anc })
    }

    pub fn depth(&self, node: usize) -> usize {
        self.depth[node]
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
    /// Parallel-residual blocks: the feed-forward input, normed from the block's input before attention is added.
    pnorm: Vec<f32>,
    /// Cache slots one tree node attends to (see `step_batch`).
    /// When set, the pass starts from these rows (`batch × dim`) instead of looking tokens up.
    inject: Option<Vec<f32>>,
    /// Layers whose output residual is copied into `captured` (`bn × capture.len() × dim`).
    capture: Vec<usize>,
    captured: Vec<f32>,
    slots: Vec<usize>,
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
            gate: vec![
                0.0;
                if c.arch.gated_attention {
                    batch * c.q_dim()
                } else {
                    0
                }
            ],
            pnorm: vec![
                0.0;
                if c.arch.parallel_residual {
                    batch * c.dim
                } else {
                    0
                }
            ],
            inject: None,
            capture: Vec::new(),
            captured: Vec::new(),
            slots: Vec::new(),
        }
    }
}
