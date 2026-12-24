use crate::config::Activation;
use crate::kv::KvCache;
use crate::matrix::Matrix;
use crate::ops::{dot, gelu, layernorm, rmsnorm, rmsnorm_plain, rope, rope_freqs, softmax};
use crate::{Config, Error, Result};
use std::sync::Arc;
use ws_quant::vmath;

/// Per-token final hidden states and logits from one pass.
pub type HiddenAndLogits = (Vec<Vec<f32>>, Vec<Vec<f32>>);

/// One feed-forward expert (a SwiGLU/GeGLU block).
pub struct Expert {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

impl Expert {
    fn parts(&self) -> [&Matrix; 3] {
        [&self.gate, &self.up, &self.down]
    }

    /// The same expert in another format.
    pub fn requantized(&self, to: ws_quant::Format) -> Expert {
        let q = |m: &Matrix| {
            let (rows, cols) = (m.rows(), m.cols());
            Matrix::quantized(rows, cols, &m.dense(), to)
        };
        Expert {
            gate: q(&self.gate),
            up: q(&self.up),
            down: q(&self.down),
        }
    }

    /// Relative difference of the weights: ‖self − other‖ / ‖self‖.
    pub fn distance(&self, other: &Expert) -> f64 {
        let (mut d, mut n) = (0.0f64, 0.0f64);
        for (a, b) in self.parts().iter().zip(other.parts()) {
            for (x, y) in a.dense().iter().zip(b.dense()) {
                d += f64::from(x - y).powi(2);
                n += f64::from(*x).powi(2);
            }
        }
        (d / n.max(1e-300)).sqrt()
    }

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
    /// A pass over these tokens is about to start.
    fn begin(&self, _tokens: &[u32]) {}
    /// The router's choice for each token at `layer`, with gate weights and the router's inputs. Called before the first
    /// [`get`](Self::get) of the layer, so every expert it needs can be read at once.
    fn routed(&self, layer: usize, routes: &[Vec<(usize, f32)>], _hidden: &[f32]) {
        let chosen: Vec<Vec<usize>> = routes
            .iter()
            .map(|p| p.iter().map(|(e, _)| *e).collect())
            .collect();
        self.observe(layer, &chosen);
    }
    /// What was learned about expert use, for the next session ([`ws_moe::controller`]).
    fn learned(&self) -> Option<ws_moe::controller::Learned> {
        None
    }
    /// Starts from an earlier session's [`learned`](Self::learned). False if it does not fit this model.
    fn start_from(&self, _l: &ws_moe::controller::Learned) -> bool {
        false
    }
    /// The correction to add to an expert whose stored weights are a coarse base ([`crate::loader::REFINE`]), if it is to
    /// run at the higher precision now. Its matrices hold what the base's rounding left over.
    fn refinement(&self, _layer: usize, _expert: usize) -> Result<Option<Arc<Expert>>> {
        Ok(None)
    }
    /// Bytes of expert weights currently held in memory.
    fn resident_bytes(&self) -> usize;
}

/// Every expert and every refinement of a nested checkpoint in memory.
pub struct ResidentNested {
    pub base: ResidentExperts,
    pub refine: ResidentExperts,
}

impl ExpertSource for ResidentNested {
    fn get(&self, layer: usize, expert: usize) -> Result<Arc<Expert>> {
        self.base.get(layer, expert)
    }
    fn refinement(&self, layer: usize, expert: usize) -> Result<Option<Arc<Expert>>> {
        self.refine.get(layer, expert).map(Some)
    }
    fn resident_bytes(&self) -> usize {
        self.base.resident_bytes() + self.refine.resident_bytes()
    }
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
    /// Added to each expert's score when choosing, not when weighting (DeepSeek V3's load balancing).
    pub bias: Option<Vec<f32>>,
}

/// The parts of latent attention that ordinary attention does not have. `Layer::wq` holds the query projection (the second half
/// of it when queries have a bottleneck); `wk` and `wv` are empty.
pub struct Latent {
    /// `[q_rank, dim]` and the norm after it.
    pub q_a: Option<(Matrix, Vec<f32>)>,
    /// `[kv_rank + rope_dim, dim]`
    pub kv_a: Matrix,
    pub kv_norm: Vec<f32>,
    /// `[heads · (head_dim − rope_dim + v_dim), kv_rank]` as floats: it is applied from both sides.
    pub kv_b: Vec<f32>,
    /// The scorer of sparse attention, in layers that choose positions themselves.
    pub index: Option<Indexer>,
}

/// Scores every cached position against the present token: `Σ_h w_h · max(0, q_h · k)`.
pub struct Indexer {
    /// `[heads · head_dim, q_rank]`, reads the narrowed queries.
    pub q: Matrix,
    /// `[head_dim, dim]` and the weight and bias of the LayerNorm after it.
    pub k: Matrix,
    pub k_norm: [Vec<f32>; 2],
    /// `[heads, dim]`
    pub weights: Matrix,
}

/// Positions one token attends to, in order; `None` for all it can see.
type Chosen = Option<Arc<Vec<usize>>>;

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
    /// Norms in front of the attention's and the feed-forward's last projection (BitNet).
    pub sub_norms: Option<[Vec<f32>; 2]>,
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
    /// Latent attention (DeepSeek).
    pub mla: Option<Latent>,
}

/// The matrices of a dense layer, by role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

impl Role {
    pub const ALL: [Role; 7] = [
        Role::Q,
        Role::K,
        Role::V,
        Role::O,
        Role::Gate,
        Role::Up,
        Role::Down,
    ];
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

impl std::fmt::Debug for Layer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Layer({} bytes)", self.bytes())
    }
}

impl Layer {
    /// One of the layer's matrices; `None` for a feed-forward role this layer does not have.
    pub fn matrix(&self, s: Role) -> Option<&Matrix> {
        Some(match (s, &self.ffn) {
            (Role::Q, _) => &self.wq,
            (Role::K, _) => &self.wk,
            (Role::V, _) => &self.wv,
            (Role::O, _) => &self.wo,
            (Role::Gate, Ffn::Dense { gate, .. }) => gate,
            (Role::Up, Ffn::Dense { up, .. } | Ffn::Plain { up, .. }) => up,
            (Role::Down, Ffn::Dense { down, .. } | Ffn::Plain { down, .. }) => down,
            _ => return None,
        })
    }

    /// Every matrix the layer multiplies by.
    pub fn matrices_mut(&mut self) -> Vec<&mut Matrix> {
        let mut v = vec![&mut self.wq, &mut self.wk, &mut self.wv, &mut self.wo];
        v.extend(self.attn_gate.as_mut());
        if let Some(m) = &mut self.mla {
            v.push(&mut m.kv_a);
            v.extend(m.q_a.as_mut().map(|(m, _)| m));
        }
        match &mut self.ffn {
            Ffn::Dense { gate, up, down } => v.extend([gate, up, down]),
            Ffn::Plain { up, down } => v.extend([up, down]),
            Ffn::Moe(m) => {
                if let Some(s) = &mut m.shared {
                    v.extend([&mut s.expert.gate, &mut s.expert.up, &mut s.expert.down]);
                }
            }
        }
        v
    }

    /// This layer with low-rank updates applied beside its matrices. The matrices themselves stay shared with `base`.
    fn adapted(
        base: &Arc<Layer>,
        update: &dyn Fn(Role) -> Option<crate::lora::Lora>,
    ) -> Result<Layer> {
        let m = |s: Role| {
            let shared = Matrix::Of(base.clone(), s);
            match update(s) {
                Some(l) => Matrix::Adapted {
                    base: Box::new(shared),
                    lora: Box::new(l),
                },
                None => shared,
            }
        };
        let ffn = match &base.ffn {
            Ffn::Dense { .. } => Ffn::Dense {
                gate: m(Role::Gate),
                up: m(Role::Up),
                down: m(Role::Down),
            },
            Ffn::Plain { .. } => Ffn::Plain {
                up: m(Role::Up),
                down: m(Role::Down),
            },
            Ffn::Moe(_) => {
                return Err(Error::Config(
                    "adapters that share a base's weights need dense feed-forward layers".into(),
                ));
            }
        };
        if base.attn_gate.is_some() || base.mla.is_some() {
            return Err(Error::Config(
                "adapters that share a base's weights do not support gated or latent attention"
                    .into(),
            ));
        }
        let l = &**base;
        Ok(Layer {
            attn_norm: l.attn_norm.clone(),
            wq: m(Role::Q),
            wk: m(Role::K),
            wv: m(Role::V),
            wo: m(Role::O),
            ffn_norm: l.ffn_norm.clone(),
            attn_norm_bias: l.attn_norm_bias.clone(),
            ffn_norm_bias: l.ffn_norm_bias.clone(),
            bo: l.bo.clone(),
            b_up: l.b_up.clone(),
            b_down: l.b_down.clone(),
            ffn,
            post_attn_norm: l.post_attn_norm.clone(),
            post_ffn_norm: l.post_ffn_norm.clone(),
            sub_norms: l.sub_norms.clone(),
            q_norm: l.q_norm.clone(),
            k_norm: l.k_norm.clone(),
            q_norm_bias: l.q_norm_bias.clone(),
            k_norm_bias: l.k_norm_bias.clone(),
            bq: l.bq.clone(),
            bk: l.bk.clone(),
            bv: l.bv.clone(),
            attn_gate: None,
            mla: None,
        })
    }

    pub fn bytes(&self) -> usize {
        [&self.wq, &self.wk, &self.wv, &self.wo]
            .iter()
            .map(|m| m.bytes())
            .sum::<usize>()
            + self.mla.as_ref().map_or(0, |m| {
                m.kv_a.bytes() + m.kv_b.len() * 4 + m.q_a.as_ref().map_or(0, |(m, _)| m.bytes())
            })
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
        match (&cfg.arch.mla, &self.mla) {
            (None, None) => {
                shape(&self.wq, cfg.q_dim(), cfg.dim, "wq")?;
                shape(&self.wk, cfg.kv_dim(), cfg.dim, "wk")?;
                shape(&self.wv, cfg.kv_dim(), cfg.dim, "wv")?;
                shape(&self.wo, cfg.dim, cfg.q_dim(), "wo")?;
            }
            (Some(m), Some(l)) => {
                shape(&self.wq, cfg.q_dim(), m.q_rank.unwrap_or(cfg.dim), "wq")?;
                shape(&l.kv_a, m.kv_rank + m.rope_dim, cfg.dim, "kv_a")?;
                shape(&self.wo, cfg.dim, cfg.heads * m.v_dim, "wo")?;
                let up = cfg.heads * (cfg.head_dim - m.rope_dim + m.v_dim) * m.kv_rank;
                let q_ok = match (&l.q_a, m.q_rank) {
                    (Some((a, n)), Some(r)) => {
                        shape(a, r, cfg.dim, "q_a")?;
                        n.len() == r
                    }
                    (None, None) => true,
                    _ => false,
                };
                let picks = cfg.selects().filter(|ix| ix.full[i]);
                match (&l.index, picks) {
                    (Some(x), Some(ix)) => {
                        let rank = m.q_rank.unwrap_or(cfg.dim);
                        shape(&x.q, ix.heads * ix.head_dim, rank, "index queries")?;
                        shape(&x.k, ix.head_dim, cfg.dim, "index keys")?;
                        shape(&x.weights, ix.heads, cfg.dim, "index weights")?;
                    }
                    (None, None) => {}
                    _ => {
                        return Err(Error::Config(format!(
                            "layer {i}: the sparse attention does not match the configuration"
                        )));
                    }
                }
                if !q_ok || l.kv_norm.len() != m.kv_rank || l.kv_b.len() != up {
                    return Err(Error::Config(format!(
                        "layer {i}: the latent attention tensors do not fit the configuration"
                    )));
                }
            }
            _ => {
                return Err(Error::Config(format!(
                    "layer {i}: the attention kind does not match the configuration"
                )));
            }
        }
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
    /// Pictures in prompts ([`crate::vision`]).
    pub images: Arc<crate::vision::Images>,
    pub experts: Option<Arc<dyn ExpertSource>>,
    pub embed: Arc<Matrix>,
    pub source: Box<dyn LayerSource>,
    pub final_norm: Vec<f32>,
    pub final_norm_bias: Option<Vec<f32>>,
    /// A bias on the output head (Phi-2).
    pub output_bias: Option<Vec<f32>>,
    /// `None` when the embedding matrix is tied to the output.
    pub output: Option<Arc<Matrix>>,
    pub threads: usize,
    freqs: Vec<f32>,
    freqs_local: Vec<f32>,
    /// Multiplier applied to rotated queries and keys (LongRoPE attention scaling).
    rope_mscale: f32,
    /// For every round of the repeated layers the weights and bias of its gate ([`crate::config::LoopBlock`]).
    pub loop_gates: Arc<Vec<(Vec<f32>, f32)>>,
    /// Skip the first layer's input norm (EAGLE draft layers have none).
    pub skip_first_attn_norm: bool,
    /// `forward_from_embeddings` returns the residual stream as it is, without the final norm (EAGLE).
    pub raw_output: bool,
    /// Largest share of a feed-forward activation's energy that may be dropped to skip work (0: exact).
    pub ffn_drop: f64,
    /// Feed-forward input blocks skipped and seen while `ffn_drop` is set.
    pub ffn_skipped: [std::sync::atomic::AtomicU64; 2],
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
        if let Some(y) = &cfg.arch.rope_yarn {
            y.apply(&mut freqs, cfg.rope_theta);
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
        // a base of their own also exempts the layers with a window from context extension
        let freqs_local = match cfg.arch.rope_local_theta {
            Some(theta) => rope_freqs(rotary, theta),
            None => freqs.clone(),
        };
        let rope_mscale = cfg
            .arch
            .longrope
            .as_ref()
            .map(|l| l.attention_factor)
            .or(cfg.arch.rope_yarn.map(|y| y.attention_factor))
            .unwrap_or(1.0);
        Ok(Model {
            cfg,
            images: Arc::default(),
            experts: None,
            embed: Arc::new(embed),
            source,
            final_norm,
            final_norm_bias: None,
            output_bias: None,
            output: output.map(Arc::new),
            threads: threads.max(1),
            freqs,
            freqs_local,
            rope_mscale,
            loop_gates: Arc::default(),
            skip_first_attn_norm: false,
            ffn_drop: 0.0,
            ffn_skipped: Default::default(),
            raw_output: false,
        })
    }

    /// The same model with a LoRA adapter applied beside its weights, which stay shared: a server can hold one base and
    /// many adapters for the memory of one base plus the adapters. `name(layer, slot)` is the tensor name an update uses.
    pub fn with_adapter(
        &self,
        adapter: &crate::lora::Adapter,
        name: &dyn Fn(usize, Role) -> String,
    ) -> Result<Model> {
        let mut used = 0;
        let mut layers = Vec::with_capacity(self.cfg.layers);
        for i in 0..self.cfg.layers {
            let base = self.source.get(i)?;
            let find = |s: Role| adapter.updates.get(&name(i, s));
            let here: Vec<Role> = Role::ALL
                .into_iter()
                .filter(|s| find(*s).is_some())
                .collect();
            for s in &here {
                let l = find(*s).expect("just found");
                let m = base.matrix(*s).ok_or_else(|| {
                    Error::Config(format!("layer {i} has no {s:?} matrix to adapt"))
                })?;
                if (l.rows, l.cols) != (m.rows(), m.cols()) {
                    return Err(Error::Config(format!(
                        "the adapter's update for '{}' is {}×{}, the base matrix is {}×{}",
                        name(i, *s),
                        l.rows,
                        l.cols,
                        m.rows(),
                        m.cols()
                    )));
                }
            }
            used += here.len();
            layers.push(if here.is_empty() {
                base
            } else {
                Arc::new(Layer::adapted(&base, &|s| find(s).cloned())?)
            });
        }
        if used != adapter.updates.len() {
            return Err(Error::Config(format!(
                "{} of the adapter's {} updates name no matrix of this base model",
                adapter.updates.len() - used,
                adapter.updates.len()
            )));
        }
        Ok(Model {
            cfg: self.cfg.clone(),
            images: self.images.clone(),
            experts: self.experts.clone(),
            embed: self.embed.clone(),
            source: Box::new(Resident(layers)),
            final_norm: self.final_norm.clone(),
            final_norm_bias: self.final_norm_bias.clone(),
            output_bias: self.output_bias.clone(),
            output: self.output.clone(),
            threads: self.threads,
            freqs: self.freqs.clone(),
            freqs_local: self.freqs_local.clone(),
            rope_mscale: self.rope_mscale,
            loop_gates: self.loop_gates.clone(),
            skip_first_attn_norm: self.skip_first_attn_norm,
            ffn_drop: self.ffn_drop,
            ffn_skipped: Default::default(),
            raw_output: self.raw_output,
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
        if let Some(e) = &self.experts {
            let tokens: Vec<u32> = items.iter().map(|(_, t)| *t).collect();
            e.begin(&tokens);
        }
        let c = &self.cfg;
        let bn = items.len();
        let _pace = crate::pace::Pass::of(bn);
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
            if *token as usize >= c.vocab && *token < crate::vision::IMAGE_BASE {
                return Err(Error::Context(format!(
                    "token {token} is outside the vocabulary of {}",
                    c.vocab
                )));
            }
            positions.push(pos);
            seen[*ci] += 1;
        }
        // the widths attention works at: those of what the cache holds
        let (kv_rows, hd, _) = c.kv_shape();
        let (dim, qd, kvd) = (c.dim, c.heads * hd, kv_rows * hd);
        let injected = s.inject.take();
        if let Some(rows) = &injected {
            s.x[..rows.len()].copy_from_slice(rows);
        }
        for (b, (_, token)) in items.iter().enumerate() {
            if injected.is_some() {
                break;
            }
            let x = &mut s.x[b * dim..(b + 1) * dim];
            if *token >= crate::vision::IMAGE_BASE {
                self.image_row(*token, x)?;
                continue;
            }
            self.embed.row(*token as usize, x);
            if let Some(k) = c.arch.embed_scale {
                x.iter_mut().for_each(|v| *v *= k);
            }
            if c.arch.embed_norm {
                s.row2.copy_from_slice(x);
                rmsnorm_plain(x, &s.row2, c.norm_eps);
            }
        }
        let scale = c
            .arch
            .attn_scale
            .unwrap_or(1.0 / (c.head_dim as f32).sqrt());
        let looped = c.arch.looped;
        if let Some(l) = looped
            && (self.loop_gates.len() != l.rounds
                || self.loop_gates.iter().any(|(w, _)| w.len() != dim))
        {
            return Err(Error::Config(
                "the gates of the repeated layers are missing".into(),
            ));
        }
        // stopping early is possible in front of the repeated layers only
        let slots = match looped {
            _ if depth >= self.source.count() => c.slots(),
            Some(l) => depth.min(l.first),
            None => depth,
        };
        // sparse attention: the present choice of each token, and those made in the first round of the repeated layers
        let mut chosen: Vec<Chosen> = vec![None; bn];
        let mut round_one: Vec<Vec<Chosen>> = Vec::new();
        let mut index_layers = 0;
        // the stream as it entered the present round, and how much of the round's work is to join it
        let mut entered: (Vec<f32>, Vec<f32>) = Default::default();
        for slot in 0..slots {
            let (li, round) = c.slot(slot);
            let in_block = looped.filter(|l| (l.first..l.first + l.layers).contains(&li));
            if let Some(l) = in_block
                && li == l.first
            {
                entered = self.enter_round(&s.x[..bn * dim], round);
            }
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
            let narrow = match &l.mla {
                Some(m) => self.latent_inputs(l, m, bn, &positions, s),
                None => None,
            };
            if l.mla.is_none() {
                Matrix::matmul_shared(
                    &[&l.wq, &l.wk, &l.wv],
                    &s.xb[..bn * dim],
                    bn,
                    &mut [
                        &mut s.q[..bn * qd],
                        &mut s.k[..bn * kvd],
                        &mut s.v[..bn * kvd],
                    ],
                    self.threads,
                );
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
            }
            for (b, (ci, _)) in items.iter().enumerate() {
                let pos = positions[b];
                let cache: &mut KvCache = &mut *caches[*ci];
                if l.mla.is_some() {
                    cache.push(slot, &s.k[b * kvd..(b + 1) * kvd], &[]);
                    cache.note_queries(slot, &s.q[b * qd..(b + 1) * qd]);
                    continue;
                }
                let (q, k, v) = (
                    &mut s.q[b * qd..(b + 1) * qd],
                    &mut s.k[b * kvd..(b + 1) * kvd],
                    &s.v[b * kvd..(b + 1) * kvd],
                );
                if let (Some(qn), Some(kn), false) = (&l.q_norm, &l.k_norm, c.arch.qk_norm_rotated)
                {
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
                    if self.rope_mscale != 1.0 && !(local && c.arch.rope_local_theta.is_some()) {
                        q.iter_mut().for_each(|v| *v *= self.rope_mscale);
                        k.iter_mut().for_each(|v| *v *= self.rope_mscale);
                    }
                }
                if let (Some(qn), Some(kn), true) = (&l.q_norm, &l.k_norm, c.arch.qk_norm_rotated) {
                    for (heads, norm) in [(&mut *q, qn), (&mut *k, kn)] {
                        for h in heads.chunks_exact_mut(c.head_dim) {
                            s.row.copy_from_slice(h);
                            rmsnorm(h, &s.row, norm, c.norm_eps);
                        }
                    }
                }
                if let Some((beta, n)) = c.arch.q_growth {
                    let by = 1.0 + beta * (pos as f32 / n).floor().ln_1p();
                    q.iter_mut().for_each(|v| *v *= by);
                }
                cache.push(slot, k, v);
                cache.note_queries(slot, q);
            }
            let here: &[Chosen] = if round > 0 {
                round_one
                    .get(li - looped.map_or(0, |l| l.first))
                    .map_or(&[], |c| c)
            } else {
                if let (Some(x), Some(q)) = (l.mla.as_ref().and_then(|m| m.index.as_ref()), &narrow)
                {
                    let xb = &s.xb[..bn * dim];
                    let at = Placed {
                        items,
                        base: &base,
                        positions: &positions,
                        tree,
                    };
                    chosen = self.choose(x, xb, q, &at, caches, index_layers);
                    index_layers += 1;
                }
                if in_block.is_some() {
                    round_one.push(chosen.clone());
                }
                &chosen
            };
            let ctx = Attend {
                c,
                kv_rows,
                values: c.arch.mla.map_or(hd, |m| m.kv_rank),
                bank: slot - looped.map_or(0, |l| round * l.layers),
                local,
                recent: looped.filter(|_| round > 0).map(|l| (slot, l.window)),
                chosen: here,
                scale,
                caches: &*caches,
                base: &base,
                positions: &positions,
                items,
                tree,
            };
            // every token's key and value are in the cache now; attending only reads, so heads run in parallel
            let (q, att) = (&s.q[..bn * qd], &mut s.att[..bn * qd]);
            let reach = positions.iter().max().map_or(0, |p| p + 1);
            if self.threads > 1 && bn * qd * reach >= 1 << 17 {
                crate::matrix::pool(self.threads).install(|| {
                    use rayon::prelude::*;
                    att.par_chunks_mut(hd).enumerate().for_each_init(
                        AttendScratch::default,
                        |tmp, (i, out)| {
                            ctx.head(i / c.heads, i % c.heads, &q[i * hd..(i + 1) * hd], out, tmp)
                        },
                    );
                });
            } else {
                for (i, out) in att.chunks_exact_mut(hd).enumerate() {
                    let qh = &q[i * hd..(i + 1) * hd];
                    ctx.head(i / c.heads, i % c.heads, qh, out, &mut s.attend);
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
            if let Some(m) = &l.mla {
                let values = self.latent_values(m, bn, &s.att[..bn * qd]);
                l.wo.matmul(&values, bn, &mut s.xb[..bn * dim], self.threads);
            } else {
                if let Some([w, _]) = &l.sub_norms {
                    renorm(&mut s.att[..bn * qd], w, c.norm_eps);
                }
                l.wo.matmul(&s.att[..bn * qd], bn, &mut s.xb[..bn * dim], self.threads);
            }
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
                    Matrix::matmul_shared(
                        &[gate, up],
                        &s.xb[..bn * dim],
                        bn,
                        &mut [&mut s.hb[..bn * c.ffn], &mut s.hb2[..bn * c.ffn]],
                        self.threads,
                    );
                    crate::matrix::par_elementwise(
                        self.threads,
                        &mut s.hb[..bn * c.ffn],
                        &s.hb2[..bn * c.ffn],
                        |g, u| activate(c.arch.activation, g, u),
                    );
                    if let Some([_, w]) = &l.sub_norms {
                        renorm(&mut s.hb[..bn * c.ffn], w, c.norm_eps);
                    }
                    self.silence(&mut s.hb[..bn * c.ffn]);
                    down.matmul(&s.hb[..bn * c.ffn], bn, &mut s.xb[..bn * dim], self.threads);
                }
                Ffn::Plain { up, down } => {
                    up.matmul(&s.xb[..bn * dim], bn, &mut s.hb[..bn * c.ffn], self.threads);
                    if let Some(bu) = &l.b_up {
                        s.hb[..bn * c.ffn]
                            .chunks_exact_mut(c.ffn)
                            .for_each(|row| row.iter_mut().zip(bu).for_each(|(x, y)| *x += y));
                    }
                    crate::matrix::par_elementwise1(self.threads, &mut s.hb[..bn * c.ffn], |h| {
                        activate_plain(c.arch.activation, h)
                    });
                    self.silence(&mut s.hb[..bn * c.ffn]);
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
            if let Some(l) = in_block
                && li + 1 == l.first + l.layers
            {
                // only the gated share of what the round added stays
                let (before, share) = &entered;
                for ((x, x0), g) in s.x[..bn * dim]
                    .chunks_exact_mut(dim)
                    .zip(before.chunks_exact(dim))
                    .zip(share)
                {
                    x.iter_mut()
                        .zip(x0)
                        .for_each(|(x, x0)| *x = x0 + g * (*x - x0));
                }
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

    /// Latent attention: fills `s.k` with each token's latent vector and rotated position key (what the cache stores), and
    /// `s.q` with queries that can be scored directly against such rows.
    ///
    /// A head's key is `[Wuk·c, r]` for the latent `c` and position part `r`, so its score `q·k` equals
    /// `[Wukᵀ·q₀, q₁]·[c, r]`: carrying the query over to the latent space once is cheaper than expanding every cached token's
    /// key and value again, and the cache stays small.
    fn latent_inputs(
        &self,
        l: &Layer,
        m: &Latent,
        bn: usize,
        positions: &[usize],
        s: &mut Scratch,
    ) -> Option<Vec<f32>> {
        let c = &self.cfg;
        let a = c.arch.mla.as_ref().expect("checked by `validate`");
        let (dim, r, plain) = (c.dim, a.kv_rank, c.head_dim - a.rope_dim);
        let x = &s.xb[..bn * dim];
        let narrow = m.q_a.as_ref().map(|(w, norm)| {
            let mut t = vec![0f32; bn * norm.len()];
            w.matmul(x, bn, &mut t, self.threads);
            let mut out = vec![0f32; t.len()];
            for (o, t) in out
                .chunks_exact_mut(norm.len())
                .zip(t.chunks_exact(norm.len()))
            {
                rmsnorm(o, t, norm, a.eps);
            }
            out
        });
        let mut q = vec![0f32; bn * c.q_dim()];
        l.wq.matmul(narrow.as_deref().unwrap_or(x), bn, &mut q, self.threads);
        let width = r + a.rope_dim;
        let mut kv = vec![0f32; bn * width];
        m.kv_a.matmul(x, bn, &mut kv, self.threads);
        let turn = |v: &mut [f32], pos: usize| {
            rope(v, 1, a.rope_dim, pos, &self.freqs, a.interleaved);
            if self.rope_mscale != 1.0 {
                v.iter_mut().for_each(|x| *x *= self.rope_mscale);
            }
        };
        for (b, (row, kv)) in
            s.k.chunks_exact_mut(width)
                .zip(kv.chunks_exact(width))
                .enumerate()
        {
            rmsnorm(&mut row[..r], &kv[..r], &m.kv_norm, a.eps);
            row[r..].copy_from_slice(&kv[r..]);
            turn(&mut row[r..], positions[b]);
        }
        let rows = plain + a.v_dim;
        let head = |(i, out): (usize, &mut [f32])| {
            let (b, h) = (i / c.heads, i % c.heads);
            let qh = &q[i * c.head_dim..(i + 1) * c.head_dim];
            out[..r].fill(0.0);
            vmath::add_weighted(&mut out[..r], &qh[..plain], &m.kv_b[h * rows * r..], r);
            out[r..].copy_from_slice(&qh[plain..]);
            turn(&mut out[r..], positions[b]);
        };
        let out = &mut s.q[..bn * c.heads * width];
        self.each_head(out, width, bn * c.heads * plain * r, head);
        narrow
    }

    /// At the start of a round of the repeated layers: the stream as it is, and each token's gate.
    fn enter_round(&self, x: &[f32], round: usize) -> (Vec<f32>, Vec<f32>) {
        let (w, bias) = &self.loop_gates[round];
        let mut normed = vec![0f32; w.len()];
        let share = x
            .chunks_exact(w.len())
            .map(|row| {
                rmsnorm_plain(&mut normed, row, f32::EPSILON);
                1.0 / (1.0 + (-(dot(&normed, w) + bias)).exp())
            })
            .collect();
        (x.to_vec(), share)
    }

    /// Sparse attention: stores the tokens' index keys and picks the positions each will look at. `nth` counts the layers that do
    /// this.
    fn choose(
        &self,
        x: &Indexer,
        xb: &[f32],
        narrow: &[f32],
        at: &Placed<'_>,
        caches: &mut [&mut KvCache],
        nth: usize,
    ) -> Vec<Chosen> {
        let c = &self.cfg;
        let (Some(ix), Some(a)) = (c.selects(), &c.arch.mla) else {
            return vec![None; at.items.len()];
        };
        let (bn, hd) = (at.items.len(), ix.head_dim);
        let mut q = vec![0f32; bn * ix.heads * hd];
        x.q.matmul(narrow, bn, &mut q, self.threads);
        let mut w = vec![0f32; bn * ix.heads];
        x.weights.matmul(xb, bn, &mut w, self.threads);
        let mut raw = vec![0f32; bn * hd];
        x.k.matmul(xb, bn, &mut raw, self.threads);
        let turn = |v: &mut [f32], pos: usize| {
            rope(
                &mut v[..a.rope_dim],
                1,
                a.rope_dim,
                pos,
                &self.freqs,
                ix.interleaved,
            )
        };
        let mut k = vec![0f32; hd];
        for (b, (ci, _)) in at.items.iter().enumerate() {
            let row = &raw[b * hd..(b + 1) * hd];
            layernorm(&mut k, row, &x.k_norm[0], Some(&x.k_norm[1]), 1e-6);
            turn(&mut k, at.positions[b]);
            let bank = caches[*ci].index_layer(nth);
            caches[*ci].push(bank, &k, &[]);
            q[b * ix.heads * hd..(b + 1) * ix.heads * hd]
                .chunks_exact_mut(hd)
                .for_each(|h| turn(h, at.positions[b]));
        }
        let pick = |b: usize| -> Chosen {
            let mut seen = Vec::new();
            at.visible(b, 0, &mut seen);
            if seen.len() <= ix.top_k {
                return None;
            }
            let cache: &KvCache = &*caches[at.items[b].0];
            let bank = cache.index_layer(nth);
            let (q, w) = (
                &q[b * ix.heads * hd..(b + 1) * ix.heads * hd],
                &w[b * ix.heads..(b + 1) * ix.heads],
            );
            let mut row = vec![0f32; hd];
            let mut scored: Vec<(f32, usize)> = seen
                .iter()
                .map(|t| {
                    let k = match cache.row_f32(bank, true, *t, 0) {
                        Some(k) => k,
                        None => {
                            cache.read(bank, true, *t, 0, &mut row);
                            &row
                        }
                    };
                    // the two constant factors (1/√head_dim, 1/√heads) do not change the order
                    let score = q
                        .chunks_exact(hd)
                        .zip(w)
                        .map(|(h, w)| w * dot(h, k).max(0.0))
                        .sum::<f32>();
                    (score, *t)
                })
                .collect();
            scored.select_nth_unstable_by(ix.top_k - 1, |a, b| {
                b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
            });
            let mut best: Vec<usize> = scored[..ix.top_k].iter().map(|s| s.1).collect();
            best.sort_unstable();
            Some(Arc::new(best))
        };
        let longest = at.positions.iter().max().map_or(0, |p| p + 1);
        if self.threads > 1 && bn * longest * ix.heads * hd >= 1 << 17 {
            crate::matrix::pool(self.threads).install(|| {
                use rayon::prelude::*;
                (0..bn).into_par_iter().map(pick).collect()
            })
        } else {
            (0..bn).map(pick).collect()
        }
    }

    /// The other half: each head's weighted sum of latent vectors, expanded into its value.
    fn latent_values(&self, m: &Latent, bn: usize, sums: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let a = c.arch.mla.as_ref().expect("checked by `validate`");
        let (r, plain) = (a.kv_rank, c.head_dim - a.rope_dim);
        let (width, rows) = (r + a.rope_dim, plain + a.v_dim);
        let mut out = vec![0f32; bn * c.heads * a.v_dim];
        self.each_head(&mut out, a.v_dim, bn * c.heads * a.v_dim * r, |(i, out)| {
            let z = &sums[i * width..i * width + r];
            let first = (i % c.heads) * rows + plain;
            for (j, o) in out.iter_mut().enumerate() {
                *o = dot(&m.kv_b[(first + j) * r..(first + j + 1) * r], z);
            }
        });
        out
    }

    /// Runs `f` on every `width`-wide piece of `out`, on the thread pool when there is enough `work`.
    fn each_head(
        &self,
        out: &mut [f32],
        width: usize,
        work: usize,
        f: impl Fn((usize, &mut [f32])) + Sync + Send,
    ) {
        if self.threads > 1 && work >= 1 << 17 {
            crate::matrix::pool(self.threads).install(|| {
                use rayon::prelude::*;
                out.par_chunks_mut(width).enumerate().for_each(&f);
            });
        } else {
            out.chunks_exact_mut(width).enumerate().for_each(f);
        }
    }

    /// Drops the quiet blocks of each token's feed-forward activation, when asked to.
    fn silence(&self, h: &mut [f32]) {
        if self.ffn_drop <= 0.0 {
            return;
        }
        let (mut zero, mut all) = (0, 0);
        for row in h.chunks_exact_mut(self.cfg.ffn) {
            let (z, n) = ws_quant::activation::silence(row, self.ffn_drop);
            (zero, all) = (zero + z as u64, all + n as u64);
        }
        use std::sync::atomic::Ordering::Relaxed;
        self.ffn_skipped[0].fetch_add(zero, Relaxed);
        self.ffn_skipped[1].fetch_add(all, Relaxed);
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
        let picks: Vec<Vec<(usize, f32)>> = logits
            .chunks_exact_mut(moe.experts)
            .map(|l| {
                let mut p = route(moe, m.bias.as_deref(), l);
                if moe.alias.is_empty() {
                    return p;
                }
                // two choices may have the same stand-in, which then runs once with both weights
                let mut own: Vec<(usize, f32)> = Vec::with_capacity(p.len());
                for (e, w) in p.drain(..) {
                    let e = moe.stored(m.layer, e);
                    match own.iter_mut().find(|(o, _)| *o == e) {
                        Some((_, sum)) => *sum += w,
                        None => own.push((e, w)),
                    }
                }
                own
            })
            .collect();
        m.experts.routed(m.layer, &picks, x);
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
            let refine = m.experts.refinement(m.layer, e)?;
            let n = tokens.len();
            let mut xs = vec![0f32; n * dim];
            for (i, (b, _)) in tokens.iter().enumerate() {
                xs[i * dim..(i + 1) * dim].copy_from_slice(&x[b * dim..(b + 1) * dim]);
            }
            let out = self.run_expert(&ex, refine.as_deref(), &xs, n);
            for (i, (b, w)) in tokens.iter().enumerate() {
                acc[b * dim..(b + 1) * dim]
                    .iter_mut()
                    .zip(&out[i * dim..(i + 1) * dim])
                    .for_each(|(a, v)| *a += w * v);
            }
        }
        if let Some(sh) = &m.shared {
            let out = self.run_expert(&sh.expert, None, x, bn);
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

    fn run_expert(&self, ex: &Expert, refine: Option<&Expert>, xs: &[f32], n: usize) -> Vec<f32> {
        // base · x, plus the refinement's share where there is one
        let product = |m: &Matrix, r: Option<&Matrix>, x: &[f32]| {
            let mut out = vec![0f32; n * m.rows()];
            m.matmul(x, n, &mut out, self.threads);
            if let Some(r) = r {
                let mut more = vec![0f32; out.len()];
                r.matmul(x, n, &mut more, self.threads);
                out.iter_mut().zip(more).for_each(|(o, m)| *o += m);
            }
            out
        };
        let mut h = product(&ex.gate, refine.map(|r| &r.gate), xs);
        let u = product(&ex.up, refine.map(|r| &r.up), xs);
        activate(self.cfg.arch.activation, &mut h, &u);
        product(&ex.down, refine.map(|r| &r.down), &h)
    }

    /// Output logits for the hidden states in `s.x` at `rows`.
    fn logits_batch(&self, s: &mut Scratch, rows: &[usize]) -> Vec<Vec<f32>> {
        self.logits_and_hidden(s, rows).1
    }

    /// The final-normed hidden states in `s.x` at `rows` and the logits the output head gives them.
    fn logits_and_hidden(&self, s: &mut Scratch, rows: &[usize]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let dim = self.cfg.dim;
        let bn = rows.len();
        let _pace = crate::pace::Pass::of(bn);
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

    /// The rotary tables (global, sliding-window layers) and the attention scale applied to rotated vectors.
    pub(crate) fn rope_tables(&self) -> (&[f32], &[f32], f32) {
        (&self.freqs, &self.freqs_local, self.rope_mscale)
    }

    /// The output head (matrix, bias, multiplier, soft-cap) applied to `bn` final-normed hidden states.
    pub(crate) fn apply_head(&self, normed: &[f32], bn: usize) -> Vec<f32> {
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

    fn image_row(&self, token: u32, out: &mut [f32]) -> Result<()> {
        if self.images.row(token, out) {
            Ok(())
        } else {
            Err(Error::Context(
                "the picture this prompt refers to is no longer known".into(),
            ))
        }
    }

    /// Writes the embedding the model gives `token` (scale and norm included) into `out`.
    pub fn embed_token(&self, token: u32, out: &mut [f32]) {
        let c = &self.cfg;
        if token >= crate::vision::IMAGE_BASE {
            if self.image_row(token, out).is_err() {
                out.fill(0.0);
            }
            return;
        }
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
        let mut runs: Vec<Run<'_>> = slots
            .iter_mut()
            .map(|s| Run {
                cache: &mut *s.cache,
                tokens: vec![s.token],
            })
            .collect();
        let out = self.decode_runs(&mut runs)?;
        Ok(out.into_iter().flatten().collect())
    }

    /// As [`decode_batch`](Self::decode_batch) with any number of consecutive tokens per sequence; returns the logits after
    /// each of them. Tokens after the first are usually guesses: truncate a cache to take wrong ones back.
    pub fn decode_runs(&self, runs: &mut [Run<'_>]) -> Result<Vec<Vec<Vec<f32>>>> {
        let items: Vec<(usize, u32)> = runs
            .iter()
            .enumerate()
            .flat_map(|(i, r)| r.tokens.iter().map(move |t| (i, *t)))
            .collect();
        if items.is_empty() {
            return Ok(runs.iter().map(|_| Vec::new()).collect());
        }
        let mut s = Scratch::new(&self.cfg, items.len());
        let lens: Vec<usize> = runs.iter().map(|r| r.tokens.len()).collect();
        let mut caches: Vec<&mut KvCache> = runs.iter_mut().map(|r| &mut *r.cache).collect();
        self.step_batch(&mut caches, &items, &mut s, usize::MAX, None)?;
        let rows: Vec<usize> = (0..items.len()).collect();
        let mut logits = self.logits_batch(&mut s, &rows).into_iter();
        Ok(lens
            .into_iter()
            .map(|n| logits.by_ref().take(n).collect())
            .collect())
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
/// RMS-norms every row of `xs` in place.
fn renorm(xs: &mut [f32], w: &[f32], eps: f32) {
    for row in xs.chunks_exact_mut(w.len()) {
        let raw = row.to_vec();
        rmsnorm(row, &raw, w, eps);
    }
}

fn activate_plain(a: Activation, x: &mut [f32]) {
    match a {
        Activation::Silu => vmath::silu_all(x),
        Activation::GeluTanh => vmath::gelu_tanh_all(x),
        Activation::Gelu => x.iter_mut().for_each(|v| *v = gelu(*v)),
        Activation::Relu => x.iter_mut().for_each(|v| *v = v.max(0.0)),
        Activation::ReluSquared => x.iter_mut().for_each(|v| *v = v.max(0.0).powi(2)),
    }
}

/// The experts one token goes to, with their weights: scores by the model's gate, the best `top_k`, optionally renormalised.
fn route(moe: &crate::config::Moe, bias: Option<&[f32]>, l: &mut [f32]) -> Vec<(usize, f32)> {
    use crate::config::Gate;
    let order = |a: f32, b: f32, i: usize, j: usize| b.total_cmp(&a).then(i.cmp(&j));
    // the experts of the `keep` best groups
    let within = |s: &[f32], groups: usize, keep: usize, best: usize| -> Vec<usize> {
        let size = s.len() / groups;
        let worth: Vec<f32> = s
            .chunks_exact(size)
            .map(|g| {
                let mut g = g.to_vec();
                g.sort_by(|a, b| b.total_cmp(a));
                g.iter().take(best).sum()
            })
            .collect();
        let mut g: Vec<usize> = (0..groups).collect();
        g.sort_by(|a, b| order(worth[*a], worth[*b], *a, *b));
        g.truncate(keep);
        g.iter().flat_map(|g| g * size..(g + 1) * size).collect()
    };
    let choice: Vec<f32>;
    let (mut idx, by): (Vec<usize>, &[f32]) = match moe.gate {
        Gate::Softmax => {
            softmax(l);
            ((0..l.len()).collect(), l)
        }
        Gate::SoftmaxGroups { groups, keep } => {
            softmax(l);
            (within(l, groups, keep, 1), l)
        }
        Gate::Sigmoid { groups, keep } => {
            l.iter_mut().for_each(|v| *v = 1.0 / (1.0 + (-*v).exp()));
            choice = match bias {
                Some(b) => l.iter().zip(b).map(|(s, b)| s + b).collect(),
                None => l.to_vec(),
            };
            (within(&choice, groups, keep, 2), &choice)
        }
    };
    idx.sort_by(|a, b| order(by[*a], by[*b], *a, *b));
    idx.truncate(moe.top_k);
    let total: f32 = idx.iter().map(|i| l[*i]).sum();
    idx.iter()
        .map(|i| {
            let w = if moe.norm_topk { l[*i] / total } else { l[*i] };
            (*i, w * moe.scale)
        })
        .collect()
}

/// What attending needs to know about a pass at one layer; shared by the threads that compute its heads.
struct Attend<'a, 'c> {
    c: &'a Config,
    /// Rows per position in the cache.
    kv_rows: usize,
    /// How much of a stored row is value.
    values: usize,
    /// Which bank of the cache holds the context.
    bank: usize,
    local: bool,
    /// In later rounds of repeated layers: the round's own bank, and how many of the latest positions of it are seen.
    recent: Option<(usize, usize)>,
    /// Per item the positions of `bank` it looks at, where sparse attention chose some.
    chosen: &'a [Chosen],
    scale: f32,
    caches: &'a [&'c mut KvCache],
    base: &'a [usize],
    positions: &'a [usize],
    items: &'a [(usize, u32)],
    tree: Option<&'a TreeShape>,
}

/// Where the tokens of a pass stand.
struct Placed<'a> {
    items: &'a [(usize, u32)],
    base: &'a [usize],
    positions: &'a [usize],
    tree: Option<&'a TreeShape>,
}

impl Placed<'_> {
    /// Appends the cache positions item `b` may look at, from `first` on. In a token tree an item sees the cache prefix and its
    /// own ancestors only, in position order, so its scores are summed exactly as if that branch had run alone.
    fn visible(&self, b: usize, first: usize, out: &mut Vec<usize>) {
        match self.tree {
            None => out.extend(first..self.positions[b] + 1),
            Some(t) => {
                let base = self.base[self.items[b].0];
                out.extend(first..base);
                out.extend(
                    t.anc[b]
                        .iter()
                        .filter(|a| base + t.depth[**a] >= first)
                        .map(|a| base + a),
                );
            }
        }
    }
}

#[derive(Default)]
struct AttendScratch {
    scores: Vec<f32>,
    row: Vec<f32>,
    /// Cache slots one tree node attends to.
    slots: Vec<usize>,
}

/// Positions of one bank: a run, or a list.
#[derive(Clone, Copy)]
enum Seen<'a> {
    Run(usize, usize),
    List(&'a [usize]),
}

impl Seen<'_> {
    fn len(&self) -> usize {
        match self {
            Seen::Run(a, b) => b - a,
            Seen::List(l) => l.len(),
        }
    }

    fn at(&self, i: usize) -> usize {
        match self {
            Seen::Run(a, _) => a + i,
            Seen::List(l) => l[i],
        }
    }
}

impl Attend<'_, '_> {
    /// Head `h` of item `b`: scores against every visible key, softmax, weighted sum of the values.
    fn head(&self, b: usize, h: usize, qh: &[f32], out: &mut [f32], tmp: &mut AttendScratch) {
        let c = self.c;
        let pos = self.positions[b];
        let cache: &KvCache = &*self.caches[self.items[b].0];
        let at = Placed {
            items: self.items,
            base: self.base,
            positions: self.positions,
            tree: self.tree,
        };
        // sliding-window layers see only the most recent `window` positions
        let first = match (self.local, c.arch.sliding_window) {
            (true, Some(w)) => (pos + 1).saturating_sub(w),
            _ => 0,
        };
        let late = self
            .recent
            .map(|(bank, w)| (bank, (pos + 1).saturating_sub(w)));
        let chosen = self.chosen.get(b).and_then(|c| c.as_ref());
        tmp.slots.clear();
        let mut cut = 0;
        if self.tree.is_some() {
            if chosen.is_none() {
                at.visible(b, first, &mut tmp.slots);
            }
            cut = tmp.slots.len();
            if let Some((_, from)) = late {
                at.visible(b, from, &mut tmp.slots);
            }
        }
        let run = |from: usize, listed: std::ops::Range<usize>| match self.tree {
            Some(_) => Seen::List(&tmp.slots[listed]),
            None => Seen::Run(from, pos + 1),
        };
        // one softmax over both banks
        let banks = [
            Some((
                self.bank,
                chosen.map_or_else(|| run(first, 0..cut), |c| Seen::List(c)),
            )),
            late.map(|(bank, from)| (bank, run(from, cut..tmp.slots.len()))),
        ];
        let kvh = h / (c.heads / self.kv_rows);
        tmp.row.resize(qh.len(), 0.0);
        let total = banks.iter().flatten().map(|(_, s)| s.len()).sum();
        tmp.scores.resize(total, 0.0);
        let row = &mut tmp.row[..];
        let mut done = 0;
        for (bank, seen) in banks.iter().flatten() {
            let scores = &mut tmp.scores[done..done + seen.len()];
            self.score(cache, *bank, kvh, qh, *seen, scores, row);
            done += seen.len();
        }
        softmax(&mut tmp.scores);
        out.fill(0.0);
        let out = &mut out[..self.values];
        let mut done = 0;
        for (bank, seen) in banks.iter().flatten() {
            let scores = &tmp.scores[done..done + seen.len()];
            Self::gather(cache, *bank, kvh, *seen, scores, out, row);
            done += seen.len();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn score(
        &self,
        cache: &KvCache,
        li: usize,
        kvh: usize,
        qh: &[f32],
        seen: Seen<'_>,
        scores: &mut [f32],
        row: &mut [f32],
    ) {
        let tiled = cache.tiled_keys(li);
        let mut ready = false;
        if let (true, Seen::Run(first, n)) = (tiled, seen) {
            // 8 positions per pass from the tiled keys; the scale and soft-cap follow below
            cache.tile_scores(li, kvh, qh, first, n, scores);
            ready = true;
        }
        for (i, sc) in scores.iter_mut().enumerate() {
            let t = seen.at(i);
            let raw = if ready {
                *sc
            } else if tiled {
                cache.tile_score(li, kvh, qh, t)
            } else {
                match cache.row_f32(li, true, t, kvh) {
                    Some(kr) => dot(qh, kr),
                    None => {
                        cache.read(li, true, t, kvh, row);
                        dot(qh, row)
                    }
                }
            } * self.scale;
            *sc = match self.c.arch.attn_softcap {
                Some(cap) => cap * (raw / cap).tanh(),
                None => raw,
            };
        }
    }

    /// Adds the weighted values of one bank to `out`.
    fn gather(
        cache: &KvCache,
        li: usize,
        kvh: usize,
        seen: Seen<'_>,
        scores: &[f32],
        out: &mut [f32],
        row: &mut [f32],
    ) {
        let n_att = seen.len();
        let mut i = 0;
        while i < n_att {
            let t = seen.at(i);
            // neighbouring positions lie a fixed distance apart inside a block: take the whole run at once
            if let Some((rows, stride)) = cache.run_f32(li, t, kvh) {
                let most = (rows.len().div_ceil(stride)).min(n_att - i);
                let run = match seen {
                    Seen::Run(..) => most,
                    Seen::List(v) => (1..most).find(|k| v[i + k] != t + k).unwrap_or(most),
                };
                vmath::add_weighted(out, &scores[i..i + run], rows, stride);
                i += run;
            } else {
                cache.read(li, false, t, kvh, row);
                vmath::add_weighted(out, &scores[i..=i], row, row.len());
                i += 1;
            }
        }
    }
}

/// `gate ← act(gate) · up`, element-wise.
fn activate(a: Activation, gate: &mut [f32], up: &[f32]) {
    match a {
        Activation::Silu => vmath::silu_gate(gate, up),
        Activation::GeluTanh => vmath::gelu_tanh_gate(gate, up),
        Activation::Gelu => gate.iter_mut().zip(up).for_each(|(g, u)| *g = gelu(*g) * u),
        Activation::Relu => gate
            .iter_mut()
            .zip(up)
            .for_each(|(g, u)| *g = g.max(0.0) * u),
        Activation::ReluSquared => gate
            .iter_mut()
            .zip(up)
            .for_each(|(g, u)| *g = g.max(0.0).powi(2) * u),
    }
}

/// [`activate`] for the resident decoder's host reference.
pub(crate) fn activate_pub(a: Activation, gate: &mut [f32], up: &[f32]) {
    activate(a, gate, up)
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

/// Several consecutive tokens of one sequence, with the cache they extend.
pub struct Run<'a> {
    pub cache: &'a mut KvCache,
    pub tokens: Vec<u32>,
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
    row: Vec<f32>,
    row2: Vec<f32>,
    gate: Vec<f32>,
    /// Parallel-residual blocks: the feed-forward input, normed from the block's input before attention is added.
    pnorm: Vec<f32>,
    attend: AttendScratch,
    /// When set, the pass starts from these rows (`batch × dim`) instead of looking tokens up.
    inject: Option<Vec<f32>>,
    /// Layers whose output residual is copied into `captured` (`bn × capture.len() × dim`).
    capture: Vec<usize>,
    captured: Vec<f32>,
}

impl Scratch {
    fn new(c: &Config, batch: usize) -> Scratch {
        Scratch {
            x: vec![0.0; batch * c.dim],
            xb: vec![0.0; batch * c.dim],
            q: vec![0.0; batch * c.heads * c.kv_shape().1],
            k: vec![0.0; batch * c.kv_shape().0 * c.kv_shape().1],
            v: vec![0.0; batch * c.kv_shape().0 * c.kv_shape().1],
            att: vec![0.0; batch * c.heads * c.kv_shape().1],
            hb: vec![0.0; batch * c.ffn],
            hb2: vec![0.0; batch * c.ffn],
            attend: AttendScratch::default(),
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
        }
    }
}
