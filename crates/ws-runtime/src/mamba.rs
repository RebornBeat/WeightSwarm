//! Mamba (selective state-space) language models: Hugging Face `model_type: "mamba"` and `"mamba2"`.
//!
//! There is no attention and no KV cache. Each layer keeps a fixed-size state — the last `conv_kernel` inputs of a
//! depthwise causal convolution and a `d_inner × d_state` recurrent state — so memory per sequence is constant in the
//! context length. One token is processed as
//!
//! ```text
//! h        = rmsnorm(x)
//! (u, z)   = in_proj(h)                       two halves of d_inner
//! u        = silu(causal_conv(u) + bias)      uses and then shifts the conv window
//! (dt, B, C) = x_proj(u)                      dt_rank, d_state, d_state
//! dt       = softplus(dt_proj(dt))            per channel
//! H        = exp(dt·A)·H + dt·B·u             A = -exp(A_log), per channel and state
//! y        = H·C + D·u
//! x        = x + out_proj(y · silu(z))
//! ```
//!
//! Prompts are processed token by token through the same recurrence; the result is the Hugging Face reference's
//! sequential scan. Verified against `transformers` on tiny random checkpoints (`scripts/verify_mamba.py`).
//! Mamba-2 (`model_type: "mamba2"`) differs in the mixer: per-head scalar `A`, `dt` and `D`, B and C shared by head
//! groups, one convolution over the concatenated `[x, B, C]`, and a group-wise gated RMS norm before `out_proj`; it is
//! computed with the same per-token recurrence (the chunked SSD scan is an algebraic regrouping of it).
//! `run`, `chat` and `serve` use them (one sequence at a time: requests are not batched). Hybrids run through the same
//! recurrence, with keys and values as part of the state: Granite 4 and Bamba (attention layers among Mamba-2 ones, a
//! feed-forward and in Granite optionally experts in every layer), Falcon-H1 (each layer attends and recurs side by side)
//! and Jamba (attention among Mamba layers, experts in some). Not built here: Zamba and the GGUF layout.

use crate::matrix::Matrix;
use crate::ops::{rmsnorm, silu};
use crate::{Error, Result};

#[derive(Clone, Debug)]
pub struct MambaConfig {
    pub vocab: usize,
    pub dim: usize,
    pub state: usize,
    pub layers: usize,
    pub conv_kernel: usize,
    pub inner: usize,
    pub dt_rank: usize,
    pub eps: f32,
    pub conv_bias: bool,
    pub proj_bias: bool,
    pub tie_embeddings: bool,
    /// Present for Mamba-2.
    pub v2: Option<V2>,
    /// Attention and feed-forward blocks among the Mamba-2 ones (Granite 4 hybrids).
    pub hybrid: Option<HybridConfig>,
}

/// What a layer of a hybrid model does between its two norms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Mamba,
    Attention,
    /// Both on the same input, their results added (Falcon-H1).
    Both,
}

/// How a mixer's output meets its gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateNorm {
    /// Gated, then normalised (Mamba-2).
    After,
    /// Normalised, then gated.
    Before,
    /// Gated only.
    None,
}

/// Constants Falcon-H1 multiplies its signals with; 1 elsewhere.
#[derive(Clone, Copy, Debug)]
pub struct Multipliers {
    pub key: f32,
    pub attn_in: f32,
    pub attn_out: f32,
    pub ssm_in: f32,
    pub ssm_out: f32,
    /// On the parts of the mixer's projection: gate, input, B, C, time step.
    pub ssm: [f32; 5],
    pub ffn_gate: f32,
    pub ffn_out: f32,
}

#[derive(Clone, Debug)]
pub struct HybridConfig {
    /// What each layer does.
    pub kinds: Vec<Kind>,
    /// Granite's tensor names, with fused feed-forward projections; Llama's otherwise.
    pub granite: bool,
    pub gate_norm: GateNorm,
    /// Whether the mixer's output projection has a bias.
    pub out_bias: bool,
    pub mult: Multipliers,
    /// Leading dimensions of each head that rotate.
    pub rope_dims: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Base of the rotary embedding; `None`: positions come from the recurrent layers alone.
    pub rope_theta: Option<f32>,
    pub attn_scale: f32,
    pub embed_scale: f32,
    pub residual_scale: f32,
    /// Logits are divided by this.
    pub logits_div: f32,
    /// Width of the feed-forward every layer has.
    pub shared_ff: usize,
    /// Experts, how many each token takes, and their width.
    pub moe: Option<(usize, usize, usize)>,
    /// Jamba: Mamba-1 mixers with normed parameters, and layers with experts have no other feed-forward. Lists the
    /// layers with experts.
    pub jamba: Option<Vec<bool>>,
}

impl HybridConfig {
    fn named_kinds(v: &serde_json::Value, layers: usize) -> Result<Vec<Kind>> {
        let bad = |m: &str| Error::Config(format!("config.json: {m}"));
        v.get("layer_types")
            .or_else(|| v.get("layers_block_type"))
            .and_then(|t| t.as_array())
            .filter(|t| t.len() == layers)
            .ok_or_else(|| bad("'layer_types' must name the kind of every layer"))?
            .iter()
            .map(|t| match t.as_str() {
                Some("attention" | "full_attention") => Ok(Kind::Attention),
                Some("mamba" | "linear_attention") => Ok(Kind::Mamba),
                _ => Err(bad("a layer is neither attention nor mamba")),
            })
            .collect()
    }

    fn parse(v: &serde_json::Value, layers: usize, dim: usize) -> Result<HybridConfig> {
        let family = v.get("model_type").and_then(|m| m.as_str()).unwrap_or("");
        let (granite, falcon) = (family == "granitemoehybrid", family == "falcon_h1");
        let jamba = family == "jamba";
        let bad = |m: &str| Error::Config(format!("config.json: {m}"));
        let size = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|n| n as usize);
        let scale = |k: &str| {
            let x = v.get(k).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
            if x.is_finite() && x > 0.0 {
                Ok(x)
            } else {
                Err(bad(&format!("'{k}' is out of range")))
            }
        };
        let flag = |k: &str, d: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
        // "every `period` layers, starting at `offset`"
        let every = |what: &str, period: usize, offset: usize| -> Result<Vec<bool>> {
            let period = size(&format!("{what}_layer_period")).unwrap_or(period);
            let offset = size(&format!("{what}_layer_offset")).unwrap_or(offset);
            if offset >= period {
                return Err(bad(&format!(
                    "'{what}_layer_offset' must be below the period"
                )));
            }
            Ok((0..layers).map(|i| i % period == offset).collect())
        };
        let kinds = if falcon {
            vec![Kind::Both; layers]
        } else if jamba {
            every("attn", 8, 4)?
                .into_iter()
                .map(|a| if a { Kind::Attention } else { Kind::Mamba })
                .collect()
        } else if granite {
            Self::named_kinds(v, layers)?
        } else {
            let at: Vec<u64> = v
                .get("attn_layer_indices")
                .and_then(|a| a.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                .unwrap_or_default();
            (0..layers as u64)
                .map(|i| {
                    if at.contains(&i) {
                        Kind::Attention
                    } else {
                        Kind::Mamba
                    }
                })
                .collect()
        };
        let several = |k: &str, n: usize| -> Result<Vec<f32>> {
            match v.get(k).filter(|x| !x.is_null()) {
                None => Ok(vec![1.0; n]),
                Some(a) => a
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_f64())
                            .map(|x| x as f32)
                            .collect()
                    })
                    .filter(|a: &Vec<f32>| a.len() == n && a.iter().all(|x| x.is_finite()))
                    .ok_or_else(|| bad(&format!("'{k}' must be {n} numbers"))),
            }
        };
        let (ssm, ffn) = (
            several("ssm_multipliers", 5)?,
            several("mlp_multipliers", 2)?,
        );
        let mult = Multipliers {
            key: scale("key_multiplier")?,
            attn_in: scale("attention_in_multiplier")?,
            attn_out: scale("attention_out_multiplier")?,
            ssm_in: scale("ssm_in_multiplier")?,
            ssm_out: scale("ssm_out_multiplier")?,
            ssm: [ssm[0], ssm[1], ssm[2], ssm[3], ssm[4]],
            ffn_gate: ffn[0],
            ffn_out: ffn[1],
        };
        if flag("mlp_bias", false) {
            return Err(bad(
                "feed-forward biases are not supported in hybrid models",
            ));
        }
        let heads = size("num_attention_heads")
            .filter(|h| (1..=4096).contains(h))
            .ok_or_else(|| bad("'num_attention_heads' is missing or out of range"))?;
        let kv_heads = size("num_key_value_heads").unwrap_or(heads);
        let head_dim = size("head_dim").unwrap_or(dim / heads);
        if kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || head_dim == 0
            || head_dim % 2 == 1
            || (family == "bamba" && head_dim % 4 != 0)
            || head_dim > 1 << 16
        {
            return Err(bad("the attention sizes do not fit together"));
        }
        if v.get("attention_bias").and_then(|b| b.as_bool()) == Some(true) {
            return Err(bad("attention biases are not supported in hybrid models"));
        }
        if v.get("hidden_act")
            .and_then(|a| a.as_str())
            .unwrap_or("silu")
            != "silu"
        {
            return Err(bad(
                "only the silu activation is supported in hybrid models",
            ));
        }
        let experts = size("num_local_experts").or(size("num_experts"));
        let moe = match experts.unwrap_or(0) {
            0 => None,
            1 if jamba => None,
            e => {
                let (k, ff) = (
                    size("num_experts_per_tok").unwrap_or(0),
                    size("intermediate_size").unwrap_or(0),
                );
                if k == 0 || k > e || e > 1 << 16 || ff == 0 || ff > 1 << 20 {
                    return Err(bad("the expert sizes are out of range"));
                }
                Some((e, k, ff))
            }
        };
        let rope = !granite && !jamba
            || v.get("position_embedding_type").and_then(|p| p.as_str()) == Some("rope");
        if v.pointer("/rope_parameters/rope_type")
            .or_else(|| v.pointer("/rope_scaling/rope_type"))
            .and_then(|t| t.as_str())
            .is_some_and(|t| t != "default")
        {
            return Err(bad(
                "scaled rotary embeddings are not supported in hybrid models",
            ));
        }
        let theta = v
            .get("rope_theta")
            .or_else(|| v.pointer("/rope_parameters/rope_theta"))
            .and_then(|t| t.as_f64())
            .unwrap_or(10_000.0) as f32;
        let ff_key = if granite {
            "shared_intermediate_size"
        } else {
            "intermediate_size"
        };
        let (rms, first) = (
            flag("mamba_rms_norm", false),
            flag("mamba_norm_before_gate", true),
        );
        Ok(HybridConfig {
            kinds,
            granite,
            gate_norm: match (falcon, rms, first) {
                (false, ..) | (_, true, false) => GateNorm::After,
                (_, true, true) => GateNorm::Before,
                (_, false, _) => GateNorm::None,
            },
            out_bias: flag(
                if falcon {
                    "projectors_bias"
                } else {
                    "mamba_proj_bias"
                },
                false,
            ),
            mult,
            // Bamba rotates half of each head, whatever its file says
            rope_dims: if granite || falcon {
                head_dim
            } else {
                head_dim / 2
            },
            heads,
            kv_heads,
            head_dim,
            rope_theta: rope.then_some(theta).filter(|t| *t > 0.0),
            attn_scale: if granite {
                scale("attention_multiplier")?
            } else {
                1.0 / (head_dim as f32).sqrt()
            },
            embed_scale: scale("embedding_multiplier")?,
            residual_scale: scale("residual_multiplier")?,
            logits_div: scale("logits_scaling")? / scale("lm_head_multiplier")?,
            shared_ff: size(ff_key)
                .filter(|n| (1..=1 << 20).contains(n))
                .ok_or_else(|| bad(&format!("'{ff_key}' is missing or out of range")))?,
            jamba: if !jamba {
                None
            } else if moe.is_some() {
                Some(every("expert", 2, 1)?)
            } else {
                Some(vec![false; layers])
            },
            moe,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct V2 {
    pub heads: usize,
    pub head_dim: usize,
    pub groups: usize,
}

impl MambaConfig {
    /// Channels the convolution runs over: `inner` for Mamba, `inner + 2·groups·state` for Mamba-2.
    pub fn conv_dim(&self) -> usize {
        self.inner + self.v2.map_or(0, |v| 2 * v.groups * self.state)
    }

    /// A hybrid spells the same Mamba-2 sizes with a `mamba_` prefix: rename them and read the rest separately.
    fn from_hybrid_json(mut v: serde_json::Value) -> Result<MambaConfig> {
        let o = v
            .as_object_mut()
            .ok_or_else(|| Error::Config("config.json is not an object".into()))?;
        let whole = serde_json::Value::Object(o.clone());
        let jamba = whole.get("model_type").and_then(|m| m.as_str()) == Some("jamba");
        let mixer = if jamba { "mamba" } else { "mamba2" };
        o.insert("model_type".into(), mixer.into());
        // the feed-forward's width here, the inner width of the mixer there
        o.remove("intermediate_size");
        let granite = whole.get("model_type").and_then(|m| m.as_str()) == Some("granitemoehybrid");
        if !granite && !jamba {
            o.insert("state_size".into(), 256.into());
        }
        if let Some(d) = whole.get("mamba_d_ssm").filter(|d| !d.is_null()) {
            o.insert("intermediate_size".into(), d.clone());
        }
        o.remove("layer_types");
        for (from, to) in [
            ("mamba_n_heads", "num_heads"),
            ("mamba_n_groups", "n_groups"),
            ("mamba_d_state", "state_size"),
            ("mamba_d_conv", "conv_kernel"),
            ("mamba_expand", "expand"),
            ("mamba_dt_rank", "time_step_rank"),
            ("mamba_conv_bias", "use_conv_bias"),
            ("mamba_proj_bias", "use_bias"),
            ("rms_norm_eps", "layer_norm_epsilon"),
        ] {
            if let Some(x) = o.get(from).cloned() {
                o.insert(to.into(), x);
            }
        }
        let n = |k: &str| whole.get(k).and_then(|x| x.as_u64());
        let head = n("mamba_d_head").or_else(|| {
            let inner = match n("mamba_d_ssm") {
                Some(d) => d,
                None => n("mamba_expand")
                    .unwrap_or(2)
                    .checked_mul(n("hidden_size")?)?,
            };
            inner.checked_div(n("mamba_n_heads")?)
        });
        if let Some(h) = head {
            o.insert("head_dim".into(), h.into());
        }
        let mut c = MambaConfig::from_hf_json(&v.to_string())?;
        c.tie_embeddings = whole
            .get("tie_word_embeddings")
            .and_then(|t| t.as_bool())
            .unwrap_or(false);
        c.hybrid = Some(HybridConfig::parse(&whole, c.layers, c.dim)?);
        Ok(c)
    }

    /// Parses a Hugging Face `config.json` of `model_type: "mamba"`. Every size is bounded so a hostile file cannot
    /// ask for absurd allocations.
    pub fn from_hf_json(text: &str) -> Result<MambaConfig> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("config.json: {e}")))?;
        let mt = v.get("model_type").and_then(|m| m.as_str());
        if matches!(
            mt,
            Some("granitemoehybrid" | "bamba" | "falcon_h1" | "jamba")
        ) {
            return MambaConfig::from_hybrid_json(v);
        }
        if !matches!(mt, Some("mamba" | "mamba2")) {
            return Err(Error::Config(
                "model_type is not one of mamba, mamba2, granitemoehybrid, bamba, falcon_h1, jamba"
                    .into(),
            ));
        }
        if let Some(types) = v.get("layer_types").and_then(|t| t.as_array())
            && types
                .iter()
                .any(|t| t.as_str().is_some_and(|t| t != "mamba" && t != "mamba2"))
        {
            return Err(Error::Config(
                "attention or MLP layers are not supported in this model type; the hybrids this runtime has are granitemoehybrid, bamba, falcon_h1 and jamba".into(),
            ));
        }
        let get = |k: &str, default: Option<u64>| -> Result<usize> {
            let n = match v.get(k).and_then(|x| x.as_u64()) {
                Some(n) => n,
                None => {
                    default.ok_or_else(|| Error::Config(format!("config.json has no '{k}'")))?
                }
            };
            if n == 0 || n > 1 << 24 {
                return Err(Error::Config(format!("'{k}' = {n} is out of range")));
            }
            Ok(n as usize)
        };
        let dim = get("hidden_size", None)?;
        let expand = get("expand", Some(2))?;
        let dt_rank = match v.get("time_step_rank") {
            Some(serde_json::Value::String(s)) if s == "auto" => dim.div_ceil(16),
            Some(x) => match x.as_u64() {
                Some(n) if n > 0 && n <= 1 << 20 => n as usize,
                _ => {
                    return Err(Error::Config(
                        "'time_step_rank' must be a positive integer or \"auto\"".into(),
                    ));
                }
            },
            None => dim.div_ceil(16),
        };
        let v2 = if mt == Some("mamba2") {
            let (heads, head_dim, groups) = (
                get("num_heads", None)?,
                get("head_dim", None)?,
                get("n_groups", Some(1))?,
            );
            if heads.checked_mul(head_dim) != Some(dim * expand)
                && v.get("intermediate_size").is_none()
            {
                return Err(Error::Config(format!(
                    "num_heads {heads} × head_dim {head_dim} must equal expand × hidden_size = {}",
                    dim * expand
                )));
            }
            if heads % groups != 0 {
                return Err(Error::Config(
                    "num_heads must be a multiple of n_groups".into(),
                ));
            }
            Some(V2 {
                heads,
                head_dim,
                groups,
            })
        } else {
            None
        };
        let flag = |k: &str, d: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
        let cfg = MambaConfig {
            vocab: get("vocab_size", None)?,
            dim,
            state: get("state_size", Some(16))?,
            layers: get("num_hidden_layers", None)?,
            conv_kernel: get("conv_kernel", Some(4))?,
            inner: v.get("intermediate_size").and_then(|x| x.as_u64()).map_or(
                Ok(dim * expand),
                |n| {
                    if n > 0 && n <= 1 << 26 {
                        Ok(n as usize)
                    } else {
                        Err(Error::Config("'intermediate_size' is out of range".into()))
                    }
                },
            )?,
            dt_rank,
            eps: v
                .get("layer_norm_epsilon")
                .and_then(|x| x.as_f64())
                .unwrap_or(1e-5) as f32,
            conv_bias: flag("use_conv_bias", true),
            proj_bias: flag("use_bias", false),
            tie_embeddings: flag("tie_word_embeddings", true),
            v2,
            hybrid: None,
        };
        if let Some(v2) = cfg.v2
            && (v2.heads * v2.head_dim != cfg.inner || !cfg.inner.is_multiple_of(v2.groups))
        {
            return Err(Error::Config(
                "Mamba-2 needs num_heads × head_dim = the inner size, divisible by n_groups".into(),
            ));
        }
        if cfg.layers > 4096 || cfg.conv_kernel > 64 || cfg.state > 1024 {
            return Err(Error::Config("a Mamba size is out of range".into()));
        }
        Ok(cfg)
    }
}

pub struct MambaLayer {
    pub norm: Vec<f32>,
    pub in_proj: Matrix,
    pub in_bias: Option<Vec<f32>>,
    /// `[inner × conv_kernel]`, channel-major
    pub conv_w: Vec<f32>,
    pub conv_b: Option<Vec<f32>>,
    pub x_proj: Matrix,
    pub dt_proj: Matrix,
    pub dt_bias: Vec<f32>,
    /// `-exp(A_log)`, `[inner × state]`
    pub a: Vec<f32>,
    pub d: Vec<f32>,
    pub out_proj: Matrix,
    pub out_bias: Option<Vec<f32>>,
    /// Jamba's norms on the time step, B and C.
    pub parameter_norms: Option<[Vec<f32>; 3]>,
}

impl MambaLayer {
    fn bytes(&self) -> usize {
        self.in_proj.bytes()
            + self.x_proj.bytes()
            + self.dt_proj.bytes()
            + self.out_proj.bytes()
            + 4 * (self.conv_w.len() + self.a.len())
    }
}

pub struct Mamba2Layer {
    pub norm: Vec<f32>,
    /// `[inner + conv_dim + heads, dim]`: gate, conv input (x, B, C), dt
    pub in_proj: Matrix,
    pub in_bias: Option<Vec<f32>>,
    /// `[conv_dim × conv_kernel]`
    pub conv_w: Vec<f32>,
    pub conv_b: Option<Vec<f32>>,
    pub dt_bias: Vec<f32>,
    /// `-exp(A_log)`, one per head
    pub a: Vec<f32>,
    pub d: Vec<f32>,
    /// gated-norm weight, `[inner]`; empty where there is none
    pub gate_norm: Vec<f32>,
    pub out_proj: Matrix,
    pub out_bias: Option<Vec<f32>>,
}

/// `down(silu(g) · u)` where `g` and `u` are the two halves of `up(x)`.
pub struct GatedFfn {
    /// `[2·ff, dim]`, or `[ff, dim]` with the other half in `gate`.
    pub up: Matrix,
    pub gate: Option<Matrix>,
    pub down: Matrix,
}

impl GatedFfn {
    /// Adds `weight` times the result; `gate` multiplies the gate before its activation.
    fn add_to(&self, x: &[f32], gate: f32, weight: f32, out: &mut [f32], threads: usize) {
        let mut h = Vec::new();
        for m in self.gate.iter().chain([&self.up]) {
            let at = h.len();
            h.resize(at + m.rows(), 0.0);
            m.matvec(x, &mut h[at..], threads);
        }
        let half = h.len() / 2;
        let (g, u) = h.split_at_mut(half);
        if gate != 1.0 {
            g.iter_mut().for_each(|g| *g *= gate);
        }
        ws_quant::vmath::silu_gate(g, u);
        let mut y = vec![0.0; out.len()];
        self.down.matvec(g, &mut y, threads);
        out.iter_mut().zip(&y).for_each(|(o, y)| *o += weight * y);
    }

    fn bytes(&self) -> usize {
        self.up.bytes() + self.gate.as_ref().map_or(0, Matrix::bytes) + self.down.bytes()
    }
}

/// The projections of one attention layer.
pub struct Attention {
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub o: Matrix,
}

/// One layer of a hybrid model: a mixer and a feed-forward, each with a norm in front and a scaled residual.
pub struct HybridBlock {
    pub norm: Vec<f32>,
    pub mamba: Option<Box<Mamba2Layer>>,
    /// Jamba's mixer.
    pub mamba1: Option<Box<MambaLayer>>,
    pub attention: Option<Box<Attention>>,
    pub ffn_norm: Vec<f32>,
    /// None where the experts are the whole feed-forward.
    pub shared: Option<GatedFfn>,
    pub router: Option<Matrix>,
    pub experts: Vec<GatedFfn>,
}

pub struct MambaModel {
    pub cfg: MambaConfig,
    /// The layers of a hybrid model (`layers` and `layers2` are empty then).
    pub blocks: Vec<HybridBlock>,
    pub embed: Matrix,
    pub layers: Vec<MambaLayer>,
    /// Mamba-2 layers (empty for Mamba)
    pub layers2: Vec<Mamba2Layer>,
    pub norm_f: Vec<f32>,
    pub head: Option<Matrix>,
    pub threads: usize,
}

/// The recurrent state of one sequence. Cloning it is a complete snapshot (and rollback is restoring one).
#[derive(Clone, Debug)]
pub struct MambaState {
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    /// Keys and values of a hybrid's attention layers: the part that grows with the text.
    kv: Vec<[Vec<f32>; 2]>,
    pub tokens: usize,
}

impl MambaState {
    pub fn bytes(&self) -> usize {
        4 * (self.conv.iter().map(Vec::len).sum::<usize>()
            + self.ssm.iter().map(Vec::len).sum::<usize>()
            + self.kv.iter().flatten().map(Vec::len).sum::<usize>())
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

impl MambaModel {
    pub fn new_state(&self) -> MambaState {
        let c = &self.cfg;
        let recurrent = |li: usize| {
            let h = c.hybrid.as_ref();
            h.is_none_or(|h| h.kinds[li] != Kind::Attention)
        };
        let state = |n: usize| -> Vec<Vec<f32>> {
            (0..c.layers)
                .map(|li| vec![0.0; if recurrent(li) { n } else { 0 }])
                .collect()
        };
        MambaState {
            conv: state(c.conv_dim() * c.conv_kernel),
            ssm: state(c.inner * c.state),
            kv: vec![Default::default(); if c.hybrid.is_some() { c.layers } else { 0 }],
            tokens: 0,
        }
    }

    pub fn bytes(&self) -> usize {
        self.embed.bytes()
            + self.head.as_ref().map_or(0, Matrix::bytes)
            + self.layers.iter().map(MambaLayer::bytes).sum::<usize>()
            + self
                .layers2
                .iter()
                .map(|l| l.in_proj.bytes() + l.out_proj.bytes() + 4 * l.conv_w.len())
                .sum::<usize>()
            + self
                .blocks
                .iter()
                .map(|b| {
                    b.mamba.as_ref().map_or(0, |l| {
                        l.in_proj.bytes() + l.out_proj.bytes() + 4 * l.conv_w.len()
                    }) + b.mamba1.as_ref().map_or(0, |l| l.bytes())
                        + b.attention
                            .as_ref()
                            .map_or(0, |a| a.q.bytes() + a.k.bytes() + a.v.bytes() + a.o.bytes())
                        + b.shared.as_ref().map_or(0, GatedFfn::bytes)
                        + b.router.as_ref().map_or(0, Matrix::bytes)
                        + b.experts.iter().map(GatedFfn::bytes).sum::<usize>()
                })
                .sum::<usize>()
    }

    fn step(&self, token: u32, st: &mut MambaState, want_logits: bool) -> Result<Option<Vec<f32>>> {
        let c = &self.cfg;
        if token as usize >= c.vocab {
            return Err(Error::Config(format!(
                "token {token} is outside the vocabulary of {}",
                c.vocab
            )));
        }
        let dim = c.dim;
        let mut x = vec![0.0f32; dim];
        self.embed.row(token as usize, &mut x);
        match (&c.hybrid, c.v2) {
            (Some(hy), _) => self.step_hybrid(&mut x, st, hy),
            (_, Some(v2)) => self.step_v2(&mut x, st, v2),
            _ => {}
        }
        let mut h = vec![0.0; dim];
        for (li, l) in self.layers.iter().enumerate() {
            rmsnorm(&mut h, &x, &l.norm, c.eps);
            let o = self.mix_v1(l, &h, li, st);
            x.iter_mut().zip(&o).for_each(|(x, o)| *x += o);
        }
        st.tokens += 1;
        if !want_logits {
            return Ok(None);
        }
        let mut normed = vec![0.0; dim];
        rmsnorm(&mut normed, &x, &self.norm_f, c.eps);
        let head = self.head.as_ref().unwrap_or(&self.embed);
        let mut logits = vec![0.0; c.vocab];
        head.matvec(&normed, &mut logits, self.threads);
        if let Some(h) = &c.hybrid {
            logits.iter_mut().for_each(|l| *l /= h.logits_div);
        }
        Ok(Some(logits))
    }

    /// One Mamba mixer for one token: `h` is the normed input, layer `li`'s state advances.
    fn mix_v1(&self, l: &MambaLayer, h: &[f32], li: usize, st: &mut MambaState) -> Vec<f32> {
        let c = &self.cfg;
        let (inner, state, k) = (c.inner, c.state, c.conv_kernel);
        let (mut xz, mut xdb) = (vec![0.0; 2 * inner], vec![0.0; c.dt_rank + 2 * state]);
        let (mut u, mut dt, mut y) = (vec![0.0f32; inner], vec![0.0; inner], vec![0.0; inner]);
        let mut o = vec![0.0; c.dim];
        l.in_proj.matvec(h, &mut xz, self.threads);
        if let Some(b) = &l.in_bias {
            xz.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        }
        // causal depthwise convolution over the last `k` inputs, newest last
        let conv = &mut st.conv[li];
        for ch in 0..inner {
            let win = &mut conv[ch * k..(ch + 1) * k];
            win.copy_within(1.., 0);
            win[k - 1] = xz[ch];
            let mut acc = l.conv_b.as_ref().map_or(0.0, |b| b[ch]);
            for (w, cw) in win.iter().zip(&l.conv_w[ch * k..(ch + 1) * k]) {
                acc += w * cw;
            }
            u[ch] = silu(acc);
        }
        l.x_proj.matvec(&u, &mut xdb, self.threads);
        let (ts, bc) = xdb.split_at_mut(c.dt_rank);
        let (bs, cs) = bc.split_at_mut(state);
        if let Some(norms) = &l.parameter_norms {
            for (part, w) in [&mut *ts, &mut *bs, &mut *cs].into_iter().zip(norms) {
                let raw = part.to_vec();
                rmsnorm(part, &raw, w, c.eps);
            }
        }
        l.dt_proj.matvec(ts, &mut dt, self.threads);
        let h_state = &mut st.ssm[li];
        for ch in 0..inner {
            let d = softplus(dt[ch] + l.dt_bias[ch]);
            let (row, a) = (
                &mut h_state[ch * state..(ch + 1) * state],
                &l.a[ch * state..(ch + 1) * state],
            );
            let mut acc = 0.0f32;
            for s in 0..state {
                row[s] = (d * a[s]).exp() * row[s] + d * bs[s] * u[ch];
                acc += row[s] * cs[s];
            }
            y[ch] = (acc + l.d[ch] * u[ch]) * silu(xz[inner + ch]);
        }
        l.out_proj.matvec(&y, &mut o, self.threads);
        if let Some(b) = &l.out_bias {
            o.iter_mut().zip(b).for_each(|(o, b)| *o += b);
        }
        o
    }

    /// All Mamba-2 layers for one token's residual stream `x`.
    fn step_v2(&self, x: &mut [f32], st: &mut MambaState, v2: V2) {
        let mut h = vec![0.0; self.cfg.dim];
        for (li, l) in self.layers2.iter().enumerate() {
            rmsnorm(&mut h, x, &l.norm, self.cfg.eps);
            let o = self.mix_v2(l, &h, li, st, v2);
            x.iter_mut().zip(&o).for_each(|(x, o)| *x += o);
        }
    }

    /// All layers of a hybrid model for one token.
    fn step_hybrid(&self, x: &mut [f32], st: &mut MambaState, hy: &HybridConfig) {
        let c = &self.cfg;
        x.iter_mut().for_each(|v| *v *= hy.embed_scale);
        let m = &hy.mult;
        let mut h = vec![0.0; c.dim];
        for (li, b) in self.blocks.iter().enumerate() {
            rmsnorm(&mut h, x, &b.norm, c.eps);
            let mut o = vec![0.0; c.dim];
            let scaled = |by: f32| -> Vec<f32> { h.iter().map(|v| v * by).collect() };
            if let Some(l) = &b.mamba1 {
                o = self.mix_v1(l, &h, li, st);
            }
            if let (Some(l), Some(v2)) = (&b.mamba, c.v2) {
                let y = self.mix_v2(l, &scaled(m.ssm_in), li, st, v2);
                o.iter_mut().zip(y).for_each(|(o, y)| *o += y * m.ssm_out);
            }
            if let Some(a) = &b.attention {
                let pos = st.tokens;
                let y = self.attend(a, &scaled(m.attn_in), &mut st.kv[li], pos, hy);
                o.iter_mut().zip(y).for_each(|(o, y)| *o += y * m.attn_out);
            }
            x.iter_mut()
                .zip(&o)
                .for_each(|(x, o)| *x += o * hy.residual_scale);
            rmsnorm(&mut h, x, &b.ffn_norm, c.eps);
            let mut o = vec![0.0; c.dim];
            if let Some(ffn) = &b.shared {
                ffn.add_to(&h, m.ffn_gate, m.ffn_out, &mut o, self.threads);
            }
            if let (Some(r), Some((experts, k, _))) = (&b.router, hy.moe) {
                let mut l = vec![0.0; experts];
                r.matvec(&h, &mut l, self.threads);
                if hy.jamba.is_some() {
                    crate::ops::softmax(&mut l);
                }
                let mut idx: Vec<usize> = (0..experts).collect();
                idx.sort_by(|a, b| l[*b].total_cmp(&l[*a]).then(a.cmp(b)));
                idx.truncate(k);
                let mut w: Vec<f32> = idx.iter().map(|i| l[*i]).collect();
                if hy.jamba.is_none() {
                    // the softmax runs over the chosen ones only
                    crate::ops::softmax(&mut w);
                }
                for (e, w) in idx.iter().zip(w) {
                    b.experts[*e].add_to(&h, 1.0, w, &mut o, self.threads);
                }
            }
            x.iter_mut()
                .zip(&o)
                .for_each(|(x, o)| *x += o * hy.residual_scale);
        }
    }

    /// Causal attention for one token; its key and value join `kv`.
    fn attend(
        &self,
        a: &Attention,
        h: &[f32],
        kv: &mut [Vec<f32>; 2],
        pos: usize,
        hy: &HybridConfig,
    ) -> Vec<f32> {
        let (hd, group) = (hy.head_dim, hy.heads / hy.kv_heads);
        let row = hy.kv_heads * hd;
        let (mut qs, mut ks, mut vs) = (vec![0.0; hy.heads * hd], vec![0.0; row], vec![0.0; row]);
        a.q.matvec(h, &mut qs, self.threads);
        a.k.matvec(h, &mut ks, self.threads);
        a.v.matvec(h, &mut vs, self.threads);
        if let Some(theta) = hy.rope_theta {
            let f = crate::ops::rope_freqs(hy.rope_dims, theta);
            // Falcon-H1 scales the keys; the rotation does not mind which comes first
            ks.iter_mut().for_each(|k| *k *= hy.mult.key);
            crate::ops::rope(&mut qs, hy.heads, hd, pos, &f, false);
            crate::ops::rope(&mut ks, hy.kv_heads, hd, pos, &f, false);
        }
        kv[0].extend_from_slice(&ks);
        kv[1].extend_from_slice(&vs);
        let mut att = vec![0.0; hy.heads * hd];
        for (i, (qh, out)) in qs
            .chunks_exact(hd)
            .zip(att.chunks_exact_mut(hd))
            .enumerate()
        {
            let at = i / group * hd;
            let mut s: Vec<f32> = kv[0]
                .chunks_exact(row)
                .map(|k| crate::ops::dot(qh, &k[at..at + hd]) * hy.attn_scale)
                .collect();
            crate::ops::softmax(&mut s);
            ws_quant::vmath::add_weighted(out, &s, &kv[1][at..], row);
        }
        let mut out = vec![0.0; self.cfg.dim];
        a.o.matvec(&att, &mut out, self.threads);
        out
    }

    /// One Mamba-2 mixer for one token: `h` is the normed input, layer `li`'s state advances.
    fn mix_v2(
        &self,
        l: &Mamba2Layer,
        h: &[f32],
        li: usize,
        st: &mut MambaState,
        v2: V2,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let (dim, inner, state, k, conv_dim) =
            (c.dim, c.inner, c.state, c.conv_kernel, c.conv_dim());
        let (heads, hd, groups) = (v2.heads, v2.head_dim, v2.groups);
        let per_group = heads / groups;
        let gsize = inner / groups;
        let mut proj = vec![0.0; inner + conv_dim + heads];
        let mut o = vec![0.0; dim];
        let (mut act, mut y) = (vec![0.0f32; conv_dim], vec![0.0f32; inner]);
        l.in_proj.matvec(h, &mut proj, self.threads);
        if let Some(b) = &l.in_bias {
            proj.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        }
        let how = c.hybrid.as_ref().map_or(GateNorm::After, |h| h.gate_norm);
        if let Some(h) = &c.hybrid
            && h.mult.ssm != [1.0; 5]
        {
            let parts = [inner, inner, groups * state, groups * state, heads];
            let mut rest = proj.as_mut_slice();
            for (n, by) in parts.into_iter().zip(h.mult.ssm) {
                let (part, tail) = rest.split_at_mut(n);
                part.iter_mut().for_each(|v| *v *= by);
                rest = tail;
            }
        }
        let (gate, rest) = proj.split_at(inner);
        let (xbc, dt) = rest.split_at(conv_dim);
        let conv = &mut st.conv[li];
        for ch in 0..conv_dim {
            let win = &mut conv[ch * k..(ch + 1) * k];
            win.copy_within(1.., 0);
            win[k - 1] = xbc[ch];
            let mut acc = l.conv_b.as_ref().map_or(0.0, |b| b[ch]);
            for (w, cw) in win.iter().zip(&l.conv_w[ch * k..(ch + 1) * k]) {
                acc += w * cw;
            }
            act[ch] = silu(acc);
        }
        let (xs, bc) = act.split_at(inner);
        let (bs, cs) = bc.split_at(groups * state);
        let ssm = &mut st.ssm[li];
        for head in 0..heads {
            let d = softplus(dt[head] + l.dt_bias[head]);
            let da = (d * l.a[head]).exp();
            let g = head / per_group;
            let (bg, cg) = (
                &bs[g * state..(g + 1) * state],
                &cs[g * state..(g + 1) * state],
            );
            for p in 0..hd {
                let xv = xs[head * hd + p];
                let row = &mut ssm[(head * hd + p) * state..(head * hd + p + 1) * state];
                let mut acc = 0.0f32;
                for n in 0..state {
                    row[n] = row[n] * da + d * bg[n] * xv;
                    acc += row[n] * cg[n];
                }
                y[head * hd + p] = acc + l.d[head] * xv;
            }
        }
        let gated = |y: &mut [f32]| {
            y.iter_mut().zip(gate).for_each(|(v, g)| *v *= silu(*g));
        };
        if how != GateNorm::Before {
            gated(&mut y);
        }
        if how != GateNorm::None {
            // RMS norm of each group of `gsize`
            for grp in 0..groups {
                let seg = &mut y[grp * gsize..(grp + 1) * gsize];
                let var = seg.iter().map(|v| v * v).sum::<f32>() / gsize as f32;
                let inv = 1.0 / (var + c.eps).sqrt();
                for (i, v) in seg.iter_mut().enumerate() {
                    *v = *v * inv * l.gate_norm[grp * gsize + i];
                }
            }
        }
        if how == GateNorm::Before {
            gated(&mut y);
        }
        l.out_proj.matvec(&y, &mut o, self.threads);
        if let Some(b) = &l.out_bias {
            o.iter_mut().zip(b).for_each(|(o, b)| *o += b);
        }
        o
    }

    /// Feeds `tokens` into `state` and returns the logits after the last one.
    pub fn forward(&self, tokens: &[u32], state: &mut MambaState) -> Result<Vec<f32>> {
        let Some((last, rest)) = tokens.split_last() else {
            return Err(Error::Config("no tokens given".into()));
        };
        for t in rest {
            self.step(*t, state, false)?;
        }
        Ok(self
            .step(*last, state, true)?
            .expect("logits were requested"))
    }
}

/// A conversation with a recurrent model: its state, and exactly the tokens that went into it. The state cannot be rolled
/// back, so it is reused only by a prompt that continues those tokens.
pub struct Session {
    state: MambaState,
    fed: Vec<u32>,
}

impl Session {
    pub fn new(model: &MambaModel) -> Session {
        Session {
            state: model.new_state(),
            fed: Vec::new(),
        }
    }

    /// How many leading tokens of `prompt` this session has already read; 0 when it read anything else.
    pub fn reusable(&self, prompt: &[u32]) -> usize {
        // at least one token must remain, to compute the next logits from
        if self.fed.len() < prompt.len() && prompt.starts_with(&self.fed) {
            self.fed.len()
        } else {
            0
        }
    }

    pub fn state_bytes(&self) -> usize {
        self.state.bytes()
    }

    /// Continues with `prompt` (the whole conversation) and generates. Returns the new tokens and how many of the prompt's
    /// were reused.
    pub fn generate(
        &mut self,
        model: &MambaModel,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        sampler: &mut crate::sampler::Sampler,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, usize)> {
        let reused = self.reusable(prompt);
        if reused == 0 {
            *self = Session::new(model);
        }
        if max_new == 0 {
            return Ok((Vec::new(), reused));
        }
        let mut history = prompt.to_vec();
        let mut logits = model.forward(&prompt[reused..], &mut self.state)?;
        self.fed = history.clone();
        let mut out = Vec::new();
        loop {
            let t = sampler.sample(&logits, &history);
            history.push(t);
            out.push(t);
            if stop.contains(&t) || !on_token(t) || out.len() == max_new {
                return Ok((out, reused));
            }
            logits = model.forward(&[t], &mut self.state)?;
            self.fed.push(t);
        }
    }
}

/// Greedy/sampled generation for a Mamba model. `on_token` returning false stops early.
pub fn generate(
    model: &MambaModel,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    sampler: &mut crate::sampler::Sampler,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<(Vec<u32>, MambaState)> {
    let mut s = Session::new(model);
    let (out, _) = s.generate(model, prompt, max_new, stop, sampler, on_token)?;
    Ok((out, s.state))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_json(extra: &str) -> String {
        format!(
            r#"{{"model_type":"mamba","vocab_size":50,"hidden_size":16,"state_size":4,"num_hidden_layers":2,"conv_kernel":4,"expand":2{extra}}}"#
        )
    }

    #[test]
    fn config_parses_with_defaults_and_auto_rank() {
        let c = MambaConfig::from_hf_json(&cfg_json(r#","time_step_rank":"auto""#)).unwrap();
        assert_eq!(
            (c.dim, c.inner, c.dt_rank, c.state, c.conv_kernel),
            (16, 32, 1, 4, 4)
        );
        assert!(c.conv_bias && !c.proj_bias && c.tie_embeddings);
        let c = MambaConfig::from_hf_json(&cfg_json(
            r#","time_step_rank":3,"use_bias":true,"intermediate_size":24"#,
        ))
        .unwrap();
        assert_eq!((c.dt_rank, c.inner, c.proj_bias), (3, 24, true));
    }

    #[test]
    fn hostile_configs_are_errors() {
        for bad in [
            r#"{"model_type":"llama"}"#.to_string(),
            r#"{"model_type":"mamba"}"#.to_string(),
            cfg_json(r#","time_step_rank":-1"#),
            cfg_json(r#","time_step_rank":"big""#),
            cfg_json(r#","state_size":99999999"#),
            cfg_json(r#","conv_kernel":1000"#),
            cfg_json(r#","intermediate_size":0"#),
            "not json".into(),
        ] {
            assert!(MambaConfig::from_hf_json(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn mutated_configs_never_panic() {
        let base = r#"{"model_type":"mamba2","vocab_size":50,"hidden_size":16,"state_size":4,"num_hidden_layers":2,"conv_kernel":4,"expand":2,"num_heads":4,"head_dim":8,"n_groups":2,"time_step_rank":"auto"}"#;
        assert!(MambaConfig::from_hf_json(base).is_ok());
        let mut seed = 77u64;
        for _ in 0..4000 {
            let mut b = base.as_bytes().to_vec();
            for _ in 0..1 + (seed % 4) {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let i = (seed >> 33) as usize % b.len();
                b[i] = (seed >> 20) as u8;
            }
            let _ = MambaConfig::from_hf_json(&String::from_utf8_lossy(&b));
        }
    }

    #[test]
    fn mamba2_shape_rules_are_enforced() {
        let mk = |extra: &str| {
            format!(
                r#"{{"model_type":"mamba2","vocab_size":50,"hidden_size":16,"state_size":4,"num_hidden_layers":2,"expand":2{extra}}}"#
            )
        };
        assert!(
            MambaConfig::from_hf_json(&mk(r#","num_heads":4,"head_dim":8,"n_groups":2"#)).is_ok()
        );
        assert!(MambaConfig::from_hf_json(&mk(r#","num_heads":4,"head_dim":7"#)).is_err());
        assert!(
            MambaConfig::from_hf_json(&mk(r#","num_heads":4,"head_dim":8,"n_groups":3"#)).is_err()
        );
        assert!(
            MambaConfig::from_hf_json(&mk(
                r#","num_heads":4,"head_dim":8,"layer_types":["mamba","attention"]"#
            ))
            .is_err()
        );
    }

    #[test]
    fn softplus_is_stable_and_matches_the_definition() {
        assert!((softplus(0.0) - 2f32.ln()).abs() < 1e-6);
        assert_eq!(softplus(50.0), 50.0);
        assert!(softplus(-50.0) >= 0.0 && softplus(-50.0) < 1e-20);
    }
}

/// A small random model for tests.
#[cfg(any(test, feature = "testing"))]
pub mod testing {
    use super::*;

    fn rnd(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * scale
            })
            .collect()
    }

    pub fn tiny(vocab: usize) -> MambaModel {
        let cfg = MambaConfig {
            vocab,
            dim: 16,
            state: 4,
            layers: 2,
            conv_kernel: 4,
            inner: 24,
            dt_rank: 2,
            eps: 1e-5,
            conv_bias: true,
            proj_bias: false,
            tie_embeddings: true,
            v2: None,
            hybrid: None,
        };
        let mut s = 5u64;
        let m = |r: usize, c: usize, s: &mut u64| Matrix::from_f32(r, c, rnd(r * c, s, 0.6));
        let layers = (0..cfg.layers)
            .map(|_| MambaLayer {
                norm: rnd(cfg.dim, &mut s, 0.2).iter().map(|v| 1.0 + v).collect(),
                in_proj: m(2 * cfg.inner, cfg.dim, &mut s),
                in_bias: None,
                conv_w: rnd(cfg.inner * cfg.conv_kernel, &mut s, 0.8),
                conv_b: Some(rnd(cfg.inner, &mut s, 0.2)),
                x_proj: m(cfg.dt_rank + 2 * cfg.state, cfg.inner, &mut s),
                dt_proj: m(cfg.inner, cfg.dt_rank, &mut s),
                dt_bias: rnd(cfg.inner, &mut s, 0.5),
                a: (0..cfg.inner * cfg.state)
                    .map(|i| -((i % cfg.state + 1) as f32))
                    .collect(),
                d: rnd(cfg.inner, &mut s, 1.0),
                out_proj: m(cfg.dim, cfg.inner, &mut s),
                out_bias: None,
                parameter_norms: None,
            })
            .collect();
        let embed = m(cfg.vocab, cfg.dim, &mut s);
        MambaModel {
            norm_f: vec![1.0; cfg.dim],
            cfg,
            embed,
            layers,
            layers2: Vec::new(),
            blocks: Vec::new(),
            head: None,
            threads: 1,
        }
    }
}

#[cfg(test)]
mod model_tests {
    use super::*;

    fn tiny() -> MambaModel {
        testing::tiny(40)
    }

    #[test]
    fn feeding_tokens_in_any_split_gives_the_same_logits_and_state() {
        let model = tiny();
        let toks: Vec<u32> = (0..13).map(|i| (i * 7 + 3) % 40).collect();
        let mut whole = model.new_state();
        let want = model.forward(&toks, &mut whole).unwrap();
        for cut in [1usize, 5, 12] {
            let mut st = model.new_state();
            model.forward(&toks[..cut], &mut st).unwrap();
            let got = model.forward(&toks[cut..], &mut st).unwrap();
            assert_eq!(got, want, "split at {cut}");
            assert_eq!(st.tokens, toks.len());
        }
    }

    #[test]
    fn a_cloned_state_is_a_rollback_point_and_states_do_not_interfere() {
        let model = tiny();
        let mut st = model.new_state();
        model.forward(&[1, 2, 3], &mut st).unwrap();
        let snap = st.clone();
        let a = model.forward(&[9, 8], &mut st).unwrap();
        let mut back = snap.clone();
        assert_eq!(model.forward(&[9, 8], &mut back).unwrap(), a);
        // a different continuation from the same snapshot differs, and leaves the snapshot alone
        let mut other = snap.clone();
        assert_ne!(model.forward(&[4, 4], &mut other).unwrap(), a);
        assert_eq!(snap.tokens, 3);
        assert!(snap.bytes() > 0);
    }

    #[test]
    fn state_size_does_not_grow_with_context() {
        let model = tiny();
        let mut st = model.new_state();
        let before = st.bytes();
        model.forward(&vec![5u32; 300], &mut st).unwrap();
        assert_eq!(st.bytes(), before);
    }

    #[test]
    fn invalid_input_is_an_error() {
        let model = tiny();
        assert!(model.forward(&[], &mut model.new_state()).is_err());
        assert!(model.forward(&[40], &mut model.new_state()).is_err());
    }

    #[test]
    fn generation_is_deterministic_and_stops_on_the_stop_token() {
        let model = tiny();
        let mk = || {
            crate::sampler::Sampler::new(crate::sampler::SamplerConfig {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                repetition_penalty: 1.0,
                seed: 1,
            })
        };
        let (a, _) = generate(&model, &[1, 2], 10, &[], &mut mk(), &mut |_| true).unwrap();
        let (b, _) = generate(&model, &[1, 2], 10, &[], &mut mk(), &mut |_| true).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 10);
        let (c, _) = generate(&model, &[1, 2], 10, &[a[2]], &mut mk(), &mut |_| true).unwrap();
        assert_eq!(c.len(), a.iter().position(|t| *t == a[2]).unwrap() + 1);
    }

    #[test]
    fn a_session_resumes_a_continued_prompt_and_starts_over_for_any_other() {
        let model = tiny();
        let mut s = Session::new(&model);
        let greedy = || crate::Sampler::new(crate::SamplerConfig::greedy());
        let (a, r) = s
            .generate(&model, &[1, 2, 3], 5, &[], &mut greedy(), &mut |_| true)
            .unwrap();
        assert_eq!((a.len(), r), (5, 0));
        // the next turn holds everything so far and something new
        let next: Vec<u32> = [1, 2, 3]
            .into_iter()
            .chain(a.clone())
            .chain([7, 8])
            .collect();
        let (b, r) = s
            .generate(&model, &next, 6, &[], &mut greedy(), &mut |_| true)
            .unwrap();
        assert_eq!(r, 7, "all but the last generated token had been read");
        let (fresh, _) = generate(&model, &next, 6, &[], &mut greedy(), &mut |_| true).unwrap();
        assert_eq!(b, fresh);
        let (c, r) = s
            .generate(&model, &[1, 9], 4, &[], &mut greedy(), &mut |_| true)
            .unwrap();
        let (fresh, _) = generate(&model, &[1, 9], 4, &[], &mut greedy(), &mut |_| true).unwrap();
        assert_eq!((c, r), (fresh, 0));
    }
}
