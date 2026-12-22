use crate::{Error, Result};

use ws_core::manifest::Manifest;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    /// `gelu_pytorch_tanh` / `gelu_new` / `gelu_fast`, used by Gemma.
    GeluTanh,
    /// Exact (erf) GELU, `hidden_act: "gelu"`.
    Gelu,
    Relu,
}

impl Activation {
    /// From a Hugging Face `hidden_act` / `hidden_activation` name.
    pub fn from_name(s: &str) -> Option<Activation> {
        Some(match s {
            "silu" | "swish" => Activation::Silu,
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" | "gelu_tanh" => Activation::GeluTanh,
            "gelu" => Activation::Gelu,
            "relu" => Activation::Relu,
            _ => return None,
        })
    }
}

/// Tensor-name conventions that differ from Llama's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorStyle {
    Standard,
    /// `mlp.c_fc` / `mlp.c_proj`.
    Starcoder2,
    /// `self_attn.dense`, `mlp.fc1` / `mlp.fc2`, `model.final_layernorm`, a biased `lm_head`.
    Phi,
    /// GPT-NeoX: names come from [`crate::loader::Scheme::HfNeoX`]; the style marks the family.
    NeoX,
    /// Falcon with `new_decoder_architecture`: two layer norms named `ln_attn` and `ln_mlp`.
    FalconTwoNorms,
    /// Falcon with one (or two sequential) layer norms; the fused projection is grouped like GPT-NeoX's.
    Falcon,
}

/// Which layers use sliding-window attention.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LocalLayers {
    /// An explicit per-layer list (`true` = sliding window), as in `layer_types`.
    List(Vec<bool>),
    /// Every layer (Mistral, Starcoder2).
    All,
    /// Every layer except each `n`th (Gemma 3: global when `(i + 1) % n == 0`).
    AllButEvery(usize),
    /// Even layers are local, odd ones global (Gemma 2).
    EvenOnly,
}

/// Differences from the plain Llama recipe. The default is plain Llama.
#[derive(Clone, Debug, PartialEq)]
pub struct Arch {
    /// Norm weights are stored as `w` and applied as `1 + w` (Gemma checkpoints; GGUF files bake the +1 in).
    pub norm_plus_one: bool,
    /// Multiply token embeddings by this (Gemma: √dim).
    pub embed_scale: Option<f32>,
    pub activation: Activation,
    /// Extra norms on the attention and FFN outputs before they join the residual stream.
    pub post_norms: bool,
    /// RMS-normalise queries and keys per head before RoPE.
    pub qk_norm: bool,
    /// Attention score scale; default `1/√head_dim`. Gemma uses `query_pre_attn_scalar^-½`.
    pub attn_scale: Option<f32>,
    pub attn_softcap: Option<f32>,
    pub logit_softcap: Option<f32>,
    pub sliding_window: Option<usize>,
    pub local_layers: LocalLayers,
    /// RoPE base for local (sliding) layers when it differs from `rope_theta`.
    pub rope_local_theta: Option<f32>,
    /// Linear RoPE position scaling for global layers (`factor` > 1 stretches positions).
    pub rope_linear_factor: f32,
    /// Llama 3.1-style wavelength-dependent RoPE scaling.
    pub rope_llama3: Option<Llama3Rope>,
    /// Mixture-of-experts feed-forward layers.
    pub moe: Option<Moe>,
    /// The attention and feed-forward branch outputs are multiplied by this before joining the residual (Granite).
    pub residual_scale: Option<f32>,
    /// Only this many dimensions of each head are rotated (partial rotary, e.g. Phi-4-mini).
    pub rotary_dim: Option<usize>,
    /// LongRoPE (Phi-3 `su`/`longrope`): per-frequency divisors, a short and a long set.
    pub longrope: Option<LongRope>,
    /// Weight-less RMS norm on the embeddings after lookup (Muse Glimmer).
    pub embed_norm: bool,
    /// Weight-less RMS norm on queries and keys, then queries are multiplied by `q_scale`.
    pub qk_plain_norm: bool,
    pub q_scale: Option<f32>,
    /// A sigmoid gate computed from the layer input multiplies the attention output.
    pub gated_attention: bool,
    /// Which layers apply RoPE (`false` = no positional rotation); `None` means all.
    pub rope_layers: Option<Vec<bool>>,
    /// Epsilon of the post-attention / post-FFN norms when it differs from `norm_eps`.
    pub post_norm_eps: Option<f32>,
    /// The final norm is `x·w` rather than `x·(1+w)` even when the layer norms are centered.
    pub final_norm_plain: bool,
    /// Logits are multiplied by this before the soft cap.
    pub output_multiplier: Option<f32>,
    /// `LayerNorm` (mean-centred, optional bias) instead of RMS norm for the layer and final norms (StableLM, OLMo).
    pub layer_norm: bool,
    /// Blocks are post-norm only: attention and the feed-forward read the raw residual stream and their
    /// outputs are normed before being added (OLMo-2). Needs `post_norms`.
    pub no_pre_norm: bool,
    /// Query/key norms span the whole projection (`q_dim` / `kv_dim` weights) instead of each head.
    pub qk_norm_full: bool,
    /// The feed-forward has no gate: `down(act(up(x)))` (Starcoder2, Phi-2).
    pub plain_mlp: bool,
    /// How this family names its tensors where it differs from the Llama convention.
    pub tensor_style: TensorStyle,
    /// Attention and the feed-forward both read the block input and are summed into the residual
    /// together (GPT-NeoX, StableLM-3B, Cohere); one norm serves both.
    pub parallel_residual: bool,
    /// The norms have no learned parameters at all (OLMo): the files carry no norm tensors.
    pub norm_weightless: bool,
    /// Query/key/value activations are clamped to ±this after projection (OLMo `clip_qkv`).
    pub clip_qkv: Option<f32>,
    /// Per-frequency divisors (`rope_freqs.weight` in GGUF files), applied to the global RoPE frequencies.
    pub rope_freq_factors: Option<Vec<f32>>,
    /// A parallel block still has two norms, one in front of attention and one in front of the feed-forward (GPT-NeoX, Falcon-40B).
    pub parallel_two_norms: bool,
    /// The fused query/key/value projection is laid out per key/value group — `[q × (heads/kv_heads), k, v]`,
    /// one group after another — rather than as all queries, then all keys, then all values (GPT-NeoX, Falcon).
    pub qkv_grouped: bool,
    /// Query/key norms are mean-centred LayerNorms with a separate weight vector for every head
    /// (`heads × head_dim` and `kv_heads × head_dim` weights), applied before RoPE (Cohere Command-R+).
    pub qk_norm_heads: bool,
    /// Query/key norms are LayerNorms over `head_dim` with one shared weight and bias for every head,
    /// applied before RoPE (Phi with `qk_layernorm`).
    pub qk_layernorm_shared: bool,
}

impl Arch {
    /// Whether the block's single norm serves both branches (parallel residual with one norm: Phi-2, StableLM, Cohere).
    pub fn shares_norm(&self) -> bool {
        self.parallel_residual && !self.parallel_two_norms
    }
}

/// LongRoPE parameters. The short factors apply while the configured context is within
/// `original_max_position`, the long ones beyond it (as llama.cpp chooses); `attention_factor`
/// scales queries and keys once the context exceeds the original.
#[derive(Clone, Debug, PartialEq)]
pub struct LongRope {
    pub short: Vec<f32>,
    pub long: Vec<f32>,
    pub original_max_position: usize,
    pub attention_factor: f32,
}

/// How a mixture-of-experts checkpoint names and stores its experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeLayout {
    /// `mlp.gate` router, `mlp.experts.{e}.{gate,up,down}_proj`, optional `mlp.shared_expert*` (Qwen 2/3 MoE).
    Qwen,
    /// `block_sparse_moe.gate` router, `experts.{e}.{w1,w3,w2}` (Mixtral).
    Mixtral,
    /// `block_sparse_moe.router.layer`, fused `input_linear` `[E, 2·ff, dim]` / `output_linear` `[E, dim, ff]` (Granite MoE).
    GraniteFused,
    /// ggml naming: `ffn_gate_inp`, fused `ffn_{gate,up,down}_exps`, optional `*_shexp`.
    Gguf,
}

/// Mixture-of-experts feed-forward blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct Moe {
    pub experts: usize,
    pub top_k: usize,
    /// Renormalise the selected experts' routing weights to sum to 1.
    pub norm_topk: bool,
    /// Hidden width of one expert.
    pub expert_ff: usize,
    /// Width of the always-on shared expert, when there is one.
    pub shared_ff: Option<usize>,
    /// The shared expert's output is scaled by `sigmoid(shared_gate · x)` (Qwen 2 MoE).
    pub shared_gated: bool,
    pub layout: MoeLayout,
    /// Which layers use experts; the others keep an ordinary dense FFN of width `Config::ffn`.
    pub layers: Vec<bool>,
}

/// `rope_type: "llama3"` parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Llama3Rope {
    pub factor: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
    pub original_max_position: f32,
}

impl Llama3Rope {
    /// Rescales RoPE frequencies: high-frequency (short-wavelength) components are kept, low-frequency
    /// ones are divided by `factor`, and the band between is blended smoothly.
    pub fn apply(&self, freqs: &mut [f32]) {
        let low_wavelen = self.original_max_position / self.low_freq_factor;
        let high_wavelen = self.original_max_position / self.high_freq_factor;
        for f in freqs.iter_mut() {
            let wavelen = 2.0 * std::f32::consts::PI / *f;
            if wavelen < high_wavelen {
                continue;
            }
            if wavelen > low_wavelen {
                *f /= self.factor;
            } else {
                let smooth = (self.original_max_position / wavelen - self.low_freq_factor)
                    / (self.high_freq_factor - self.low_freq_factor);
                *f = (1.0 - smooth) * *f / self.factor + smooth * *f;
            }
        }
    }
}

impl Default for Arch {
    fn default() -> Self {
        Arch {
            norm_plus_one: false,
            embed_scale: None,
            activation: Activation::Silu,
            post_norms: false,
            qk_norm: false,
            attn_scale: None,
            attn_softcap: None,
            logit_softcap: None,
            sliding_window: None,
            local_layers: LocalLayers::EvenOnly,
            rope_local_theta: None,
            rope_linear_factor: 1.0,
            rope_llama3: None,
            moe: None,
            residual_scale: None,
            rotary_dim: None,
            longrope: None,
            embed_norm: false,
            qk_plain_norm: false,
            q_scale: None,
            gated_attention: false,
            rope_layers: None,
            post_norm_eps: None,
            final_norm_plain: false,
            output_multiplier: None,
            layer_norm: false,
            no_pre_norm: false,
            qk_norm_full: false,
            plain_mlp: false,
            tensor_style: TensorStyle::Standard,
            parallel_residual: false,
            norm_weightless: false,
            clip_qkv: None,
            rope_freq_factors: None,
            parallel_two_norms: false,
            qkv_grouped: false,
            qk_norm_heads: false,
            qk_layernorm_shared: false,
        }
    }
}

impl Arch {
    /// Whether layer `i` attends only to a recent window.
    pub fn is_local(&self, i: usize) -> bool {
        self.sliding_window.is_some()
            && match &self.local_layers {
                LocalLayers::List(l) => l.get(i).copied().unwrap_or(false),
                LocalLayers::All => true,
                LocalLayers::AllButEvery(n) => !(i + 1).is_multiple_of((*n).max(1)),
                LocalLayers::EvenOnly => i.is_multiple_of(2),
            }
    }
}

/// Architecture of a decoder-only transformer (RMSNorm, RoPE, GQA, gated FFN).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub arch: Arch,
    pub vocab: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub max_seq: usize,
    /// Rotate adjacent pairs (ggml layout) instead of split halves (Hugging Face layout).
    pub rope_interleaved: bool,
    /// The output projection reuses the embedding matrix.
    pub tie_embeddings: bool,
}

impl Config {
    /// A baseline Llama-style architecture to build on with struct-update syntax.
    pub fn default_arch() -> Config {
        Config {
            arch: Arch::default(),
            vocab: 1,
            dim: 1,
            layers: 1,
            heads: 1,
            kv_heads: 1,
            head_dim: 2,
            ffn: 1,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq: 2048,
            rope_interleaved: false,
            tie_embeddings: false,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(Error::Config(m.to_string()));
        if self.vocab == 0
            || self.dim == 0
            || self.layers == 0
            || self.heads == 0
            || self.kv_heads == 0
            || self.ffn == 0
        {
            return bad("every dimension must be positive");
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return bad("heads must be a multiple of kv_heads");
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return bad("head_dim must be even and positive");
        }
        if !(self.norm_eps > 0.0 && self.rope_theta > 0.0) || self.max_seq == 0 {
            return bad("norm_eps, rope_theta and max_seq must be positive");
        }
        if self.arch.sliding_window == Some(0)
            || self.arch.rope_linear_factor < 1.0
            || self.arch.attn_scale.is_some_and(|s| s.is_nan() || s <= 0.0)
        {
            return bad("sliding_window, rope scaling and attention scale are out of range");
        }
        Ok(())
    }

    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Reads a Hugging Face `config.json`.
    pub fn from_hf_json(text: &str) -> Result<Config> {
        let mut v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("config.json: {e}")))?;
        // multimodal wrappers keep the language model's settings under `text_config`
        if v.get("model_type").and_then(|m| m.as_str()) == Some("muse_glimmer")
            && let Some(tc) = v.get("text_config").cloned()
        {
            v = tc;
        }
        let falcon = matches!(
            v.get("model_type").and_then(|m| m.as_str()),
            Some("falcon" | "RefinedWeb" | "RefinedWebModel")
        );
        if falcon {
            // Falcon configs come in two spellings (`n_head`/`n_layer` and the transformers names) and describe the
            // key/value head count through three flags; settle all of that into the common keys first.
            let uget = |k: &str| v.get(k).and_then(|x| x.as_u64());
            let bflag = |k: &str| v.get(k).and_then(|b| b.as_bool());
            let heads = uget("num_attention_heads")
                .or(uget("n_head"))
                .ok_or_else(|| Error::Config("config.json lacks 'num_attention_heads'".into()))?;
            let new_arch = bflag("new_decoder_architecture").unwrap_or(false);
            if bflag("alibi") == Some(true) {
                return Err(Error::Config(
                    "Falcon with ALiBi position biases is not supported".into(),
                ));
            }
            // transformers: the configured count applies to the new architecture and to non-multi-query models; else one
            let kv = if new_arch || bflag("multi_query") == Some(false) {
                uget("num_kv_heads").or(uget("n_head_kv")).unwrap_or(heads)
            } else {
                1
            };
            let ffn_hidden = uget("ffn_hidden_size");
            let layers_n = uget("num_hidden_layers").or(uget("n_layer"));
            let dim = uget("hidden_size")
                .ok_or_else(|| Error::Config("config.json lacks 'hidden_size'".into()))?;
            let m = v
                .as_object_mut()
                .ok_or_else(|| Error::Config("config.json is not an object".into()))?;
            m.insert("num_attention_heads".into(), heads.into());
            m.insert("num_key_value_heads".into(), kv.into());
            if let Some(n) = layers_n {
                m.insert("num_hidden_layers".into(), n.into());
            }
            let ffn = ffn_hidden.unwrap_or(4 * dim);
            m.insert("intermediate_size".into(), ffn.into());
            m.entry("tie_word_embeddings").or_insert(true.into());
        }
        let num = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
        let need =
            |k: &str| num(k).ok_or_else(|| Error::Config(format!("config.json lacks '{k}'")));
        let dim = need("hidden_size")?;
        let heads = need("num_attention_heads")?;
        let model_type = v
            .get("model_type")
            .and_then(|m| m.as_str())
            .unwrap_or("llama");
        let f = |k: &str| v.get(k).and_then(|x| x.as_f64());
        // transformers 5 nests the rotary fraction under `rope_parameters`; older files keep it at the top level
        let partial_rotary = f("partial_rotary_factor").or_else(|| {
            v.pointer("/rope_parameters/partial_rotary_factor")
                .and_then(|x| x.as_f64())
        });
        let mut arch = Arch::default();
        if model_type.starts_with("gemma") {
            arch.norm_plus_one = true;
            arch.embed_scale = Some((dim as f32).sqrt());
            arch.activation = Activation::GeluTanh;
            arch.attn_scale = f("query_pre_attn_scalar").map(|q| (1.0 / q.sqrt()) as f32);
            arch.sliding_window = num("sliding_window");
            match model_type {
                "gemma3_text" | "gemma3" => {
                    arch.post_norms = true;
                    arch.qk_norm = true;
                    arch.local_layers =
                        LocalLayers::AllButEvery(num("sliding_window_pattern").unwrap_or(6));
                    arch.rope_local_theta =
                        Some(f("rope_local_base_freq").unwrap_or(10_000.0) as f32);
                }
                "gemma2" => {
                    arch.post_norms = true;
                    arch.local_layers = LocalLayers::EvenOnly;
                    arch.attn_softcap = f("attn_logit_softcapping").map(|x| x as f32);
                    arch.logit_softcap = f("final_logit_softcapping").map(|x| x as f32);
                }
                _ => arch.sliding_window = None, // Gemma 1 has no local attention
            }
            if let Some(rs) = v.get("rope_scaling").filter(|r| !r.is_null()) {
                let kind = rs
                    .get("rope_type")
                    .or_else(|| rs.get("type"))
                    .and_then(|t| t.as_str())
                    .unwrap_or("linear");
                if kind != "linear" {
                    return Err(Error::Config(format!(
                        "rope scaling '{kind}' is not supported"
                    )));
                }
                arch.rope_linear_factor =
                    rs.get("factor").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
            }
        } else if model_type == "phi3" {
            let max_pos = num("max_position_embeddings").unwrap_or(4096);
            let orig = num("original_max_position_embeddings").unwrap_or(max_pos);
            if let Some(rs) = v.get("rope_scaling").filter(|r| !r.is_null()) {
                let kind = rs
                    .get("rope_type")
                    .or_else(|| rs.get("type"))
                    .and_then(|t| t.as_str())
                    .unwrap_or("");
                if !matches!(kind, "su" | "longrope") {
                    return Err(Error::Config(format!(
                        "phi3 rope scaling '{kind}' is not supported"
                    )));
                }
                let list = |k: &str| {
                    rs.get(k).and_then(|a| a.as_array()).map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_f64())
                            .map(|x| x as f32)
                            .collect::<Vec<f32>>()
                    })
                };
                let (short, long) = (list("short_factor"), list("long_factor"));
                let (Some(short), Some(long)) = (short, long) else {
                    return Err(Error::Config(
                        "longrope needs short_factor and long_factor".into(),
                    ));
                };
                let scale = max_pos as f64 / orig as f64;
                let attention_factor = if scale <= 1.0 {
                    1.0
                } else {
                    (1.0 + scale.ln() / (orig as f64).ln()).sqrt() as f32
                };
                arch.longrope = Some(LongRope {
                    short,
                    long,
                    original_max_position: orig,
                    attention_factor,
                });
            }
            if let Some(p) = partial_rotary {
                let hd = num("head_dim").unwrap_or(dim / heads.max(1));
                arch.rotary_dim = Some(((hd as f64 * p) as usize) & !1);
            }
        } else if matches!(
            model_type,
            "qwen2_moe" | "qwen3_moe" | "mixtral" | "granitemoe"
        ) {
            let layers_n = need("num_hidden_layers")?;
            let (experts, layout, expert_ff, norm_default) = match model_type {
                "mixtral" => (
                    num("num_local_experts").or(num("num_experts")),
                    MoeLayout::Mixtral,
                    need("intermediate_size")?,
                    true,
                ),
                "granitemoe" => (
                    num("num_local_experts").or(num("num_experts")),
                    MoeLayout::GraniteFused,
                    need("intermediate_size")?,
                    true,
                ),
                _ => (
                    num("num_experts"),
                    MoeLayout::Qwen,
                    need("moe_intermediate_size")?,
                    model_type == "qwen3_moe",
                ),
            };
            let experts = experts
                .ok_or_else(|| Error::Config("config.json lacks the number of experts".into()))?;
            let top_k = need("num_experts_per_tok")?;
            if top_k == 0 || top_k > experts {
                return Err(Error::Config(format!(
                    "num_experts_per_tok {top_k} must be between 1 and {experts}"
                )));
            }
            let step = num("decoder_sparse_step").unwrap_or(1).max(1);
            let dense: Vec<usize> = v
                .get("mlp_only_layers")
                .and_then(|a| a.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64())
                        .map(|x| x as usize)
                        .collect()
                })
                .unwrap_or_default();
            let layers = (0..layers_n)
                .map(|i| !dense.contains(&i) && (i + 1) % step == 0)
                .collect();
            arch.moe = Some(Moe {
                experts,
                top_k,
                norm_topk: v
                    .get("norm_topk_prob")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(norm_default),
                expert_ff,
                shared_ff: num("shared_expert_intermediate_size").filter(|n| *n > 0),
                shared_gated: model_type == "qwen2_moe",
                layout,
                layers,
            });
            arch.qk_norm = model_type == "qwen3_moe";
            if model_type == "granitemoe" {
                set_granite_multipliers(&mut arch, &v);
            }
        } else if model_type == "muse_glimmer_text" {
            let f32of = |k: &str| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32);
            arch.norm_plus_one = true;
            arch.embed_norm = true;
            arch.qk_plain_norm = true;
            arch.q_scale = f32of("qk_scale_factor");
            arch.gated_attention = true;
            arch.post_norms = true;
            arch.final_norm_plain = true;
            arch.post_norm_eps = f32of("post_norm_eps");
            arch.output_multiplier = f32of("output_multiplier");
            arch.logit_softcap = f32of("final_logit_softcapping");
            arch.sliding_window = num("sliding_window");
            if let Some(types) = v.get("layer_types").and_then(|t| t.as_array()) {
                arch.local_layers = LocalLayers::List(
                    types
                        .iter()
                        .map(|t| t.as_str() == Some("sliding_attention"))
                        .collect(),
                );
            }
            if let Some(th) = v.get("layer_rope_theta").and_then(|t| t.as_array()) {
                arch.rope_layers = Some(
                    th.iter()
                        .map(|x| x.as_f64().unwrap_or(0.0) != 0.0)
                        .collect(),
                );
            }
        } else if !matches!(
            model_type,
            "llama"
                | "mistral"
                | "qwen2"
                | "qwen3"
                | "phi3"
                | "qwen2_moe"
                | "qwen3_moe"
                | "mixtral"
                | "granitemoe"
                | "granite"
                | "smollm3"
                | "olmo"
                | "stablelm"
                | "starcoder2"
                | "phi"
                | "olmo2"
                | "gpt_neox"
                | "mimo"
                | "cohere"
                | "falcon"
                | "RefinedWeb"
                | "RefinedWebModel"
        ) {
            return Err(Error::Config(format!(
                "model_type '{model_type}' is not a supported architecture"
            )));
        } else if model_type == "qwen3" {
            arch.qk_norm = true;
        } else if model_type == "granite" {
            set_granite_multipliers(&mut arch, &v);
        } else if model_type == "starcoder2" {
            arch.layer_norm = true;
            arch.plain_mlp = true;
            arch.tensor_style = TensorStyle::Starcoder2;
            arch.sliding_window = num("sliding_window").filter(|w| *w > 0);
            arch.local_layers = LocalLayers::All;
        } else if model_type == "phi" {
            if v.get("qk_layernorm").and_then(|b| b.as_bool()) == Some(true) {
                arch.qk_norm = true;
                arch.qk_layernorm_shared = true;
            }
            arch.layer_norm = true;
            arch.plain_mlp = true;
            arch.parallel_residual = true;
            arch.tensor_style = TensorStyle::Phi;
            if let Some(p) = partial_rotary {
                let hd = num("head_dim").unwrap_or(dim / heads.max(1));
                arch.rotary_dim = Some(((hd as f64 * p) as usize) & !1);
            }
        } else if model_type == "gpt_neox" {
            arch.layer_norm = true;
            arch.plain_mlp = true;
            arch.parallel_residual = v
                .get("use_parallel_residual")
                .and_then(|b| b.as_bool())
                .unwrap_or(true);
            arch.parallel_two_norms = true;
            arch.qkv_grouped = true;
            arch.activation = Activation::Gelu;
            arch.tensor_style = TensorStyle::NeoX;
            let hd = num("head_dim").unwrap_or(dim / heads.max(1));
            let pct = f("partial_rotary_factor")
                .or_else(|| f("rotary_pct"))
                .or_else(|| {
                    v.pointer("/rope_parameters/partial_rotary_factor")
                        .and_then(|x| x.as_f64())
                })
                .unwrap_or(0.25);
            arch.rotary_dim = Some(((hd as f64 * pct) as usize) & !1);
        } else if model_type == "cohere" {
            // Command-R: one LayerNorm (no bias) in front of a parallel attention + feed-forward block,
            // interleaved rotary, and logits multiplied by `logit_scale`
            arch.layer_norm = true;
            arch.parallel_residual = true;
            arch.output_multiplier = Some(f("logit_scale").unwrap_or(0.0625) as f32);
            if v.get("use_qk_norm").and_then(|b| b.as_bool()) == Some(true) {
                arch.qk_norm = true;
                arch.qk_norm_heads = true;
            }
        } else if falcon {
            let flag = |k: &str| v.get(k).and_then(|b| b.as_bool());
            let new_arch = flag("new_decoder_architecture").unwrap_or(false);
            // old-style models decide through `parallel_attn`; the new architecture is always parallel
            arch.parallel_residual = new_arch || flag("parallel_attn").unwrap_or(true);
            arch.parallel_two_norms = new_arch && num("num_ln_in_parallel_attn") != Some(1);
            arch.layer_norm = true;
            arch.plain_mlp = true;
            arch.qkv_grouped = true;
            arch.activation = Activation::Gelu;
            arch.tensor_style = if arch.parallel_two_norms {
                TensorStyle::FalconTwoNorms
            } else {
                TensorStyle::Falcon
            };
        } else if model_type == "olmo2" {
            arch.post_norms = true;
            arch.no_pre_norm = true;
            arch.qk_norm = true;
            arch.qk_norm_full = true;
        } else if model_type == "mistral" {
            // Mistral's sliding window applies to every layer
            arch.sliding_window = num("sliding_window").filter(|w| *w > 0);
            arch.local_layers = LocalLayers::All;
        } else if model_type == "olmo" {
            arch.layer_norm = true;
            arch.norm_weightless = true;
            arch.clip_qkv = v
                .get("clip_qkv")
                .and_then(|x| x.as_f64())
                .filter(|x| *x > 0.0)
                .map(|x| x as f32);
        } else if model_type == "stablelm" {
            arch.parallel_residual =
                v.get("use_parallel_residual").and_then(|b| b.as_bool()) == Some(true);
            if v.get("qk_layernorm").and_then(|b| b.as_bool()) == Some(true) {
                arch.qk_norm = true;
                arch.qk_norm_heads = true;
            }
            arch.layer_norm = true;
            if let Some(p) = partial_rotary {
                let hd = num("head_dim").unwrap_or(dim / heads.max(1));
                arch.rotary_dim = Some(((hd as f64 * p) as usize) & !1);
            }
        }
        if matches!(model_type, "smollm3" | "qwen2" | "qwen3")
            && v.get("use_sliding_window").and_then(|b| b.as_bool()) == Some(true)
        {
            // per-layer attention kinds, as written by recent transformers versions
            arch.sliding_window = num("sliding_window").filter(|w| *w > 0);
            if let Some(types) = v.get("layer_types").and_then(|t| t.as_array()) {
                arch.local_layers = LocalLayers::List(
                    types
                        .iter()
                        .map(|t| t.as_str() == Some("sliding_attention"))
                        .collect(),
                );
            }
        }
        if model_type == "smollm3" {
            // `no_rope_layers[i] == 0` marks a layer that uses no rotary embedding at all
            if let Some(flags) = v.get("no_rope_layers").and_then(|t| t.as_array()) {
                arch.rope_layers =
                    Some(flags.iter().map(|x| x.as_i64().unwrap_or(1) != 0).collect());
            }
        }
        if model_type.starts_with("gemma") || model_type == "phi3" {
            // handled above
        } else if let Some(rs) = v.get("rope_scaling").filter(|r| !r.is_null()) {
            let kind = rs
                .get("rope_type")
                .or_else(|| rs.get("type"))
                .and_then(|t| t.as_str())
                .unwrap_or("default");
            let fnum = |k: &str| rs.get(k).and_then(|x| x.as_f64()).map(|x| x as f32);
            match kind {
                "default" => {}
                "linear" => arch.rope_linear_factor = fnum("factor").unwrap_or(1.0),
                "llama3" => {
                    arch.rope_llama3 = Some(Llama3Rope {
                        factor: fnum("factor").ok_or_else(|| {
                            Error::Config("rope_scaling.factor is required".into())
                        })?,
                        low_freq_factor: fnum("low_freq_factor").unwrap_or(1.0),
                        high_freq_factor: fnum("high_freq_factor").unwrap_or(4.0),
                        original_max_position: fnum("original_max_position_embeddings")
                            .unwrap_or(8192.0),
                    })
                }
                other => {
                    return Err(Error::Config(format!(
                        "rope scaling '{other}' is not supported"
                    )));
                }
            }
        }
        let ffn_width = if arch.moe.is_some() && num("intermediate_size").is_none() {
            arch.moe.as_ref().map_or(0, |m| m.expert_ff)
        } else {
            need("intermediate_size")?
        };
        // the feed-forward activation is whatever the config names (Gemma's tanh GELU stays the default there)
        // (Gemma 1 configs say "gelu" but its reference code uses the tanh form, so only `hidden_activation` counts there)
        let act_name = if model_type.starts_with("gemma") {
            v.get("hidden_activation")
        } else {
            v.get("hidden_activation").or_else(|| v.get("hidden_act"))
        };
        if let Some(name) = act_name.and_then(|a| a.as_str()) {
            arch.activation = Activation::from_name(name)
                .ok_or_else(|| Error::Config(format!("activation '{name}' is not supported")))?;
        }
        let cfg = Config {
            arch,
            vocab: need("vocab_size")?,
            dim,
            layers: need("num_hidden_layers")?,
            heads,
            kv_heads: num("num_key_value_heads").unwrap_or(heads),
            head_dim: num("head_dim").unwrap_or(dim / heads.max(1)),
            ffn: ffn_width,
            norm_eps: v
                .get("rms_norm_eps")
                .or_else(|| v.get("layer_norm_eps"))
                .or_else(|| v.get("layer_norm_epsilon"))
                .or_else(|| v.get("norm_epsilon"))
                .and_then(|x| x.as_f64())
                .unwrap_or(1e-5) as f32,
            rope_theta: v
                .get("rope_theta")
                .or_else(|| v.get("rotary_emb_base"))
                .or_else(|| v.pointer("/rope_parameters/rope_theta"))
                .and_then(|x| x.as_f64())
                .unwrap_or(10_000.0) as f32,
            max_seq: num("max_position_embeddings").unwrap_or(4096),
            rope_interleaved: model_type == "cohere",
            tie_embeddings: v
                .get("tie_word_embeddings")
                .and_then(|x| x.as_bool())
                .unwrap_or(model_type == "cohere"),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Infers the shape from tensor names and shapes. `heads` cannot be read
    /// from weights, so the caller supplies it (or the manifest's
    /// `num_attention_heads` architecture parameter is used).
    pub fn infer(manifest: &Manifest, heads: Option<usize>) -> Result<Config> {
        let scheme = crate::loader::detect_scheme(manifest)
            .ok_or_else(|| Error::Config("no Llama-style tensor names found".into()))?;
        let names = scheme.names();
        let shape = |n: &str| {
            manifest
                .tensor(n)
                .map(|t| crate::loader::shape_2d(t, scheme))
        };
        let (vocab, dim) = shape(names.embed)
            .and_then(|s| s.ok())
            .ok_or_else(|| Error::MissingTensor(names.embed.into()))?;
        let layers = (0..)
            .take_while(|i| manifest.tensor(&names.layer(*i, names.q)).is_some())
            .count();
        let params = &manifest.architecture.parameters;
        let param = |k: &str| params.get(k).and_then(|s| s.parse::<f64>().ok());
        let heads = heads
            .or(param("num_attention_heads").map(|x| x as usize))
            .ok_or_else(|| {
                Error::Config(
                    "number of attention heads is required (not derivable from weights)".into(),
                )
            })?;
        if heads == 0 || !dim.is_multiple_of(heads) {
            return Err(Error::Config(format!(
                "dim {dim} is not divisible by {heads} heads"
            )));
        }
        let head_dim = dim / heads;
        let (kv_rows, _) = shape(&names.layer(0, names.k))
            .and_then(|s| s.ok())
            .ok_or_else(|| Error::MissingTensor(names.layer(0, names.k)))?;
        let (ffn, _) = shape(&names.layer(0, names.gate))
            .and_then(|s| s.ok())
            .ok_or_else(|| Error::MissingTensor(names.layer(0, names.gate)))?;
        let cfg = Config {
            arch: Arch::default(),
            vocab,
            dim,
            layers,
            heads,
            kv_heads: kv_rows / head_dim,
            head_dim,
            ffn,
            norm_eps: param("rms_norm_eps").unwrap_or(1e-5) as f32,
            rope_theta: param("rope_theta").unwrap_or(10_000.0) as f32,
            max_seq: param("max_position_embeddings")
                .map(|x| x as usize)
                .unwrap_or(4096),
            rope_interleaved: scheme == crate::loader::Scheme::Gguf,
            tie_embeddings: manifest.tensor(names.output).is_none(),
        };
        if layers == 0 {
            return Err(Error::Config("no transformer layers found".into()));
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Granite's four scalar multipliers (embedding, attention scale, residual, logits).
fn set_granite_multipliers(arch: &mut Arch, v: &serde_json::Value) {
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32);
    arch.embed_scale = f("embedding_multiplier");
    arch.attn_scale = f("attention_multiplier");
    arch.residual_scale = f("residual_multiplier");
    arch.output_multiplier = f("logits_scaling").filter(|x| *x > 0.0).map(|x| 1.0 / x);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(extra: &str) -> Config {
        Config::from_hf_json(&format!(r#"{{"vocab_size":100,"hidden_size":16,"num_hidden_layers":4,"num_attention_heads":4,"intermediate_size":32,{extra}}}"#)).unwrap()
    }

    #[test]
    fn the_rotary_fraction_is_read_from_the_top_level_or_from_rope_parameters() {
        let top = cfg(r#""model_type":"stablelm","head_dim":16,"partial_rotary_factor":0.25"#);
        let nested = cfg(
            r#""model_type":"stablelm","head_dim":16,"rope_parameters":{"partial_rotary_factor":0.25,"rope_theta":10000.0}"#,
        );
        assert_eq!(
            (top.arch.rotary_dim, nested.arch.rotary_dim),
            (Some(4), Some(4))
        );
        let p = cfg(r#""model_type":"phi","qk_layernorm":true"#);
        assert!(p.arch.qk_norm && p.arch.qk_layernorm_shared && !p.arch.qk_norm_heads);
        let q = cfg(r#""model_type":"stablelm","qk_layernorm":true"#);
        assert!(q.arch.qk_norm && q.arch.qk_norm_heads);
    }

    #[test]
    fn cohere_reads_parallel_layernorm_interleaved_rope_and_logit_scale() {
        let c = cfg(r#""model_type":"cohere","logit_scale":0.125,"use_qk_norm":true"#);
        assert!(
            c.arch.layer_norm
                && c.arch.parallel_residual
                && c.arch.shares_norm()
                && c.rope_interleaved
                && c.tie_embeddings
        );
        assert!(c.arch.qk_norm && c.arch.qk_norm_heads);
        assert_eq!(c.arch.output_multiplier, Some(0.125));
        let d = cfg(r#""model_type":"cohere""#);
        assert!(
            !d.arch.qk_norm && d.arch.output_multiplier == Some(0.0625),
            "the HF default logit_scale is 0.0625"
        );
        let l = cfg(r#""model_type":"llama""#);
        assert!(!l.rope_interleaved && !l.arch.qk_norm_heads);
    }

    #[test]
    fn granite_multipliers_and_smollm3_layer_kinds_come_from_the_config() {
        let g = cfg(
            r#""model_type":"granite","embedding_multiplier":12.0,"attention_multiplier":0.25,"residual_multiplier":0.22,"logits_scaling":8.0"#,
        );
        assert_eq!(
            (g.arch.embed_scale, g.arch.attn_scale, g.arch.residual_scale),
            (Some(12.0), Some(0.25), Some(0.22))
        );
        assert_eq!(g.arch.output_multiplier, Some(0.125));
        let s = cfg(
            r#""model_type":"smollm3","no_rope_layers":[1,1,1,0],"use_sliding_window":true,"sliding_window":64,"layer_types":["full_attention","sliding_attention","full_attention","sliding_attention"]"#,
        );
        assert_eq!(s.arch.rope_layers, Some(vec![true, true, true, false]));
        assert_eq!(s.arch.sliding_window, Some(64));
        assert!(
            matches!(&s.arch.local_layers, LocalLayers::List(l) if l == &[false, true, false, true])
        );
        let o = cfg(r#""model_type":"olmo","clip_qkv":8.0"#);
        assert!(o.arch.layer_norm && o.arch.norm_weightless && !o.arch.parallel_residual);
        assert_eq!(o.arch.clip_qkv, Some(8.0));
        let st = cfg(
            r#""model_type":"stablelm","use_parallel_residual":true,"partial_rotary_factor":0.5,"layer_norm_eps":1e-5"#,
        );
        assert!(st.arch.layer_norm && st.arch.parallel_residual);
        assert_eq!(st.arch.rotary_dim, Some(2));
        let o2 = cfg(r#""model_type":"olmo2""#);
        assert!(
            o2.arch.no_pre_norm
                && o2.arch.post_norms
                && o2.arch.qk_norm
                && o2.arch.qk_norm_full
                && !o2.arch.layer_norm
        );
        let sc = cfg(r#""model_type":"starcoder2","sliding_window":128,"norm_epsilon":1e-5"#);
        assert!(sc.arch.layer_norm && sc.arch.plain_mlp && !sc.arch.parallel_residual);
        assert_eq!(
            (sc.arch.tensor_style, sc.arch.sliding_window),
            (TensorStyle::Starcoder2, Some(128))
        );
        assert!(
            (0..4).all(|i| sc.arch.is_local(i)),
            "every layer is windowed"
        );
        let phi = cfg(r#""model_type":"phi","partial_rotary_factor":0.5,"hidden_act":"gelu_new""#);
        assert!(phi.arch.layer_norm && phi.arch.plain_mlp && phi.arch.parallel_residual);
        assert_eq!(
            (
                phi.arch.tensor_style,
                phi.arch.activation,
                phi.arch.rotary_dim
            ),
            (TensorStyle::Phi, Activation::GeluTanh, Some(2))
        );
        assert_eq!(
            cfg(r#""model_type":"mistral","sliding_window":null"#)
                .arch
                .sliding_window,
            None
        );
        // sliding windows stay off unless the config switches them on
        assert_eq!(
            cfg(r#""model_type":"qwen2","sliding_window":64,"use_sliding_window":false"#)
                .arch
                .sliding_window,
            None
        );
    }

    #[test]
    fn llama3_rope_scaling_keeps_fast_frequencies_slows_slow_ones_and_blends_between() {
        let l3 = Llama3Rope {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position: 8192.0,
        };
        let tau = 2.0 * std::f32::consts::PI;
        // wavelengths: 100 (< 2048: unchanged), 20000 (> 8192: divided by 8), 4096 (in between)
        let mut f = [tau / 100.0, tau / 20000.0, tau / 4096.0];
        let orig = f;
        l3.apply(&mut f);
        assert_eq!(f[0], orig[0]);
        assert!((f[1] - orig[1] / 8.0).abs() < 1e-9);
        let smooth = (8192.0 / 4096.0 - 1.0) / (4.0 - 1.0);
        assert!((f[2] - ((1.0 - smooth) * orig[2] / 8.0 + smooth * orig[2])).abs() < 1e-9);
        assert!(f[2] < orig[2] && f[2] > orig[2] / 8.0);
    }

    #[test]
    fn hf_llama_rope_scaling_is_parsed_and_unknown_kinds_are_refused() {
        let base = |rs: &str| {
            format!(
                r#"{{"vocab_size":10,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":64,"rope_scaling":{rs}}}"#
            )
        };
        let c = Config::from_hf_json(&base(r#"{"rope_type":"llama3","factor":32.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":8192}"#)).unwrap();
        assert_eq!(c.arch.rope_llama3.unwrap().factor, 32.0);
        assert_eq!(
            Config::from_hf_json(&base(r#"{"type":"linear","factor":4.0}"#))
                .unwrap()
                .arch
                .rope_linear_factor,
            4.0
        );
        assert!(Config::from_hf_json(&base(r#"{"rope_type":"yarn","factor":4.0}"#)).is_err());
        assert!(
            Config::from_hf_json(&base("null"))
                .unwrap()
                .arch
                .rope_llama3
                .is_none()
        );
    }

    #[test]
    fn hf_config_parses_with_defaults() {
        let c = Config::from_hf_json(r#"{"vocab_size":32000,"hidden_size":4096,"num_hidden_layers":32,"num_attention_heads":32,"intermediate_size":11008,"rms_norm_eps":1e-6,"rope_theta":500000.0}"#).unwrap();
        assert_eq!(
            (
                c.vocab, c.dim, c.layers, c.heads, c.kv_heads, c.head_dim, c.ffn
            ),
            (32000, 4096, 32, 32, 32, 128, 11008)
        );
        assert_eq!(c.rope_theta, 500000.0);
        let g = Config::from_hf_json(r#"{"vocab_size":10,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":2,"intermediate_size":128,"tie_word_embeddings":true}"#).unwrap();
        assert_eq!(
            (g.kv_heads, g.q_dim(), g.kv_dim(), g.tie_embeddings),
            (2, 64, 16, true)
        );
    }

    #[test]
    fn invalid_configs_are_refused() {
        assert!(Config::from_hf_json("{}").is_err());
        assert!(Config::from_hf_json("not json").is_err());
        let bad = r#"{"vocab_size":10,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":3,"intermediate_size":128}"#;
        assert!(
            Config::from_hf_json(bad).is_err(),
            "8 heads cannot share 3 kv heads"
        );
    }
}
