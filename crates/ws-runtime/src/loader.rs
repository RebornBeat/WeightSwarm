//! Building a [`Model`] from tensors served by a [`WeightProvider`].

use crate::config::MoeLayout;
use crate::matrix::Matrix;
use crate::model::{
    Expert, ExpertSource, Ffn, Layer, LayerSource, Model, MoeFfn, ResidentExperts, SharedExpert,
};
use crate::{Config, Error, Result};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use ws_core::manifest::{Manifest, TensorEntry};
use ws_provider::{ReadOptions, WeightProvider};
use ws_quant::blob::Blob;
use ws_quant::convert::decode_float;
use ws_quant::formats::Format;

/// How tensors are named, which also decides the RoPE layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// Hugging Face (`model.layers.N.self_attn.q_proj.weight`).
    Hf,
    /// GGUF / ggml (`blk.N.attn_q.weight`).
    Gguf,
    /// Hugging Face with the language model nested in a multimodal wrapper
    /// (`model.language_model.layers.N…`).
    HfNested,
    /// The older spelling of the same (`language_model.model.layers.N…`, as LLaVA checkpoints are published).
    HfWrapped,
    /// GPT-NeoX / Pythia (`gpt_neox.layers.N.attention.query_key_value.weight`).
    HfNeoX,
    /// Falcon (`transformer.h.N.self_attention.query_key_value.weight`).
    HfFalcon,
}

pub struct Names {
    pub embed: &'static str,
    pub output: &'static str,
    pub final_norm: &'static str,
    prefix: &'static str,
    pub attn_norm: &'static str,
    pub q: &'static str,
    pub k: &'static str,
    pub v: &'static str,
    pub o: &'static str,
    pub ffn_norm: &'static str,
    pub gate: &'static str,
    pub up: &'static str,
    pub down: &'static str,
    /// The norm in front of the FFN when the architecture also has post-norms (Gemma 2/3).
    pub pre_ffn_alt: &'static str,
    pub post_attn: &'static str,
    pub post_ffn: &'static str,
    pub q_norm: &'static str,
    pub k_norm: &'static str,
    pub bq: &'static str,
    pub bk: &'static str,
    pub bv: &'static str,
    pub attn_gate: &'static str,
    /// Fused projections (Phi-3): all of q, k, v in one matrix / gate and up in one matrix.
    pub qkv: &'static str,
    pub gate_up: &'static str,
}

impl Names {
    pub fn layer(&self, i: usize, suffix: &str) -> String {
        format!("{}.{}.{}", self.prefix, i, suffix)
    }
}

impl Scheme {
    /// The names for a model of this architecture: the scheme's, with the family's own conventions applied.
    pub fn names_for(self, arch: &crate::config::Arch) -> Names {
        use crate::config::TensorStyle;
        let mut n = self.names();
        if let Some(m) = &arch.mla {
            // the two halves of the key/value projection stand in for separate key and value matrices
            if m.q_rank.is_some() {
                n.q = "self_attn.q_b_proj.weight";
            }
            n.k = "self_attn.kv_b_proj.weight";
            n.v = "self_attn.kv_a_proj_with_mqa.weight";
        }
        match (self, arch.tensor_style) {
            (Scheme::Hf | Scheme::HfNested | Scheme::HfWrapped, TensorStyle::Starcoder2) => Names {
                up: "mlp.c_fc.weight",
                down: "mlp.c_proj.weight",
                ..n
            },
            (Scheme::HfFalcon, TensorStyle::FalconTwoNorms) => Names {
                attn_norm: "ln_attn.weight",
                ffn_norm: "ln_mlp.weight",
                ..n
            },
            (Scheme::Hf | Scheme::HfNested | Scheme::HfWrapped, TensorStyle::Phi) => Names {
                q_norm: "self_attn.q_layernorm.weight",
                k_norm: "self_attn.k_layernorm.weight",
                o: "self_attn.dense.weight",
                up: "mlp.fc1.weight",
                down: "mlp.fc2.weight",
                final_norm: "model.final_layernorm.weight",
                ..n
            },
            (Scheme::Hf | Scheme::HfNested | Scheme::HfWrapped, TensorStyle::Glm4) => Names {
                pre_ffn_alt: "post_attention_layernorm.weight",
                post_attn: "post_self_attn_layernorm.weight",
                post_ffn: "post_mlp_layernorm.weight",
                ..n
            },
            (Scheme::Hf | Scheme::HfNested | Scheme::HfWrapped, TensorStyle::Hunyuan) => Names {
                q_norm: "self_attn.query_layernorm.weight",
                k_norm: "self_attn.key_layernorm.weight",
                ..n
            },
            _ => n,
        }
    }

    pub fn names(self) -> Names {
        match self {
            Scheme::Hf => Names {
                embed: "model.embed_tokens.weight",
                output: "lm_head.weight",
                final_norm: "model.norm.weight",
                prefix: "model.layers",
                attn_norm: "input_layernorm.weight",
                q: "self_attn.q_proj.weight",
                k: "self_attn.k_proj.weight",
                v: "self_attn.v_proj.weight",
                o: "self_attn.o_proj.weight",
                ffn_norm: "post_attention_layernorm.weight",
                gate: "mlp.gate_proj.weight",
                up: "mlp.up_proj.weight",
                down: "mlp.down_proj.weight",
                pre_ffn_alt: "pre_feedforward_layernorm.weight",
                post_attn: "post_attention_layernorm.weight",
                post_ffn: "post_feedforward_layernorm.weight",
                q_norm: "self_attn.q_norm.weight",
                k_norm: "self_attn.k_norm.weight",
                bq: "self_attn.q_proj.bias",
                bk: "self_attn.k_proj.bias",
                bv: "self_attn.v_proj.bias",
                attn_gate: "self_attn.gate_proj.weight",
                qkv: "self_attn.qkv_proj.weight",
                gate_up: "mlp.gate_up_proj.weight",
            },
            Scheme::HfNested => Names {
                embed: "model.language_model.embed_tokens.weight",
                output: "lm_head.weight",
                final_norm: "model.language_model.norm.weight",
                prefix: "model.language_model.layers",
                ..Scheme::Hf.names()
            },
            Scheme::HfWrapped => Names {
                embed: "language_model.model.embed_tokens.weight",
                output: "language_model.lm_head.weight",
                final_norm: "language_model.model.norm.weight",
                prefix: "language_model.model.layers",
                ..Scheme::Hf.names()
            },
            Scheme::HfNeoX => Names {
                embed: "gpt_neox.embed_in.weight",
                output: "embed_out.weight",
                final_norm: "gpt_neox.final_layer_norm.weight",
                prefix: "gpt_neox.layers",
                attn_norm: "input_layernorm.weight",
                // the projections are fused; these names never exist, which selects the fused path
                q: "attention.q_proj.weight",
                k: "attention.k_proj.weight",
                v: "attention.v_proj.weight",
                o: "attention.dense.weight",
                ffn_norm: "post_attention_layernorm.weight",
                gate: "mlp.gate_proj.weight",
                up: "mlp.dense_h_to_4h.weight",
                down: "mlp.dense_4h_to_h.weight",
                pre_ffn_alt: "post_attention_layernorm.weight",
                post_attn: "post_attention_layernorm.weight",
                post_ffn: "post_attention_layernorm.weight",
                q_norm: "attention.q_norm.weight",
                k_norm: "attention.k_norm.weight",
                bq: "attention.q_proj.bias",
                bk: "attention.k_proj.bias",
                bv: "attention.v_proj.bias",
                attn_gate: "attention.gate_proj.weight",
                qkv: "attention.query_key_value.weight",
                gate_up: "mlp.gate_up_proj.weight",
            },
            Scheme::HfFalcon => Names {
                embed: "transformer.word_embeddings.weight",
                final_norm: "transformer.ln_f.weight",
                prefix: "transformer.h",
                attn_norm: "input_layernorm.weight",
                q: "self_attention.q_proj.weight",
                k: "self_attention.k_proj.weight",
                v: "self_attention.v_proj.weight",
                o: "self_attention.dense.weight",
                q_norm: "self_attention.q_norm.weight",
                k_norm: "self_attention.k_norm.weight",
                bq: "self_attention.q_proj.bias",
                bk: "self_attention.k_proj.bias",
                bv: "self_attention.v_proj.bias",
                attn_gate: "self_attention.gate_proj.weight",
                qkv: "self_attention.query_key_value.weight",
                ..Scheme::HfNeoX.names()
            },
            Scheme::Gguf => Names {
                embed: "token_embd.weight",
                output: "output.weight",
                final_norm: "output_norm.weight",
                prefix: "blk",
                attn_norm: "attn_norm.weight",
                q: "attn_q.weight",
                k: "attn_k.weight",
                v: "attn_v.weight",
                o: "attn_output.weight",
                ffn_norm: "ffn_norm.weight",
                gate: "ffn_gate.weight",
                up: "ffn_up.weight",
                down: "ffn_down.weight",
                pre_ffn_alt: "ffn_norm.weight",
                post_attn: "post_attention_norm.weight",
                post_ffn: "post_ffw_norm.weight",
                q_norm: "attn_q_norm.weight",
                k_norm: "attn_k_norm.weight",
                bq: "attn_q.bias",
                bk: "attn_k.bias",
                bv: "attn_v.bias",
                attn_gate: "attn_gate.weight",
                qkv: "attn_qkv.weight",
                gate_up: "ffn_gate_up.weight",
            },
        }
    }
}

pub fn detect_scheme(m: &Manifest) -> Option<Scheme> {
    if m.tensor(Scheme::Hf.names().embed).is_some() {
        Some(Scheme::Hf)
    } else if m.tensor(Scheme::HfNested.names().embed).is_some() {
        Some(Scheme::HfNested)
    } else if m.tensor(Scheme::HfWrapped.names().embed).is_some() {
        Some(Scheme::HfWrapped)
    } else if m.tensor(Scheme::HfNeoX.names().embed).is_some() {
        Some(Scheme::HfNeoX)
    } else if m.tensor(Scheme::HfFalcon.names().embed).is_some() {
        Some(Scheme::HfFalcon)
    } else if m.tensor(Scheme::Gguf.names().embed).is_some() {
        Some(Scheme::Gguf)
    } else {
        None
    }
}

/// `(rows, cols)` of a 2-D tensor. GGUF lists the fastest dimension first.
pub fn shape_2d(t: &TensorEntry, scheme: Scheme) -> Result<(usize, usize)> {
    match (t.shape.as_slice(), scheme) {
        (
            [r, c],
            Scheme::Hf | Scheme::HfNested | Scheme::HfWrapped | Scheme::HfNeoX | Scheme::HfFalcon,
        ) => Ok((*r as usize, *c as usize)),
        ([c, r], Scheme::Gguf) => Ok((*r as usize, *c as usize)),
        _ => Err(Error::BadTensor {
            name: t.name.clone(),
            why: format!("expected a 2-D tensor, found shape {:?}", t.shape),
        }),
    }
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// Re-quantize float layer matrices to this format while loading.
    pub quantize: Option<Format>,
    pub threads: usize,
    /// A LoRA adapter applied alongside the base weights.
    pub adapter: Option<Arc<crate::lora::Adapter>>,
    /// Rearrange Q8_0/Q4_0 matrices for this CPU ([`Matrix::prepack`]). Streamed layers are never packed: they are used too
    /// briefly to repay it.
    pub prepack: bool,
}

/// Holding a mixture's little-used experts in a smaller format than the rest (see
/// [`StreamedExperts::with_low_precision`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LowExperts {
    pub format: Format,
    /// Memory for the experts kept at full precision.
    pub full_bytes: u64,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            prepack: false,
            quantize: None,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
            adapter: None,
        }
    }
}

pub(crate) fn bad(name: &str, why: impl Into<String>) -> Error {
    Error::BadTensor {
        name: name.into(),
        why: why.into(),
    }
}

/// A tensor's bytes: in place inside a verified mapping of the user's model file when the provider
/// can map it (`ProviderConfig::mmap`), otherwise read into memory.
pub(crate) async fn read(
    p: &WeightProvider,
    name: &str,
) -> Result<(TensorEntry, ws_quant::blob::Blob)> {
    if let Some(parts) = small_float(p.manifest(), name) {
        return read_small_float(p, name, parts).await;
    }
    if p.manifest().tensor(name).is_none() {
        return Err(Error::MissingTensor(name.into()));
    }
    read_raw(p, name).await
}

/// A tensor's bytes as stored: a window of the mapped file where that is possible.
async fn read_raw(p: &WeightProvider, name: &str) -> Result<(TensorEntry, Blob)> {
    if let Some(m) = p.map_tensor(name).await?
        && let Some(blob) = ws_quant::blob::Blob::window(m.map.clone(), m.offset, m.len)
    {
        return Ok((m.info, blob));
    }
    let v = p.read_tensor(name, ReadOptions::default()).await?;
    Ok((v.info, ws_quant::blob::Blob::from_bytes(v.data.to_bytes())))
}

/// Where a matrix of 8- or 4-bit floats keeps its values and scales.
struct SmallFloat {
    kind: ws_quant::mini::Kind,
    values: String,
    scales: String,
    /// One more scale, for the whole matrix, and whether it divides.
    whole: Option<(String, bool)>,
}

/// The layouts the publishing tools use: DeepSeek's and Qwen's `weight_scale_inv` (a factor, whatever its name says), the
/// `weight_scale` of compressed-tensors and ModelOpt, and the two spellings of NVFP4.
fn small_float(m: &ws_core::Manifest, name: &str) -> Option<SmallFloat> {
    use ws_quant::mini::Kind;
    let has = |s: &str| {
        let n = format!("{name}{s}");
        m.tensor(&n).is_some().then_some(n)
    };
    let Some(e) = m.tensor(name) else {
        return Some(SmallFloat {
            kind: Kind::E2M1,
            values: has("_packed")?,
            scales: has("_scale")?,
            whole: Some((has("_global_scale")?, true)),
        });
    };
    match e.dtype.to_ascii_uppercase().as_str() {
        "F8_E4M3" => Some(SmallFloat {
            kind: Kind::E4M3,
            values: name.into(),
            scales: has("_scale_inv").or(has("_scale")).unwrap_or_default(),
            whole: None,
        }),
        "U8" => Some(SmallFloat {
            kind: Kind::E2M1,
            values: name.into(),
            scales: has("_scale")?,
            whole: Some((has("_scale_2")?, false)),
        }),
        _ => None,
    }
}

/// Such a matrix in one piece, as [`ws_quant::mini::DTYPE`].
async fn read_small_float(
    p: &WeightProvider,
    name: &str,
    s: SmallFloat,
) -> Result<(TensorEntry, Blob)> {
    use ws_quant::mini::{DTYPE, Kind, MiniMatrix, scale_values};
    if s.scales.is_empty() {
        return Err(bad(name, "is FP8 without scales"));
    }
    let ((mut info, values), scales) =
        futures::future::try_join(read_raw(p, &s.values), read_raw(p, &s.scales)).await?;
    let mut times = 1.0;
    if let Some((n, divides)) = &s.whole {
        let (e, b) = read_raw(p, n).await?;
        let v = vector(n, &e, &b, 1)?[0];
        times = if *divides { 1.0 / v } else { v };
    }
    let two = if s.kind == Kind::E2M1 { 2 } else { 1 };
    let made = match info.shape[..] {
        [r, c] => scale_values(&scales.0.dtype, &scales.1).and_then(|v| {
            let c = c.checked_mul(two)?;
            info.shape = vec![r, c];
            MiniMatrix::new(
                s.kind,
                [r as usize, c as usize],
                &values,
                &scales.0.shape,
                v,
                times,
            )
        }),
        _ => None,
    };
    let m = made.ok_or_else(|| bad(name, "does not fit its scales"))?;
    info.dtype = DTYPE.into();
    info.name = name.into();
    Ok((info, Blob::from_vec(m.to_bytes())))
}

/// `x.weight` → `x.bias` (and the GGUF-style equivalents).
fn norm_bias_name(weight: &str) -> String {
    match weight.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.bias"),
        None => format!("{weight}.bias"),
    }
}

/// A float vector the checkpoint may or may not contain.
async fn optional_vector(p: &WeightProvider, name: &str, len: usize) -> Result<Option<Vec<f32>>> {
    if p.manifest().tensor(name).is_none() {
        return Ok(None);
    }
    let (e, b) = read(p, name).await?;
    Ok(Some(vector(name, &e, &b, len)?))
}

/// The final norm's weight (ones for weightless norms) and, for LayerNorm families, its bias.
async fn load_final_norm(
    p: &WeightProvider,
    cfg: &Config,
    name: &str,
) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
    if cfg.arch.norm_weightless {
        return Ok((vec![1.0; cfg.dim], None));
    }
    let (e, b) = read(p, name).await?;
    let w = vector(name, &e, &b, cfg.dim)?;
    let bias = if cfg.arch.layer_norm {
        optional_vector(p, &norm_bias_name(name), cfg.dim).await?
    } else {
        None
    };
    Ok((w, bias))
}

pub(crate) fn vector(name: &str, e: &TensorEntry, b: &[u8], len: usize) -> Result<Vec<f32>> {
    let v = decode_float(&e.dtype, b)
        .ok_or_else(|| bad(name, format!("unsupported dtype {} for a vector", e.dtype)))?;
    if v.len() != len {
        return Err(bad(name, format!("has {} values, expected {len}", v.len())));
    }
    Ok(v)
}

pub(crate) fn matrix(
    name: &str,
    e: &TensorEntry,
    b: &ws_quant::blob::Blob,
    scheme: Scheme,
    quantize: Option<Format>,
    requantize: bool,
) -> Result<Matrix> {
    let (rows, cols) = shape_2d(e, scheme)?;
    if let Some(kf) = ws_quant::kquants::KFormat::parse(&e.dtype) {
        return ws_quant::kquants::KMatrix::from_bytes(kf, rows, cols, b.clone()).map(Matrix::K).ok_or_else(|| bad(name, format!("{} tensors need a width that is a multiple of {} and a matching byte count", kf.name(), kf.block_elems())));
    }
    if let Some(fmt) = Format::parse(&e.dtype).filter(|f| !matches!(f, Format::F32 | Format::F16)) {
        return ws_quant::QuantMatrix::from_bytes(fmt, rows, cols, b.clone())
            .map(Matrix::Quant)
            .ok_or_else(|| bad(name, "byte length does not match its quantized shape"));
    }
    // so do small floats
    if e.dtype == ws_quant::mini::DTYPE && (quantize.is_none() || !requantize) {
        return ws_quant::mini::MiniMatrix::from_bytes(b)
            .map(|m| Matrix::Mini(Box::new(m)))
            .ok_or_else(|| bad(name, "is not in one piece"));
    }
    // 16-bit checkpoints stay 16-bit in memory unless the caller asks to re-quantize them
    if quantize.is_none() || !requantize {
        let brain = match e.dtype.to_ascii_uppercase().as_str() {
            "BF16" => Some(true),
            "F16" => Some(false),
            _ => None,
        };
        if let Some(brain) = brain {
            return Matrix::from_half_blob(rows, cols, b, brain)
                .ok_or_else(|| bad(name, "byte length does not match its shape"));
        }
    }
    let f = decode_float(&e.dtype, b)
        .ok_or_else(|| bad(name, format!("unsupported dtype {}", e.dtype)))?;
    if f.len() != rows * cols {
        return Err(bad(
            name,
            format!("has {} values, shape implies {}", f.len(), rows * cols),
        ));
    }
    Ok(match (quantize, requantize) {
        (Some(fmt), true) => Matrix::quantized(rows, cols, &f, fmt),
        _ => Matrix::from_f32(rows, cols, f),
    })
}

/// Projection `k` of a BitNet layer: two bits per weight under `scale`, or floats to round when there is none.
fn bit_matrix(
    name: &str,
    e: &TensorEntry,
    b: &Blob,
    scheme: Scheme,
    scale: Option<f32>,
    cfg: &Config,
    k: usize,
) -> Result<Matrix> {
    use ws_quant::ternary::BitMatrix;
    let (stored, cols) = shape_2d(e, scheme)?;
    let m = match scale {
        Some(scale) if e.dtype.eq_ignore_ascii_case("U8") => {
            // the file has a quarter of the rows; how many there really are follows from the model's sizes
            let rows = match k {
                1 => cfg.q_dim(),
                2 | 3 => cfg.kv_dim(),
                6 | 7 => cfg.ffn,
                _ => cfg.dim,
            };
            if stored != rows.div_ceil(4) {
                return Err(bad(name, format!("has {stored} packed rows for {rows}")));
            }
            BitMatrix::from_packed(rows, cols, b, scale)
        }
        Some(_) => None,
        None => decode_float(&e.dtype, b).and_then(|w| BitMatrix::from_dense(stored, cols, &w)),
    };
    m.map(Matrix::Bits)
        .ok_or_else(|| bad(name, "is not a matrix of ternary weights"))
}

/// Loads every tensor a Llama-family model needs and assembles it.
/// GGUF files may carry per-frequency RoPE divisors (`rope_freqs.weight`); fold them into the config.
async fn with_rope_factors(p: &WeightProvider, cfg: &Config) -> Result<Config> {
    let mut cfg = cfg.clone();
    if cfg.arch.rope_freq_factors.is_none()
        && let Some(t) = p.manifest().tensor("rope_freqs.weight")
    {
        let (_, bytes) = read(p, "rope_freqs.weight").await?;
        cfg.arch.rope_freq_factors =
            Some(vector("rope_freqs.weight", t, &bytes, cfg.head_dim / 2)?);
    }
    Ok(cfg)
}

/// The gates of the repeated layers, one per round.
pub async fn load_loop_gates(p: &WeightProvider, cfg: &Config) -> Result<Vec<(Vec<f32>, f32)>> {
    let mut out = Vec::new();
    for round in 0..cfg.arch.looped.map_or(0, |l| l.rounds) {
        let names = [
            format!("loop_region_gate_1_{round}"),
            format!("model.language_model.loop_damp_gates.{round}"),
            format!("model.loop_damp_gates.{round}"),
        ];
        let at = names
            .iter()
            .find(|n| p.manifest().tensor(&format!("{n}.weight")).is_some())
            .ok_or_else(|| Error::MissingTensor(format!("{}.weight", names[0])))?;
        let w = sized_vec(p, &format!("{at}.weight"), cfg.dim).await?;
        let b = sized_vec(p, &format!("{at}.bias"), 1).await?;
        out.push((w, b[0]));
    }
    Ok(out)
}

/// Everything a model is made of, before it is assembled.
pub struct ModelParts {
    pub cfg: Config,
    pub embed: Matrix,
    pub layers: Vec<Layer>,
    pub final_norm: Vec<f32>,
    pub final_norm_bias: Option<Vec<f32>>,
    pub output: Option<Matrix>,
    pub output_bias: Option<Vec<f32>>,
    pub experts: Option<Arc<dyn ExpertSource>>,
}

/// Reads every tensor of a model (embedding, layers, experts, final norm, output) without assembling it.
pub async fn load_model_parts(
    p: &WeightProvider,
    cfg: &Config,
    opts: &LoadOptions,
) -> Result<ModelParts> {
    let cfg = with_rope_factors(p, cfg).await?;
    let cfg = &cfg;
    let scheme = detect_scheme(p.manifest())
        .ok_or_else(|| Error::Config("no Llama-style tensor names found".into()))?;
    let n = scheme.names_for(&cfg.arch);
    let q = opts.quantize;

    if let Some(a) = &opts.adapter {
        check_adapter(p, cfg, scheme, a)?;
    }
    let (e, b) = read(p, n.embed).await?;
    let mut embed = matrix(n.embed, &e, &b, scheme, q, false)?.offload();
    let (final_norm, final_norm_bias) = load_final_norm(p, cfg, n.final_norm).await?;
    let mut output = if p.manifest().tensor(n.output).is_some() {
        let (e, b) = read(p, n.output).await?;
        Some(matrix(n.output, &e, &b, scheme, q, false)?.offload())
    } else if cfg.tie_embeddings {
        None
    } else {
        return Err(Error::MissingTensor(n.output.into()));
    };

    // mixture-of-experts: every expert is read up front and shared by all layers
    let experts: Option<Arc<dyn ExpertSource>> = match &cfg.arch.moe {
        Some(m) => {
            let all = async |part: &'static str| -> Result<ResidentExperts> {
                let mut per_layer = Vec::with_capacity(cfg.layers);
                for i in 0..cfg.layers {
                    if !m.layers.get(i).copied().unwrap_or(false) {
                        per_layer.push(Vec::new());
                        continue;
                    }
                    let q = if part.is_empty() { q } else { None };
                    let own: Vec<usize> =
                        (0..m.experts).filter(|e| m.stored(i, *e) == *e).collect();
                    let layer = futures::future::try_join_all(
                        own.iter()
                            .map(|e| load_expert_part(p, cfg, scheme, q, i, *e, part)),
                    )
                    .await?;
                    let loaded: std::collections::HashMap<usize, Arc<Expert>> = own
                        .into_iter()
                        .zip(layer.into_iter().map(|mut e| {
                            if opts.prepack {
                                let mats = vec![&mut e.gate, &mut e.up, &mut e.down];
                                Matrix::prepack_all(mats, opts.threads);
                            }
                            Arc::new(e)
                        }))
                        .collect();
                    // an expert that was left out shares the weights of its stand-in
                    per_layer.push(
                        (0..m.experts)
                            .map(|e| loaded[&m.stored(i, e)].clone())
                            .collect(),
                    );
                }
                Ok(ResidentExperts(per_layer))
            };
            let base = all("").await?;
            // in memory anyway, so every refinement is used
            Some(if is_nested(p, cfg) {
                Arc::new(crate::model::ResidentNested {
                    base,
                    refine: all(REFINE).await?,
                })
            } else {
                Arc::new(base)
            })
        }
        None => None,
    };
    let mut layers = Vec::with_capacity(cfg.layers);
    for i in 0..cfg.layers {
        let mut l = load_layer(
            p,
            cfg,
            scheme,
            q,
            i,
            opts.adapter.as_deref(),
            experts.as_ref(),
        )
        .await?;
        if opts.prepack {
            Matrix::prepack_all(l.matrices_mut(), opts.threads);
        }
        layers.push(l);
    }
    if opts.prepack {
        // the table that is multiplied by; a separate input embedding is only looked up
        Matrix::prepack_all(vec![output.as_mut().unwrap_or(&mut embed)], opts.threads);
    }
    let output_bias = if cfg.arch.tensor_style == crate::config::TensorStyle::Phi {
        optional_vector(p, "lm_head.bias", cfg.vocab).await?
    } else {
        None
    };
    Ok(ModelParts {
        cfg: cfg.clone(),
        embed,
        layers,
        final_norm,
        final_norm_bias,
        output,
        output_bias,
        experts,
    })
}

pub async fn load_model(p: &WeightProvider, cfg: &Config, opts: &LoadOptions) -> Result<Model> {
    let parts = load_model_parts(p, cfg, opts).await?;
    let mut model = Model::new(
        parts.cfg.clone(),
        parts.embed,
        parts.layers,
        parts.final_norm,
        parts.output,
        opts.threads,
    )?;
    model.final_norm_bias = parts.final_norm_bias;
    model.output_bias = parts.output_bias;
    model.loop_gates = Arc::new(load_loop_gates(p, cfg).await?);
    Ok(match parts.experts {
        Some(e) => model.with_experts(e),
        None => model,
    })
}

/// The metadata of a GGUF file, however long it is.
pub(crate) async fn gguf_header(
    p: &WeightProvider,
    f: &ws_core::manifest::FileEntry,
) -> Result<crate::gguf::Header> {
    let mut want = 4u64 << 20;
    loop {
        let len = f.size.min(want);
        let bytes = p
            .read_range(&f.path, 0, len, ReadOptions::default())
            .await?
            .to_bytes();
        match crate::gguf::parse_header(&bytes) {
            Err(e) if e.to_string().contains("truncated") && len < f.size && want < (512 << 20) => {
                want *= 4
            }
            r => return r,
        }
    }
}

/// Reads the model's own description of itself: GGUF metadata, a stored
/// `config.json`, or (failing both) an inference from tensor shapes.
/// Returns the configuration and, for GGUF files, the embedded tokenizer.
pub async fn discover(
    p: &WeightProvider,
    heads: Option<usize>,
) -> Result<(Config, Option<crate::Tokenizer>)> {
    let m = p.manifest();
    let scheme = detect_scheme(m)
        .ok_or_else(|| Error::Config("no Llama-style tensor names found".into()))?;
    let names = scheme.names();
    let (vocab, _) = m
        .tensor(names.embed)
        .map(|t| shape_2d(t, scheme))
        .ok_or_else(|| Error::MissingTensor(names.embed.into()))??;
    // a GGUF file carries everything
    if let Some(f) = m.files.iter().find(|f| f.path.ends_with(".gguf")) {
        let h = gguf_header(p, f).await?;
        // one made by `quantize` from safetensors holds the original config.json and tokenizer.json
        let key = |name| format!("{}{name}", ws_core::format::EMBEDDED_FILE);
        let (mut cfg, tok) = match h.str(&key("config.json")) {
            Some(text) => (Config::from_hf_json(text)?, None),
            None => {
                let tok = crate::Tokenizer::from_gguf(&h);
                if let Err(e) = &tok {
                    tracing::warn!("the file's own tokenizer cannot be used: {e}");
                }
                (h.config(vocab)?, tok.ok())
            }
        };
        cfg.tie_embeddings = m.tensor(names.output).is_none();
        return Ok((cfg, tok));
    }
    if let Some(f) = m.files.iter().find(|f| f.path == "config.json")
        && let Ok(text) = p
            .read_range(&f.path, 0, f.size, ReadOptions::default())
            .await
            .map(|s| String::from_utf8_lossy(&s.to_bytes()).into_owned())
    {
        let mut cfg = Config::from_hf_json(&text)?;
        cfg.tie_embeddings = m.tensor(names.output).is_none();
        return Ok((cfg, None));
    }
    Ok((Config::infer(m, heads)?, None))
}

/// Cuts a 2-D tensor into consecutive row groups (rows are contiguous in every supported dtype).
fn split_rows(
    e: &TensorEntry,
    bytes: &Blob,
    scheme: Scheme,
    counts: &[usize],
) -> Result<Vec<(TensorEntry, Blob)>> {
    let (rows, cols) = shape_2d(e, scheme)?;
    if counts.iter().sum::<usize>() != rows || rows == 0 || !bytes.len().is_multiple_of(rows) {
        return Err(bad(
            &e.name,
            format!(
                "has {rows} rows, expected {} for the fused projection",
                counts.iter().sum::<usize>()
            ),
        ));
    }
    let row_bytes = bytes.len() / rows;
    let mut at = 0;
    Ok(counts
        .iter()
        .map(|n| {
            let mut part = e.clone();
            part.shape = if scheme == Scheme::Gguf {
                vec![cols as u64, *n as u64]
            } else {
                vec![*n as u64, cols as u64]
            };
            let slice = bytes.slice(at * row_bytes..(at + n) * row_bytes);
            at += n;
            (part, slice)
        })
        .collect())
}

/// Row ranges `(first, count)` of the query, key and value parts inside a fused projection. Plain fused
/// projections (Phi-3) hold all queries, then all keys, then all values; grouped ones (GPT-NeoX, Falcon)
/// hold one `[q × (heads / kv_heads), k, v]` group per key/value head, one group after another.
fn fused_qkv_ranges(cfg: &Config, grouped: bool) -> [Vec<(usize, usize)>; 3] {
    let (hd, kv_heads) = (cfg.head_dim, cfg.kv_heads);
    if !grouped {
        return [
            vec![(0, cfg.q_dim())],
            vec![(cfg.q_dim(), cfg.kv_dim())],
            vec![(cfg.q_dim() + cfg.kv_dim(), cfg.kv_dim())],
        ];
    }
    let per_group = cfg.heads / kv_heads;
    let stride = (per_group + 2) * hd;
    [
        (0..kv_heads)
            .map(|g| (g * stride, per_group * hd))
            .collect(),
        (0..kv_heads)
            .map(|g| (g * stride + per_group * hd, hd))
            .collect(),
        (0..kv_heads)
            .map(|g| (g * stride + (per_group + 1) * hd, hd))
            .collect(),
    ]
}

/// Cuts a fused query/key/value tensor into its three matrices (see [`fused_qkv_ranges`]).
fn split_fused_qkv(
    e: &TensorEntry,
    bytes: &Blob,
    scheme: Scheme,
    cfg: &Config,
) -> Result<Vec<(TensorEntry, Blob)>> {
    let (rows, cols) = shape_2d(e, scheme)?;
    let want = cfg.q_dim() + 2 * cfg.kv_dim();
    if rows != want || !bytes.len().is_multiple_of(rows) {
        return Err(bad(
            &e.name,
            format!("has {rows} rows, expected {want} for the fused query/key/value projection"),
        ));
    }
    let row_bytes = bytes.len() / rows;
    Ok(fused_qkv_ranges(cfg, cfg.arch.qkv_grouped)
        .into_iter()
        .map(|ranges| {
            let n: usize = ranges.iter().map(|r| r.1).sum();
            let mut part = e.clone();
            part.shape = if scheme == Scheme::Gguf {
                vec![cols as u64, n as u64]
            } else {
                vec![n as u64, cols as u64]
            };
            let data = match ranges.as_slice() {
                [(first, count)] => bytes.slice(first * row_bytes..(first + count) * row_bytes),
                many => Blob::from_vec(
                    many.iter()
                        .flat_map(|(first, count)| {
                            bytes[first * row_bytes..(first + count) * row_bytes]
                                .iter()
                                .copied()
                        })
                        .collect::<Vec<u8>>(),
                ),
            };
            (part, data)
        })
        .collect())
}

/// The same cut for a fused bias vector.
fn split_fused_vec(v: &[f32], cfg: &Config) -> [Vec<f32>; 3] {
    let [q, k, val] = fused_qkv_ranges(cfg, cfg.arch.qkv_grouped);
    let take = |ranges: Vec<(usize, usize)>| {
        ranges
            .into_iter()
            .flat_map(|(first, count)| v[first..first + count].iter().copied())
            .collect::<Vec<f32>>()
    };
    [take(q), take(k), take(val)]
}

/// Reads layer `i`'s tensors into a [`Layer`] (norm offsets not yet folded in).
#[allow(clippy::too_many_arguments)]
pub async fn load_layer(
    p: &WeightProvider,
    cfg: &Config,
    scheme: Scheme,
    q: Option<Format>,
    i: usize,
    adapter: Option<&crate::lora::Adapter>,
    experts: Option<&Arc<dyn ExpertSource>>,
) -> Result<Layer> {
    load_layer_at(p, cfg, scheme, q, i, None, true, adapter, experts).await
}

/// [`load_layer`] for tensors stored under another per-layer prefix (e.g. `model.mtp_layers`). With `has_attn_norm`
/// false the input norm tensor is not read (EAGLE layers have none); the layer then carries ones there.
#[allow(clippy::too_many_arguments)]
pub async fn load_layer_at(
    p: &WeightProvider,
    cfg: &Config,
    scheme: Scheme,
    q: Option<Format>,
    i: usize,
    prefix: Option<&'static str>,
    has_attn_norm: bool,
    adapter: Option<&crate::lora::Adapter>,
    experts: Option<&Arc<dyn ExpertSource>>,
) -> Result<Layer> {
    let mut n = scheme.names_for(&cfg.arch);
    if let Some(pf) = prefix {
        n.prefix = pf;
    }
    let a = &cfg.arch;
    let ffn_norm = if a.post_norms {
        n.pre_ffn_alt
    } else {
        n.ffn_norm
    };
    let names = [
        n.attn_norm,
        n.q,
        n.k,
        n.v,
        n.o,
        ffn_norm,
        n.gate,
        n.up,
        n.down,
    ]
    .map(|s| n.layer(i, s));
    let gate_name = a.gated_attention.then(|| n.layer(i, n.attn_gate));
    let gate_tensor = match &gate_name {
        Some(g) => Some(read(p, g).await?),
        None => None,
    };
    let has = |name: &str| p.manifest().tensor(name).is_some();
    // StableLM-2 stores a separate [head_dim] LayerNorm tensor for every head (`q_layernorm.norms.{h}.weight`)
    // instead of one [heads, head_dim] tensor: those are read one by one and joined
    let per_head_qk = a.qk_norm_heads
        && !has(&n.layer(i, n.q_norm))
        && has(&n.layer(i, "self_attn.q_layernorm.norms.0.weight"));
    let extra_names: Vec<String> = [
        (a.post_norms, n.post_attn),
        (a.post_norms, n.post_ffn),
        (a.qk_norm && !per_head_qk, n.q_norm),
        (a.qk_norm && !per_head_qk, n.k_norm),
    ]
    .iter()
    .filter(|(on, _)| *on)
    .map(|(_, s)| n.layer(i, s))
    .collect();
    // Phi-3 style files fuse q/k/v and gate/up into single tensors: read those and cut them by rows
    let (qkv_name, gu_name) = (n.layer(i, n.qkv), n.layer(i, n.gate_up));
    let (fused_qkv, fused_gu) = (
        !has(&names[1]) && has(&qkv_name),
        !has(&names[6]) && has(&gu_name),
    );
    let moe_layer = a
        .moe
        .as_ref()
        .is_some_and(|m| m.layers.get(i).copied().unwrap_or(false));
    // checkpoints without pre-norm tensors: weightless LayerNorm (OLMo) or post-norm-only blocks (OLMo-2)
    let weightless = a.norm_weightless || a.no_pre_norm;
    // a parallel block has one norm: there is no separate pre-feed-forward tensor
    let shared_norm = a.shares_norm();
    let plain = a.plain_mlp;
    let skipped = |k: usize| {
        (k == 0 && !has_attn_norm)
            || (weightless && (k == 0 || k == 5))
            || (shared_norm && k == 5)
            || (plain && k == 6)
            || (a.mla.is_some() && (2..=3).contains(&k))
            || (fused_qkv && (1..=3).contains(&k))
            || (fused_gu && (6..=7).contains(&k))
            || (moe_layer && (6..=8).contains(&k))
    };
    let direct: Vec<&String> = names
        .iter()
        .enumerate()
        .filter(|(k, _)| !skipped(*k))
        .map(|(_, nm)| nm)
        .collect();
    let (direct_got, extra) = futures::future::try_join(
        futures::future::try_join_all(direct.iter().map(|nm| read(p, nm))),
        futures::future::try_join_all(extra_names.iter().map(|nm| read(p, nm))),
    )
    .await?;
    let mut direct_got = direct_got.into_iter();
    let mut cut_qkv = if fused_qkv {
        let (e, b) = read(p, &qkv_name).await?;
        split_fused_qkv(&e, &b, scheme, cfg)?.into_iter()
    } else {
        Vec::new().into_iter()
    };
    let mut cut_gu = if fused_gu {
        let (e, b) = read(p, &gu_name).await?;
        split_rows(&e, &b, scheme, &[cfg.ffn, cfg.ffn])?.into_iter()
    } else {
        Vec::new().into_iter()
    };
    let got: Vec<Option<(TensorEntry, Blob)>> = (0..names.len())
        .map(|k| {
            if (moe_layer && (6..=8).contains(&k))
                || (k == 0 && !has_attn_norm)
                || (weightless && (k == 0 || k == 5))
                || (shared_norm && k == 5)
                || (plain && k == 6)
                || (a.mla.is_some() && (2..=3).contains(&k))
            {
                None
            } else if fused_qkv && (1..=3).contains(&k) {
                cut_qkv.next()
            } else if fused_gu && (6..=7).contains(&k) {
                cut_gu.next()
            } else {
                direct_got.next()
            }
        })
        .collect();
    let part = |k: usize| {
        got[k]
            .as_ref()
            .ok_or_else(|| bad(&names[k], "is not present for this layer kind"))
    };
    // BitNet keeps one scale beside each packed matrix
    let mut scales = std::collections::HashMap::new();
    if let Some(crate::config::BitWeights::Packed { divide }) = a.bits {
        for k in [1, 2, 3, 4, 6, 7, 8] {
            let name = names[k].replace(".weight", ".weight_scale");
            let s = sized_vec(p, &name, 1).await?[0];
            if !s.is_finite() || s == 0.0 {
                return Err(bad(&name, "is not a usable scale"));
            }
            scales.insert(k, if divide { 1.0 / s } else { s });
        }
    }
    let mat = |k: usize| -> Result<Matrix> {
        let (e, b) = part(k)?;
        let m = if a.bits.is_some() {
            bit_matrix(&names[k], e, b, scheme, scales.get(&k).copied(), cfg, k)?
        } else {
            matrix(&names[k], e, b, scheme, q, true)?
        };
        Ok(
            match adapter.and_then(|a| a.updates.get(&names[k]).map(|l| (a.merge, l))) {
                Some((true, l)) => m.merge_lora(l, q).offload(),
                Some((false, l)) => Matrix::Adapted {
                    base: Box::new(m),
                    lora: Box::new(l.clone()),
                },
                None => m.offload(),
            },
        )
    };
    let mut extra = extra.into_iter().zip(&extra_names);
    let mut next_norm = |on: bool, len: usize| -> Result<Option<Vec<f32>>> {
        if !on {
            return Ok(None);
        }
        let ((e, b), name) = extra.next().expect("one fetched tensor per enabled norm");
        Ok(Some(vector(name, &e, &b, len)?))
    };
    let (post_attn_norm, post_ffn_norm) = (
        next_norm(a.post_norms, cfg.dim)?,
        next_norm(a.post_norms, cfg.dim)?,
    );
    let head_norms = async |which: &str, count: usize| -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(count * cfg.head_dim);
        for h in 0..count {
            let name = n.layer(i, &format!("self_attn.{which}_layernorm.norms.{h}.weight"));
            let (e, b) = read(p, &name).await?;
            out.extend(vector(&name, &e, &b, cfg.head_dim)?);
        }
        Ok(out)
    };
    let (q_norm, k_norm) = if per_head_qk {
        (
            Some(head_norms("q", cfg.heads).await?),
            Some(head_norms("k", cfg.kv_heads).await?),
        )
    } else {
        (
            next_norm(
                a.qk_norm,
                if a.qk_norm_full || a.qk_norm_heads {
                    cfg.q_dim()
                } else {
                    cfg.head_dim
                },
            )?,
            next_norm(
                a.qk_norm,
                if a.qk_norm_full || a.qk_norm_heads {
                    cfg.kv_dim()
                } else {
                    cfg.head_dim
                },
            )?,
        )
    };
    let (q_norm_bias, k_norm_bias) = if a.qk_layernorm_shared {
        let bias = |w: &str| n.layer(i, &w.replace(".weight", ".bias"));
        (
            Some(
                optional_vector(p, &bias(n.q_norm), cfg.head_dim)
                    .await?
                    .ok_or_else(|| {
                        Error::Config(format!("layer {i}: the query LayerNorm has no bias tensor"))
                    })?,
            ),
            Some(
                optional_vector(p, &bias(n.k_norm), cfg.head_dim)
                    .await?
                    .ok_or_else(|| {
                        Error::Config(format!("layer {i}: the key LayerNorm has no bias tensor"))
                    })?,
            ),
        )
    } else {
        (None, None)
    };
    // projection biases exist only in some families (Qwen 2): load whichever the file has
    let bias_specs = [
        (n.bq, cfg.q_dim()),
        (n.bk, cfg.kv_dim()),
        (n.bv, cfg.kv_dim()),
    ]
    .map(|(suffix, len)| (n.layer(i, suffix), len));
    let present: Vec<&(String, usize)> = bias_specs
        .iter()
        .filter(|(name, _)| p.manifest().tensor(name).is_some())
        .collect();
    let fetched =
        futures::future::try_join_all(present.iter().map(|(name, _)| read(p, name))).await?;
    let mut fetched = fetched.into_iter();
    let mut bias = |spec: &(String, usize)| -> Result<Option<Vec<f32>>> {
        if p.manifest().tensor(&spec.0).is_none() {
            return Ok(None);
        }
        let (e, b) = fetched.next().expect("one fetch per present bias");
        Ok(Some(vector(&spec.0, &e, &b, spec.1)?))
    };
    let (bq, bk, bv) = (
        bias(&bias_specs[0])?,
        bias(&bias_specs[1])?,
        bias(&bias_specs[2])?,
    );
    // a fused projection may carry one fused bias (GPT-NeoX, Falcon)
    let (bq, bk, bv) = match if fused_qkv {
        optional_vector(
            p,
            &norm_bias_name(&qkv_name),
            cfg.q_dim() + 2 * cfg.kv_dim(),
        )
        .await?
    } else {
        None
    } {
        Some(fused) => {
            let [fq, fk, fv] = split_fused_vec(&fused, cfg);
            (Some(fq), Some(fk), Some(fv))
        }
        None => (bq, bk, bv),
    };
    // LayerNorm families may carry biases next to the norm weights
    let norm_bias = |name: &str| norm_bias_name(name);
    let (attn_norm_bias, ffn_norm_bias) = if a.layer_norm && !weightless {
        (
            optional_vector(p, &norm_bias(&names[0]), cfg.dim).await?,
            optional_vector(
                p,
                &norm_bias(&names[if shared_norm { 0 } else { 5 }]),
                cfg.dim,
            )
            .await?,
        )
    } else {
        (None, None)
    };
    // projection biases of the families that have them on the output and MLP too
    let bo = optional_vector(p, &norm_bias_name(&names[4]), cfg.dim).await?;
    let (b_up, b_down) = if plain {
        (
            optional_vector(p, &norm_bias_name(&names[7]), cfg.ffn).await?,
            optional_vector(p, &norm_bias_name(&names[8]), cfg.dim).await?,
        )
    } else {
        // better than leaving them out silently
        if let Some(b) = names[6..9]
            .iter()
            .map(|n| norm_bias_name(n))
            .find(|b| has(b))
        {
            return Err(bad(&b, "a gated feed-forward with biases is not supported"));
        }
        (None, None)
    };
    let none = || Matrix::from_f32(0, 0, Vec::new());
    let mla = match &a.mla {
        None => None,
        Some(m) => {
            let at = |s: &str| n.layer(i, &format!("self_attn.{s}.weight"));
            let q_a = match m.q_rank {
                None => None,
                Some(r) => {
                    let (name, norm) = (at("q_a_proj"), at("q_a_layernorm"));
                    let ((e, b), (ne, nb)) =
                        futures::future::try_join(read(p, &name), read(p, &norm)).await?;
                    Some((
                        matrix(&name, &e, &b, scheme, q, true)?,
                        vector(&norm, &ne, &nb, r)?,
                    ))
                }
            };
            let (down, norm, up) = (
                at("kv_a_proj_with_mqa"),
                at("kv_a_layernorm"),
                at("kv_b_proj"),
            );
            let ((de, db), (ne, nb), (ue, ub)) =
                futures::future::try_join3(read(p, &down), read(p, &norm), read(p, &up)).await?;
            let index = match cfg.selects().filter(|ix| ix.full[i]) {
                None => None,
                Some(ix) => {
                    let at = |s: &str| n.layer(i, &format!("self_attn.indexer.{s}"));
                    // transformers saves GLM-5.4's under another name
                    let weights = [
                        at("weights_proj.weight"),
                        n.layer(i, "self_attn.indexers_proj.weight"),
                    ]
                    .into_iter()
                    .find(|w| p.manifest().tensor(w).is_some())
                    .ok_or_else(|| Error::MissingTensor(at("weights_proj.weight")))?;
                    let hd = ix.head_dim;
                    let rank = m.q_rank.unwrap_or(cfg.dim);
                    let exact = LoadOptions::default();
                    Some(crate::model::Indexer {
                        q: sized(p, &at("wq_b.weight"), ix.heads * hd, rank, &exact).await?,
                        k: sized(p, &at("wk.weight"), hd, cfg.dim, &exact).await?,
                        k_norm: [
                            sized_vec(p, &at("k_norm.weight"), hd).await?,
                            sized_vec(p, &at("k_norm.bias"), hd).await?,
                        ],
                        weights: sized(p, &weights, ix.heads, cfg.dim, &exact).await?,
                    })
                }
            };
            Some(crate::model::Latent {
                index,
                q_a,
                kv_a: matrix(&down, &de, &db, scheme, q, true)?,
                kv_norm: vector(&norm, &ne, &nb, m.kv_rank)?,
                kv_b: decode_float(&ue.dtype, &ub)
                    .ok_or_else(|| bad(&up, format!("unsupported dtype {}", ue.dtype)))?,
            })
        }
    };
    let sub_norms = if a.sub_norms {
        Some([
            sized_vec(
                p,
                &n.layer(i, "self_attn.attn_sub_norm.weight"),
                cfg.q_dim(),
            )
            .await?,
            sized_vec(p, &n.layer(i, "mlp.ffn_sub_norm.weight"), cfg.ffn).await?,
        ])
    } else {
        None
    };
    Ok(Layer {
        sub_norms,
        attn_norm: if weightless || !has_attn_norm {
            vec![1.0; cfg.dim]
        } else {
            vector(&names[0], &part(0)?.0, &part(0)?.1, cfg.dim)?
        },
        attn_norm_bias,
        ffn_norm_bias,
        bo,
        b_up,
        b_down,
        wq: mat(1)?,
        wk: if a.mla.is_some() { none() } else { mat(2)? },
        wv: if a.mla.is_some() { none() } else { mat(3)? },
        mla,
        wo: mat(4)?,
        ffn_norm: if weightless {
            vec![1.0; cfg.dim]
        } else if shared_norm {
            vector(&names[0], &part(0)?.0, &part(0)?.1, cfg.dim)?
        } else {
            vector(&names[5], &part(5)?.0, &part(5)?.1, cfg.dim)?
        },
        ffn: if moe_layer {
            let src = experts.ok_or_else(|| {
                Error::Config("a mixture-of-experts layer needs an expert source".into())
            })?;
            Ffn::Moe(load_moe_ffn(p, cfg, scheme, q, i, src.clone()).await?)
        } else {
            if plain {
                Ffn::Plain {
                    up: mat(7)?,
                    down: mat(8)?,
                }
            } else {
                Ffn::Dense {
                    gate: mat(6)?,
                    up: mat(7)?,
                    down: mat(8)?,
                }
            }
        },
        post_attn_norm,
        post_ffn_norm,
        q_norm,
        k_norm,
        q_norm_bias,
        k_norm_bias,
        bq,
        bk,
        bv,
        attn_gate: match (&gate_name, &gate_tensor) {
            (Some(g), Some((e, b))) => Some(matrix(g, e, b, scheme, q, true)?),
            _ => None,
        },
    })
}

type LayerCell = Arc<tokio::sync::OnceCell<std::result::Result<Arc<Layer>, String>>>;

struct StreamState {
    cells: HashMap<usize, LayerCell>,
    /// Least recently used first.
    recency: Vec<usize>,
    sizes: HashMap<usize, usize>,
}

/// What happened to a layer, and when (microseconds since the streamer was created).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceKind {
    /// Reading the layer from the provider began.
    LoadStart,
    /// Reading it finished (successfully or not).
    LoadEnd,
    /// The model asked for the layer.
    GetCall,
    /// The layer was handed over and compute on it can begin.
    GetReturn,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct TraceEvent {
    pub layer: usize,
    pub kind: TraceKind,
    pub at_us: u64,
}

/// What a trace of layer streaming shows about overlap between fetching and computing.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct OverlapReport {
    /// Layer loads that began while the model was *not* waiting for that layer: read-ahead.
    pub prefetched_loads: usize,
    /// Layer loads that began only because the model was already waiting for the layer.
    pub demand_loads: usize,
    /// Summed duration of all layer loads.
    pub load_ms: f64,
    /// Summed time the model spent blocked in `get` waiting for a layer.
    pub wait_ms: f64,
    /// `1 - wait/load`: the share of loading time the model did not have to wait through (0 with no
    /// read-ahead; it can be negative if the model also waited on contention).
    pub hidden_fraction: f64,
    /// Loads that were still running while the model computed on another layer (counted from the
    /// intervals, not inferred): the transfer/compute overlap itself.
    pub loads_overlapping_compute: usize,
}

/// Layers streamed through the provider on demand, so a model larger than
/// memory can run. Layer `i + 1 … i + depth` are fetched in the background
/// while layer `i` computes; least-recently-used layers are dropped to stay
/// within `budget` bytes (the layers in flight are never evicted, so the
/// budget is a target, not a hard cap on the window).
pub struct StreamedLayers {
    provider: WeightProvider,
    cfg: Config,
    scheme: Scheme,
    quantize: Option<Format>,
    adapter: Option<Arc<crate::lora::Adapter>>,
    experts: Option<Arc<dyn ExpertSource>>,
    handle: tokio::runtime::Handle,
    budget: usize,
    depth: usize,
    state: Arc<Mutex<StreamState>>,
    loads: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
    trace: Arc<Mutex<Vec<TraceEvent>>>,
    epoch: std::time::Instant,
}

/// Longest trace kept (older events are not dropped: recording simply stops, so a long run cannot grow it without bound).
const TRACE_CAP: usize = 200_000;

fn note(trace: &Mutex<Vec<TraceEvent>>, epoch: std::time::Instant, layer: usize, kind: TraceKind) {
    let mut t = trace.lock().unwrap_or_else(|p| p.into_inner());
    if t.len() < TRACE_CAP {
        t.push(TraceEvent {
            layer,
            kind,
            at_us: epoch.elapsed().as_micros() as u64,
        });
    }
}

impl StreamedLayers {
    /// Must be created inside a tokio runtime (it keeps a handle for fetching).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        provider: WeightProvider,
        cfg: Config,
        scheme: Scheme,
        quantize: Option<Format>,
        adapter: Option<Arc<crate::lora::Adapter>>,
        experts: Option<Arc<dyn ExpertSource>>,
        budget: usize,
        depth: usize,
    ) -> StreamedLayers {
        StreamedLayers {
            provider,
            cfg,
            scheme,
            quantize,
            adapter,
            experts,
            handle: tokio::runtime::Handle::current(),
            budget,
            depth,
            state: Arc::new(Mutex::new(StreamState {
                cells: HashMap::new(),
                recency: Vec::new(),
                sizes: HashMap::new(),
            })),
            loads: Arc::new(AtomicUsize::new(0)),
            peak: Arc::new(AtomicUsize::new(0)),
            trace: Arc::new(Mutex::new(Vec::new())),
            epoch: std::time::Instant::now(),
        }
    }

    /// The recorded timeline of loads and `get` calls so far.
    pub fn trace(&self) -> Vec<TraceEvent> {
        self.trace.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Reads the trace for overlap between loading and computing.
    pub fn overlap_report(&self) -> OverlapReport {
        overlap_of(&self.trace())
    }

    /// How many layer loads from the provider have happened.
    pub fn loads(&self) -> usize {
        self.loads.load(Ordering::SeqCst)
    }

    /// Bytes layer `i` occupies in the checkpoint (an upper bound on what it takes resident when the
    /// weights are not re-quantized).
    fn layer_file_bytes(&self, i: usize) -> usize {
        let prefix = self.scheme.names().layer(i, "");
        self.provider
            .manifest()
            .tensors
            .iter()
            .filter(|t| t.name.starts_with(&prefix))
            .map(|t| t.len as usize)
            .sum()
    }

    /// True when every layer fits the memory budget at once, so the whole model can be brought in
    /// ([`complete_in_background`](Self::complete_in_background)) without evicting anything.
    pub fn all_layers_fit(&self) -> bool {
        (0..self.cfg.layers)
            .map(|i| self.layer_file_bytes(i))
            .sum::<usize>()
            <= self.budget
    }

    /// Starts loading every layer that is not already loaded, in layer order, without waiting for any
    /// of them, for as long as the layers fit in the memory budget. Use it to begin inference as
    /// soon as the first layers are in while the rest arrive in the background; once everything
    /// is in, passes never wait again. Returns how many layers it asked for that were not yet loaded
    /// (a layer already in flight is asked for again but loads once: the load is single-flight).
    /// Safe to call more than once, and while the model is running.
    pub fn complete_in_background(&self) -> usize {
        let mut used = 0usize;
        let mut started = 0;
        for i in 0..self.cfg.layers {
            used += self.layer_file_bytes(i);
            if used > self.budget {
                break;
            }
            let cell = self.cell(i);
            if cell.get().is_none() {
                self.handle.spawn(self.start(i, cell));
                started += 1;
            }
        }
        started
    }

    /// The most layer bytes ever held at once.
    pub fn peak_bytes(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    fn cell(&self, i: usize) -> LayerCell {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.recency.retain(|x| *x != i);
        st.recency.push(i);
        st.cells.entry(i).or_default().clone()
    }

    fn start(
        &self,
        i: usize,
        cell: LayerCell,
    ) -> impl std::future::Future<Output = std::result::Result<Arc<Layer>, String>> + Send + 'static
    {
        let (p, cfg, scheme, q, ad, ex) = (
            self.provider.clone(),
            self.cfg.clone(),
            self.scheme,
            self.quantize,
            self.adapter.clone(),
            self.experts.clone(),
        );
        let (state, loads, peak) = (self.state.clone(), self.loads.clone(), self.peak.clone());
        let (trace, epoch) = (self.trace.clone(), self.epoch);
        async move {
            cell.get_or_init(|| async {
                loads.fetch_add(1, Ordering::SeqCst);
                note(&trace, epoch, i, TraceKind::LoadStart);
                let loaded = load_layer(&p, &cfg, scheme, q, i, ad.as_deref(), ex.as_ref())
                    .await
                    .map_err(|e| e.to_string());
                note(&trace, epoch, i, TraceKind::LoadEnd);
                let mut l = loaded?;
                l.validate(&cfg, i).map_err(|e| e.to_string())?;
                if cfg.arch.norm_plus_one {
                    l.fold_norm_offset();
                }
                let size = l.bytes();
                let mut st = state.lock().unwrap_or_else(|p| p.into_inner());
                st.sizes.insert(i, size);
                peak.fetch_max(st.sizes.values().sum(), Ordering::SeqCst);
                Ok(Arc::new(l))
            })
            .await
            .clone()
        }
    }

    fn evict(&self, keep: &[usize]) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            let used: usize = st.sizes.values().sum();
            if used <= self.budget {
                return;
            }
            let Some(victim) = st
                .recency
                .iter()
                .copied()
                .find(|x| !keep.contains(x) && st.sizes.contains_key(x))
            else {
                return;
            };
            st.cells.remove(&victim);
            st.sizes.remove(&victim);
            st.recency.retain(|x| *x != victim);
        }
    }

    fn block<T>(&self, f: impl std::future::Future<Output = T>) -> T {
        if tokio::runtime::Handle::try_current().is_ok() {
            tokio::task::block_in_place(|| self.handle.block_on(f))
        } else {
            self.handle.block_on(f)
        }
    }
}

impl LayerSource for StreamedLayers {
    fn count(&self) -> usize {
        self.cfg.layers
    }

    fn get(&self, i: usize) -> Result<Arc<Layer>> {
        let n = self.cfg.layers;
        note(&self.trace, self.epoch, i, TraceKind::GetCall);
        let cell = self.cell(i);
        // look ahead (wrapping: the next token starts again at layer 0)
        let mut window = vec![i];
        for k in 1..=self.depth.min(n.saturating_sub(1)) {
            let j = (i + k) % n;
            window.push(j);
            let cj = self.cell(j);
            if cj.get().is_none() {
                self.handle.spawn(self.start(j, cj));
            }
        }
        // `cell(j)` marked the look-ahead layers as most recent; make `i` the most recent
        self.cell(i);
        let result = self.block(self.start(i, cell));
        note(&self.trace, self.epoch, i, TraceKind::GetReturn);
        match result {
            Ok(l) => {
                self.evict(&window);
                Ok(l)
            }
            Err(msg) => {
                // forget the failed attempt so a later call retries
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                st.cells.remove(&i);
                st.recency.retain(|x| *x != i);
                Err(Error::Context(format!("streaming layer {i} failed: {msg}")))
            }
        }
    }

    fn resident_bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .sizes
            .values()
            .sum()
    }
}

/// Pairs up the events of a trace and measures overlap from the intervals themselves.
pub fn overlap_of(events: &[TraceEvent]) -> OverlapReport {
    let mut ev = events.to_vec();
    ev.sort_by_key(|e| e.at_us);
    let mut r = OverlapReport::default();
    let mut waiting: HashMap<usize, u64> = HashMap::new(); // layer -> time of an unanswered GetCall
    let mut loading: HashMap<usize, u64> = HashMap::new(); // layer -> time its load began
    let mut load_intervals: Vec<(u64, u64)> = Vec::new();
    let mut compute: Vec<(u64, u64)> = Vec::new(); // from GetReturn(i) until the next GetCall
    let mut open_compute: Option<u64> = None;
    for e in &ev {
        match e.kind {
            TraceKind::GetCall => {
                if let Some(start) = open_compute.take() {
                    compute.push((start, e.at_us));
                }
                waiting.insert(e.layer, e.at_us);
            }
            TraceKind::GetReturn => {
                if let Some(t) = waiting.remove(&e.layer) {
                    r.wait_ms += (e.at_us - t) as f64 / 1000.0;
                }
                open_compute = Some(e.at_us);
            }
            TraceKind::LoadStart => {
                if waiting.contains_key(&e.layer) {
                    r.demand_loads += 1;
                } else {
                    r.prefetched_loads += 1;
                }
                loading.insert(e.layer, e.at_us);
            }
            TraceKind::LoadEnd => {
                if let Some(t) = loading.remove(&e.layer) {
                    r.load_ms += (e.at_us - t) as f64 / 1000.0;
                    load_intervals.push((t, e.at_us));
                }
            }
        }
    }
    r.loads_overlapping_compute = load_intervals
        .iter()
        .filter(|(a, b)| compute.iter().any(|(c, d)| a < d && c < b))
        .count();
    r.hidden_fraction = if r.load_ms > 0.0 {
        1.0 - r.wait_ms / r.load_ms
    } else {
        0.0
    };
    r
}

/// Builds a model whose layers stream from `provider` within `budget` bytes.
/// The embedding and output matrices are loaded now and stay resident.
pub async fn load_streamed(
    p: &WeightProvider,
    cfg: &Config,
    opts: &LoadOptions,
    budget: usize,
    depth: usize,
) -> Result<(Model, Arc<StreamedLayers>)> {
    load_streamed_with(p, cfg, opts, budget, depth, budget).await
}

/// Like [`load_streamed`] with a separate memory budget for the expert cache of mixture-of-experts models.
pub async fn load_streamed_with(
    p: &WeightProvider,
    cfg: &Config,
    opts: &LoadOptions,
    budget: usize,
    depth: usize,
    expert_budget: usize,
) -> Result<(Model, Arc<StreamedLayers>)> {
    load_streamed_moe(p, cfg, opts, budget, depth, expert_budget)
        .await
        .map(|(m, l, _)| (m, l))
}

/// As [`load_streamed_moe`] with exact experts, or with little-used ones in a smaller format.
pub async fn load_streamed_moe(
    p: &WeightProvider,
    cfg: &Config,
    opts: &LoadOptions,
    budget: usize,
    depth: usize,
    expert_budget: usize,
) -> Result<(Model, Arc<StreamedLayers>, Option<Arc<StreamedExperts>>)> {
    load_streamed_approx(p, cfg, opts, budget, depth, expert_budget, None).await
}

/// As [`load_streamed_with`], also returning the expert store (for statistics) when the model is a mixture of experts.
pub async fn load_streamed_approx(
    p: &WeightProvider,
    cfg: &Config,
    opts: &LoadOptions,
    budget: usize,
    depth: usize,
    expert_budget: usize,
    low: Option<LowExperts>,
) -> Result<(Model, Arc<StreamedLayers>, Option<Arc<StreamedExperts>>)> {
    let cfg = &with_rope_factors(p, cfg).await?;
    let scheme = detect_scheme(p.manifest())
        .ok_or_else(|| Error::Config("no Llama-style tensor names found".into()))?;
    let n = scheme.names_for(&cfg.arch);
    let (e, b) = read(p, n.embed).await?;
    let embed = matrix(n.embed, &e, &b, scheme, opts.quantize, false)?.offload();
    let (final_norm, final_norm_bias) = load_final_norm(p, cfg, n.final_norm).await?;
    let output = if p.manifest().tensor(n.output).is_some() {
        let (e, b) = read(p, n.output).await?;
        Some(matrix(n.output, &e, &b, scheme, opts.quantize, false)?.offload())
    } else if cfg.tie_embeddings {
        None
    } else {
        return Err(Error::MissingTensor(n.output.into()));
    };
    // fail early if the architecture's tensors are not all present
    for i in 0..cfg.layers {
        let fused_qkv = p.manifest().tensor(&n.layer(i, n.qkv)).is_some();
        let fused_gu = p.manifest().tensor(&n.layer(i, n.gate_up)).is_some();
        let moe_layer = cfg
            .arch
            .moe
            .as_ref()
            .is_some_and(|m| m.layers.get(i).copied().unwrap_or(false));
        for (k, t) in [
            n.attn_norm,
            n.q,
            n.k,
            n.v,
            n.o,
            if cfg.arch.post_norms {
                n.pre_ffn_alt
            } else {
                n.ffn_norm
            },
            n.gate,
            n.up,
            n.down,
        ]
        .into_iter()
        .enumerate()
        {
            if ((cfg.arch.norm_weightless || cfg.arch.no_pre_norm) && (k == 0 || k == 5))
                || (cfg.arch.shares_norm() && k == 5)
                || (cfg.arch.plain_mlp && k == 6)
                || (fused_qkv && (1..=3).contains(&k))
                || (fused_gu && (6..=7).contains(&k))
                || (moe_layer && (6..=8).contains(&k))
            {
                continue;
            }
            let name = n.layer(i, t);
            if p.manifest().tensor(&name).is_none() {
                return Err(Error::MissingTensor(name));
            }
        }
    }
    if let Some(a) = &opts.adapter {
        check_adapter(p, cfg, scheme, a)?;
    }
    let nested = is_nested(p, cfg);
    if nested && low.is_some() {
        return Err(Error::Config(
            "this checkpoint already holds its experts as small bases with refinements; leave out the low-precision option"
                .into(),
        ));
    }
    let streamed_experts: Option<Arc<StreamedExperts>> = cfg.arch.moe.as_ref().map(|m| {
        let refine_budget = if nested { expert_budget / 2 } else { 0 };
        let e = StreamedExperts::new(
            p.clone(),
            cfg.clone(),
            scheme,
            opts.quantize,
            expert_budget - refine_budget,
            m.top_k.max(2),
        );
        Arc::new(match low {
            Some(l) => e.with_low_precision(l.format, l.full_bytes),
            None if nested => e.with_refinements(refine_budget as u64),
            None => e,
        })
    });
    let experts: Option<Arc<dyn ExpertSource>> =
        streamed_experts.clone().map(|e| e as Arc<dyn ExpertSource>);
    let layers = Arc::new(StreamedLayers::new(
        p.clone(),
        cfg.clone(),
        scheme,
        opts.quantize,
        opts.adapter.clone(),
        experts.clone(),
        budget,
        depth,
    ));
    struct Shared(Arc<StreamedLayers>);
    impl LayerSource for Shared {
        fn count(&self) -> usize {
            self.0.count()
        }
        fn get(&self, i: usize) -> Result<Arc<Layer>> {
            self.0.get(i)
        }
        fn resident_bytes(&self) -> usize {
            self.0.resident_bytes()
        }
    }
    let mut model = Model::with_source(
        cfg.clone(),
        embed,
        Box::new(Shared(layers.clone())),
        final_norm,
        output,
        opts.threads,
    )?;
    model.final_norm_bias = final_norm_bias;
    model.loop_gates = Arc::new(load_loop_gates(p, cfg).await?);
    if cfg.arch.tensor_style == crate::config::TensorStyle::Phi {
        model.output_bias = optional_vector(p, "lm_head.bias", cfg.vocab).await?;
    }
    let model = match experts {
        Some(e) => model.with_experts(e),
        None => model,
    };
    Ok((model, layers, streamed_experts))
}

/// Every update must target a layer matrix of this base model with matching
/// dimensions. A silently ignored update would leave the adapter half-applied.
fn check_adapter(
    p: &WeightProvider,
    cfg: &Config,
    scheme: Scheme,
    a: &crate::lora::Adapter,
) -> Result<()> {
    let n = scheme.names_for(&cfg.arch);
    if cfg.arch.mla.is_some() {
        return Err(Error::Config(
            "adapters for latent attention are not supported".into(),
        ));
    }
    let layer_targets: std::collections::HashSet<String> = (0..cfg.layers)
        .flat_map(|i| [n.q, n.k, n.v, n.o, n.gate, n.up, n.down].map(|s| n.layer(i, s)))
        .collect();
    let mut keys: Vec<&String> = a.updates.keys().collect();
    keys.sort();
    for k in keys {
        let l = &a.updates[k];
        let Some(t) = p.manifest().tensor(k).filter(|_| layer_targets.contains(k)) else {
            return Err(Error::Config(format!(
                "the adapter modifies '{k}', which is not a layer matrix of this base model (is it an adapter for a different model, or does it target embeddings/lm_head?)"
            )));
        };
        let (rows, cols) = shape_2d(t, scheme)?;
        if (rows, cols) != (l.rows, l.cols) {
            return Err(Error::Config(format!(
                "the adapter's update for '{k}' is {}×{}, the base tensor is {rows}×{cols}",
                l.rows, l.cols
            )));
        }
    }
    Ok(())
}

/// `base` with `adapter` applied beside its weights, sharing them (see [`Model::with_adapter`]).
pub fn adapt(
    base: &crate::model::Model,
    scheme: Scheme,
    adapter: &crate::lora::Adapter,
) -> Result<crate::model::Model> {
    use crate::model::Role;
    let n = scheme.names_for(&base.cfg.arch);
    base.with_adapter(adapter, &|i, r| {
        n.layer(
            i,
            match r {
                Role::Q => n.q,
                Role::K => n.k,
                Role::V => n.v,
                Role::O => n.o,
                Role::Gate => n.gate,
                Role::Up => n.up,
                Role::Down => n.down,
            },
        )
    })
}

/// Reads a PEFT-format adapter (safetensors plus `adapter_config.json`) stored as its own model.
pub async fn load_adapter(p: &WeightProvider) -> Result<crate::lora::Adapter> {
    use crate::lora::{Lora, parse_adapter_config, peft_target};
    let m = p.manifest();
    let cfg_file = m
        .files
        .iter()
        .find(|f| f.path.ends_with("adapter_config.json"))
        .ok_or_else(|| Error::Config("the adapter has no adapter_config.json".into()))?;
    let text = String::from_utf8_lossy(
        &p.read_range(&cfg_file.path, 0, cfg_file.size, ReadOptions::default())
            .await?
            .to_bytes(),
    )
    .into_owned();
    let (rank, scale) = parse_adapter_config(&text)?;
    type Half = Option<(Vec<f32>, usize, usize)>;
    let mut halves: HashMap<String, (Half, Half)> = HashMap::new();
    for t in &m.tensors {
        let Some((target, is_a)) = peft_target(&t.name) else {
            if t.name.contains("lora_") {
                return Err(Error::Config(format!(
                    "unsupported adapter tensor '{}' (only lora_A / lora_B weights are handled)",
                    t.name
                )));
            }
            continue;
        };
        let (_, bytes) = read(p, &t.name).await?;
        let vals = decode_float(&t.dtype, &bytes)
            .ok_or_else(|| bad(&t.name, format!("unsupported dtype {}", t.dtype)))?;
        let (r, c) = match t.shape.as_slice() {
            [r, c] => (*r as usize, *c as usize),
            _ => return Err(bad(&t.name, "expected a 2-D tensor")),
        };
        let e = halves.entry(target).or_default();
        if is_a {
            e.0 = Some((vals, r, c))
        } else {
            e.1 = Some((vals, r, c))
        }
    }
    let mut updates = HashMap::new();
    for (target, (a, b)) in halves {
        let (Some((av, ar, ac)), Some((bv, br, bc))) = (a, b) else {
            return Err(Error::Config(format!(
                "the adapter has only one of lora_A / lora_B for '{target}'"
            )));
        };
        if ar != bc {
            return Err(Error::Config(format!(
                "'{target}': lora_A has rank {ar} but lora_B has rank {bc}"
            )));
        }
        updates.insert(target, Lora::new(av, bv, ar, br, ac, scale)?);
    }
    if updates.is_empty() {
        return Err(Error::Config(
            "the adapter contains no lora_A / lora_B tensors".into(),
        ));
    }
    Ok(crate::lora::Adapter {
        updates,
        rank,
        scale,
        merge: false,
    })
}

// ───────────────────────── mixture-of-experts loading ─────────────────────────

#[doc(hidden)]
pub fn moe_suffixes(
    layout: MoeLayout,
) -> (
    &'static str,
    [&'static str; 3],
    &'static str,
    [&'static str; 3],
    &'static str,
) {
    // (router, [gate, up, down] per expert with `{e}` for the index, shared prefix, shared [gate, up, down], shared-gate)
    match layout {
        MoeLayout::Qwen => (
            "mlp.gate.weight",
            [
                "mlp.experts.{e}.gate_proj.weight",
                "mlp.experts.{e}.up_proj.weight",
                "mlp.experts.{e}.down_proj.weight",
            ],
            "",
            [
                "mlp.shared_expert.gate_proj.weight",
                "mlp.shared_expert.up_proj.weight",
                "mlp.shared_expert.down_proj.weight",
            ],
            "mlp.shared_expert_gate.weight",
        ),
        MoeLayout::DeepSeek => (
            "mlp.gate.weight",
            [
                "mlp.experts.{e}.gate_proj.weight",
                "mlp.experts.{e}.up_proj.weight",
                "mlp.experts.{e}.down_proj.weight",
            ],
            "",
            [
                "mlp.shared_experts.gate_proj.weight",
                "mlp.shared_experts.up_proj.weight",
                "mlp.shared_experts.down_proj.weight",
            ],
            "",
        ),
        MoeLayout::Mixtral => (
            "block_sparse_moe.gate.weight",
            [
                "block_sparse_moe.experts.{e}.w1.weight",
                "block_sparse_moe.experts.{e}.w3.weight",
                "block_sparse_moe.experts.{e}.w2.weight",
            ],
            "",
            ["", "", ""],
            "",
        ),
        MoeLayout::GraniteFused => (
            "block_sparse_moe.router.layer.weight",
            [
                "block_sparse_moe.input_linear.weight",
                "",
                "block_sparse_moe.output_linear.weight",
            ],
            "",
            ["", "", ""],
            "",
        ),
        MoeLayout::Gguf => (
            "ffn_gate_inp.weight",
            [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ],
            "",
            [
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ],
            "ffn_gate_inp_shexp.weight",
        ),
    }
}

/// The layout as stored: GGUF files always use ggml names whatever the config says.
#[doc(hidden)]
pub fn effective_layout(cfg: &Config, scheme: Scheme) -> MoeLayout {
    if scheme == Scheme::Gguf {
        MoeLayout::Gguf
    } else {
        cfg.arch.moe.as_ref().map_or(MoeLayout::Qwen, |m| m.layout)
    }
}

/// One expert's 2-D slice of a stacked tensor (`[E, a, b]` in safetensors, `[b, a, E]` in GGUF), read by byte range.
async fn read_expert_slice(
    p: &WeightProvider,
    name: &str,
    e: usize,
    experts: usize,
    scheme: Scheme,
) -> Result<(TensorEntry, Blob)> {
    let t = p
        .manifest()
        .tensor(name)
        .ok_or_else(|| Error::MissingTensor(name.into()))?
        .clone();
    if t.shape.len() != 3 {
        return Err(bad(
            name,
            format!(
                "expected a stacked 3-D expert tensor, found shape {:?}",
                t.shape
            ),
        ));
    }
    let (count, rest): (u64, Vec<u64>) = if scheme == Scheme::Gguf {
        (t.shape[2], t.shape[..2].to_vec())
    } else {
        (t.shape[0], t.shape[1..].to_vec())
    };
    if count as usize != experts || t.len % count != 0 {
        return Err(bad(
            name,
            format!("stacks {count} experts, the configuration says {experts}"),
        ));
    }
    let per = t.len / count;
    let file = &p.manifest().files[t.file as usize].path;
    let bytes = p
        .read_range(file, t.offset + e as u64 * per, per, ReadOptions::default())
        .await?
        .to_bytes();
    let mut part = t;
    part.shape = rest;
    part.len = per;
    Ok((part, Blob::from_bytes(bytes)))
}

/// Ends the name of a tensor that refines the one it is named after: `quantize --refine` stores an expert as a coarse base,
/// which runs by itself, and what its rounding left over, which can be fetched later and added (levers 80 and 81).
pub const REFINE: &str = ".refine";

/// Names of the refinement of expert `e`, if the checkpoint has one.
fn refine_names(
    p: &WeightProvider,
    cfg: &Config,
    scheme: Scheme,
    layer: usize,
    e: usize,
) -> Option<Vec<String>> {
    let layout = effective_layout(cfg, scheme);
    if !matches!(
        layout,
        MoeLayout::Qwen | MoeLayout::Mixtral | MoeLayout::DeepSeek
    ) {
        return None;
    }
    let names: Vec<String> = moe_suffixes(layout)
        .1
        .iter()
        .map(|s| {
            scheme
                .names()
                .layer(layer, &s.replace("{e}", &e.to_string()))
                + REFINE
        })
        .collect();
    names
        .iter()
        .all(|n| p.manifest().tensor(n).is_some())
        .then_some(names)
}

/// Whether the experts are stored as bases with refinements.
pub fn is_nested(p: &WeightProvider, cfg: &Config) -> bool {
    let Some(scheme) = detect_scheme(p.manifest()) else {
        return false;
    };
    cfg.arch
        .moe
        .as_ref()
        .and_then(|m| {
            let l = m.layers.iter().position(|l| *l)?;
            Some((l, m.stored(l, 0)))
        })
        .is_some_and(|(l, e)| refine_names(p, cfg, scheme, l, e).is_some())
}

/// Loads expert `e` of MoE layer `layer`, whatever the checkpoint's layout. Of a nested expert this is the base.
pub async fn load_expert(
    p: &WeightProvider,
    cfg: &Config,
    scheme: Scheme,
    q: Option<Format>,
    layer: usize,
    e: usize,
) -> Result<Expert> {
    load_expert_part(p, cfg, scheme, q, layer, e, "").await
}

async fn load_expert_part(
    p: &WeightProvider,
    cfg: &Config,
    scheme: Scheme,
    q: Option<Format>,
    layer: usize,
    e: usize,
    part: &str,
) -> Result<Expert> {
    let moe = cfg
        .arch
        .moe
        .as_ref()
        .ok_or_else(|| Error::Config("not a mixture-of-experts configuration".into()))?;
    let e = moe.stored(layer, e);
    let n = scheme.names();
    let layout = effective_layout(cfg, scheme);
    let (_, per, _, _, _) = moe_suffixes(layout);
    let (dim, ff) = (cfg.dim, moe.expert_ff);
    let check = |m: Matrix, rows: usize, cols: usize, what: &str| -> Result<Matrix> {
        if (m.rows(), m.cols()) == (rows, cols) {
            Ok(m)
        } else {
            Err(Error::Config(format!(
                "layer {layer} expert {e} {what} is {}×{}, expected {rows}×{cols}",
                m.rows(),
                m.cols()
            )))
        }
    };
    match layout {
        MoeLayout::Qwen | MoeLayout::Mixtral | MoeLayout::DeepSeek => {
            let names: Vec<String> = per
                .iter()
                .map(|s| n.layer(layer, &s.replace("{e}", &e.to_string())) + part)
                .collect();
            let got = futures::future::try_join_all(names.iter().map(|nm| read(p, nm))).await?;
            let m = |k: usize| matrix(&names[k], &got[k].0, &got[k].1, scheme, q, true);
            Ok(Expert {
                gate: check(m(0)?, ff, dim, "gate")?,
                up: check(m(1)?, ff, dim, "up")?,
                down: check(m(2)?, dim, ff, "down")?,
            })
        }
        MoeLayout::GraniteFused => {
            let (inp, out) = (n.layer(layer, per[0]), n.layer(layer, per[2]));
            let ((ie, ib), (oe, ob)) = futures::future::try_join(
                read_expert_slice(p, &inp, e, moe.experts, scheme),
                read_expert_slice(p, &out, e, moe.experts, scheme),
            )
            .await?;
            let halves = split_rows(&ie, &ib, scheme, &[ff, ff])?;
            Ok(Expert {
                gate: check(
                    matrix(&inp, &halves[0].0, &halves[0].1, scheme, q, true)?,
                    ff,
                    dim,
                    "gate",
                )?,
                up: check(
                    matrix(&inp, &halves[1].0, &halves[1].1, scheme, q, true)?,
                    ff,
                    dim,
                    "up",
                )?,
                down: check(matrix(&out, &oe, &ob, scheme, q, true)?, dim, ff, "down")?,
            })
        }
        MoeLayout::Gguf => {
            let names: Vec<String> = per.iter().map(|s| n.layer(layer, s)).collect();
            let got = futures::future::try_join_all(
                names
                    .iter()
                    .map(|nm| read_expert_slice(p, nm, e, moe.experts, scheme)),
            )
            .await?;
            let m = |k: usize| matrix(&names[k], &got[k].0, &got[k].1, scheme, q, true);
            Ok(Expert {
                gate: check(m(0)?, ff, dim, "gate")?,
                up: check(m(1)?, ff, dim, "up")?,
                down: check(m(2)?, dim, ff, "down")?,
            })
        }
    }
}

async fn load_moe_ffn(
    p: &WeightProvider,
    cfg: &Config,
    scheme: Scheme,
    q: Option<Format>,
    layer: usize,
    experts: Arc<dyn ExpertSource>,
) -> Result<MoeFfn> {
    let moe = cfg
        .arch
        .moe
        .as_ref()
        .ok_or_else(|| Error::Config("not a mixture-of-experts configuration".into()))?;
    let n = scheme.names();
    let (router_suffix, _, _, shared, shared_gate) = moe_suffixes(effective_layout(cfg, scheme));
    let router_name = n.layer(layer, router_suffix);
    let (e, b) = read(p, &router_name).await?;
    let router = matrix(&router_name, &e, &b, scheme, q, false)?;
    let shared = match moe.shared_ff {
        Some(w) => {
            let names: Vec<String> = shared.iter().map(|s| n.layer(layer, s)).collect();
            if names.iter().any(|s| s.ends_with('.')) || shared[0].is_empty() {
                return Err(Error::Config(
                    "this checkpoint layout has no shared expert".into(),
                ));
            }
            let got = futures::future::try_join_all(names.iter().map(|nm| read(p, nm))).await?;
            let m = |k: usize| matrix(&names[k], &got[k].0, &got[k].1, scheme, q, true);
            let _ = w;
            let gate = if moe.shared_gated && !shared_gate.is_empty() {
                let gn = n.layer(layer, shared_gate);
                let (ge, gb) = read(p, &gn).await?;
                Some(matrix(&gn, &ge, &gb, scheme, None, false)?)
            } else {
                None
            };
            Some(SharedExpert {
                expert: Expert {
                    gate: m(0)?,
                    up: m(1)?,
                    down: m(2)?,
                },
                gate,
            })
        }
        None => None,
    };
    let bias = if matches!(moe.gate, crate::config::Gate::Sigmoid { .. }) {
        let name = n.layer(
            layer,
            match effective_layout(cfg, scheme) {
                MoeLayout::Mixtral => "block_sparse_moe.e_score_correction_bias",
                _ => "mlp.gate.e_score_correction_bias",
            },
        );
        optional_vector(p, &name, moe.experts).await?
    } else {
        None
    };
    Ok(MoeFfn {
        bias,
        layer,
        router,
        experts,
        shared,
    })
}

/// Experts streamed on demand through the provider. Only the experts the router picks are read;
/// a GDSF cache ([`ws_moe::cache::ExpertCache`]) keeps the useful ones within a byte budget, and
/// after each layer's routing the next layer's likely experts are prefetched by an online
/// frequency model of past routes.
/// Which experts are held at full precision when the rest are held in a smaller format: those whose outputs weigh most
/// (gate weight × error of the small format) per byte, within a budget ([`ws_moe::precision::choose_refinements`]).
struct ExpertPrecision {
    /// The smaller format to convert to; `None` for a nested checkpoint, whose experts are stored that way.
    low: Option<Format>,
    budget: u64,
    full: std::collections::HashSet<ws_moe::ExpertKey>,
    stats: std::collections::HashMap<ws_moe::ExpertKey, ws_moe::precision::ExpertStats>,
    routed: usize,
}

impl ExpertPrecision {
    /// Routed tokens between decisions.
    const EVERY: usize = 256;

    /// Adds the gate weight a layer's tokens put on its experts. When it is time to decide again, returns the experts
    /// that should now be held at the other precision.
    fn routed(
        &mut self,
        demand: &[ws_moe::census::Demand],
        tokens: usize,
    ) -> Vec<ws_moe::ExpertKey> {
        for d in demand {
            if let Some(s) = self.stats.get_mut(&d.key) {
                s.gate_mass += d.gate_mass;
            }
        }
        self.routed += tokens;
        if self.routed < Self::EVERY {
            return Vec::new();
        }
        self.routed = 0;
        let stats: Vec<_> = self.stats.values().copied().collect();
        let new: std::collections::HashSet<_> =
            ws_moe::precision::choose_refinements(&stats, self.budget, 1e-3)
                .into_iter()
                .collect();
        let changed = new.symmetric_difference(&self.full).copied().collect();
        self.full = new;
        // older use fades, so the choice follows the text
        self.stats.values_mut().for_each(|s| s.gate_mass *= 0.5);
        changed
    }
}

#[derive(Default)]
struct ReadPace {
    /// Smoothed bytes per second and size of one read.
    bytes_per_s: f64,
    bytes: f64,
    /// Smoothed time from one layer's routing to the next one's: how long a read-ahead has.
    layer_s: f64,
    routed: Option<(usize, std::time::Instant)>,
}

fn smooth(old: &mut f64, new: f64) {
    *old = if *old == 0.0 {
        new
    } else {
        *old * 0.9 + new * 0.1
    };
}

pub struct StreamedExperts {
    provider: WeightProvider,
    cfg: Config,
    scheme: Scheme,
    quantize: Option<Format>,
    handle: tokio::runtime::Handle,
    cache: Arc<Mutex<ws_moe::cache::ExpertCache<Arc<Expert>>>>,
    inflight: Arc<Mutex<std::collections::HashSet<(usize, usize)>>>,
    controller: Mutex<ws_moe::controller::Controller>,
    prefetch_width: usize,
    /// Measured cost of reading experts, and when the current layer was routed.
    pace: Arc<Mutex<ReadPace>>,
    /// Keep little-used experts in a smaller format (approximate; off unless asked for).
    precision: Option<Arc<Mutex<ExpertPrecision>>>,
    /// Refinements in memory, of the experts chosen for full precision.
    refinements: Mutex<std::collections::HashMap<ws_moe::ExpertKey, Arc<Expert>>>,
    loads: Arc<AtomicUsize>,
    prefetched: Arc<AtomicUsize>,
}

impl StreamedExperts {
    /// Must be created inside a tokio runtime.
    pub fn new(
        provider: WeightProvider,
        cfg: Config,
        scheme: Scheme,
        quantize: Option<Format>,
        budget: usize,
        prefetch_width: usize,
    ) -> StreamedExperts {
        let moe = cfg.arch.moe.as_ref().expect("a MoE configuration");
        let controller = ws_moe::controller::Controller::new(cfg.layers, moe.experts);
        StreamedExperts {
            provider,
            cfg,
            scheme,
            quantize,
            handle: tokio::runtime::Handle::current(),
            cache: Arc::new(Mutex::new(ws_moe::cache::ExpertCache::new(budget as u64))),
            inflight: Arc::new(Mutex::new(Default::default())),
            controller: Mutex::new(controller),
            prefetch_width,
            pace: Arc::default(),
            precision: None,
            refinements: Mutex::default(),
            loads: Arc::new(AtomicUsize::new(0)),
            prefetched: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Holds experts in `low` except the most influential ones, which get `full_budget` bytes at full precision. The
    /// output becomes an approximation: use it only when the experts do not fit otherwise.
    pub fn with_low_precision(mut self, low: Format, full_budget: u64) -> StreamedExperts {
        self.precision = Some(Arc::new(Mutex::new(ExpertPrecision {
            low: Some(low),
            budget: full_budget,
            full: Default::default(),
            stats: Default::default(),
            routed: 0,
        })));
        self
    }

    /// For a nested checkpoint: runs the bases, and adds the refinements of the most influential experts within `budget`
    /// bytes. Changing an expert's precision reads (or drops) its refinement only.
    pub fn with_refinements(mut self, budget: u64) -> StreamedExperts {
        let mut stats = std::collections::HashMap::new();
        if let Some(m) = &self.cfg.arch.moe {
            for (layer, _) in m.layers.iter().enumerate().filter(|(_, on)| **on) {
                for e in (0..m.experts).filter(|e| m.stored(layer, *e) == *e) {
                    let names = refine_names(&self.provider, &self.cfg, self.scheme, layer, e);
                    let bytes = names
                        .iter()
                        .flatten()
                        .filter_map(|n| self.provider.manifest().tensor(n).map(|t| t.len));
                    let key = ws_moe::ExpertKey::new(layer, e);
                    stats.insert(
                        key,
                        ws_moe::precision::ExpertStats {
                            key,
                            gate_mass: 0.0,
                            // every base has the same format, so about the same error: use decides
                            residual_rel: 1.0,
                            refinement_bytes: bytes.sum(),
                        },
                    );
                }
            }
        }
        self.precision = Some(Arc::new(Mutex::new(ExpertPrecision {
            low: None,
            budget,
            full: Default::default(),
            stats,
            routed: 0,
        })));
        self
    }

    /// Experts chosen for full precision right now (0 without [`Self::with_low_precision`]).
    pub fn at_full_precision(&self) -> usize {
        self.precision.as_ref().map_or(0, |p| {
            p.lock().unwrap_or_else(|p| p.into_inner()).full.len()
        })
    }

    /// Experts read from the provider (demand and prefetch).
    pub fn loads(&self) -> usize {
        self.loads.load(Ordering::SeqCst)
    }

    /// How many of those were prefetches.
    pub fn prefetched(&self) -> usize {
        self.prefetched.load(Ordering::SeqCst)
    }

    pub fn cache_stats(&self) -> ws_moe::cache::CacheStats {
        self.cache.lock().unwrap_or_else(|p| p.into_inner()).stats()
    }

    fn fetch(
        &self,
        layer: usize,
        expert: usize,
    ) -> impl std::future::Future<Output = Result<Arc<Expert>>> + Send + 'static {
        let (p, cfg, scheme, q) = (
            self.provider.clone(),
            self.cfg.clone(),
            self.scheme,
            self.quantize,
        );
        let (cache, loads, pace) = (self.cache.clone(), self.loads.clone(), self.pace.clone());
        let precision = self.precision.clone();
        async move {
            loads.fetch_add(1, Ordering::SeqCst);
            let started = std::time::Instant::now();
            let full = load_expert(&p, &cfg, scheme, q, layer, expert).await?;
            let key = ws_moe::ExpertKey::new(layer, expert);
            let ex = Arc::new(match &precision {
                None => full,
                Some(p) => {
                    let low = p.lock().unwrap_or_else(|p| p.into_inner()).low;
                    let small = low.map(|low| full.requantized(low));
                    let mut g = p.lock().unwrap_or_else(|p| p.into_inner());
                    let bytes = full.bytes() as u64;
                    match small {
                        // a nested base, or already as small
                        None => full,
                        Some(small) if small.bytes() as u64 >= bytes => full,
                        Some(small) => {
                            g.stats
                                .entry(key)
                                .or_insert_with(|| ws_moe::precision::ExpertStats {
                                    key,
                                    gate_mass: 0.0,
                                    residual_rel: full.distance(&small),
                                    refinement_bytes: bytes,
                                });
                            if g.full.contains(&key) { full } else { small }
                        }
                    }
                }
            });
            let bytes = ex.bytes() as u64;
            {
                let mut g = pace.lock().unwrap_or_else(|p| p.into_inner());
                let secs = started.elapsed().as_secs_f64().max(1e-9);
                smooth(&mut g.bytes_per_s, bytes as f64 / secs);
                smooth(&mut g.bytes, bytes as f64);
            }
            let _ = cache.lock().unwrap_or_else(|p| p.into_inner()).insert(
                ws_moe::ExpertKey::new(layer, expert),
                ex.clone(),
                bytes,
                bytes as f64,
                1.0,
            );
            Ok(ex)
        }
    }

    fn top_k(&self) -> usize {
        self.cfg.arch.moe.as_ref().map_or(1, |m| m.top_k)
    }

    fn next_moe_layer(&self, from: usize) -> Option<usize> {
        let moe = self.cfg.arch.moe.as_ref()?;
        (from..self.cfg.layers).find(|l| moe.layers.get(*l).copied().unwrap_or(false))
    }

    /// Starts reading an expert unless it is resident or being read.
    fn spawn_read(&self, layer: usize, e: usize, ahead: bool) {
        let resident = self
            .cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&ws_moe::ExpertKey::new(layer, e));
        if resident
            || !self
                .inflight
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert((layer, e))
        {
            return;
        }
        let (fut, inflight, prefetched) = (
            self.fetch(layer, e),
            self.inflight.clone(),
            self.prefetched.clone(),
        );
        self.handle.spawn(async move {
            if fut.await.is_ok() && ahead {
                prefetched.fetch_add(1, Ordering::SeqCst);
            }
            inflight
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&(layer, e));
        });
    }

    /// Reads ahead the predicted experts that are worth it: the time a hit saves, weighed by its chance, must exceed the
    /// time a miss wastes ([`ws_moe::prefetch`]). At most `prefetch_width` at a time.
    fn read_ahead(&self, layer: usize, predicted: &[(usize, f64)]) {
        use ws_moe::prefetch::{Candidate, Params, Tier, plan};
        if self.prefetch_width == 0 {
            return;
        }
        let (tier, bytes, deadline_s) = {
            let g = self.pace.lock().unwrap_or_else(|p| p.into_inner());
            if g.bytes_per_s == 0.0 {
                // nothing has been read yet, so nothing is known about the cost: go by the ranking alone
                drop(g);
                for (e, _) in predicted.iter().take(self.prefetch_width) {
                    self.spawn_read(layer, *e, true);
                }
                return;
            }
            (
                Tier {
                    bytes_per_s: g.bytes_per_s,
                    latency_s: 0.0,
                },
                g.bytes as u64,
                g.layer_s,
            )
        };
        let cands: Vec<Candidate> = {
            let c = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            predicted
                .iter()
                .map(|(e, p)| (ws_moe::ExpertKey::new(layer, *e), *p))
                .filter(|(k, _)| !c.contains(k))
                .map(|(key, prob)| Candidate {
                    key,
                    prob,
                    bytes,
                    // even a read that is not finished in time shortens the wait by what it has done
                    deadline_s: deadline_s.max(tier.transfer_s(bytes) * 0.5),
                    tier,
                })
                .collect()
        };
        for d in plan(&cands, &Params::default())
            .into_iter()
            .take(self.prefetch_width)
        {
            self.spawn_read(layer, d.key.expert as usize, true);
        }
    }

    fn block<T>(&self, f: impl std::future::Future<Output = T>) -> T {
        if tokio::runtime::Handle::try_current().is_ok() {
            tokio::task::block_in_place(|| self.handle.block_on(f))
        } else {
            self.handle.block_on(f)
        }
    }
}

impl ExpertSource for StreamedExperts {
    fn learned(&self) -> Option<ws_moe::controller::Learned> {
        let c = self.controller.lock().unwrap_or_else(|p| p.into_inner());
        Some(c.learned())
    }

    fn start_from(&self, l: &ws_moe::controller::Learned) -> bool {
        self.controller
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .start_from(l, 200.0)
    }

    fn get(&self, layer: usize, expert: usize) -> Result<Arc<Expert>> {
        let key = ws_moe::ExpertKey::new(layer, expert);
        loop {
            if let Some(e) = self
                .cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get(&key)
            {
                return Ok(e.clone());
            }
            // claim the read; if a prefetch (or another thread) already holds it, wait for that instead of reading twice
            if self
                .inflight
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert((layer, expert))
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        let result = self.block(self.fetch(layer, expert));
        self.inflight
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&(layer, expert));
        result
    }

    fn refinement(&self, layer: usize, expert: usize) -> Result<Option<Arc<Expert>>> {
        let key = ws_moe::ExpertKey::new(layer, expert);
        let wanted = self.precision.as_ref().is_some_and(|p| {
            let g = p.lock().unwrap_or_else(|p| p.into_inner());
            g.low.is_none() && g.full.contains(&key)
        });
        if !wanted {
            return Ok(None);
        }
        let held = || self.refinements.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(r) = held().get(&key) {
            return Ok(Some(r.clone()));
        }
        let r = Arc::new(self.block(load_expert_part(
            &self.provider,
            &self.cfg,
            self.scheme,
            None,
            layer,
            expert,
            REFINE,
        ))?);
        held().insert(key, r.clone());
        Ok(Some(r))
    }

    fn begin(&self, tokens: &[u32]) {
        let mut c = self.controller.lock().unwrap_or_else(|p| p.into_inner());
        c.begin(tokens);
        // the tokens alone say something about the first expert layer
        if let Some(first) = self.next_moe_layer(0) {
            let p = c.predict(first, self.top_k());
            drop(c);
            self.read_ahead(first, &p);
        }
    }

    fn routed(&self, layer: usize, routes: &[Vec<(usize, f32)>], hidden: &[f32]) {
        // everything this layer needs, once each, most used first: read what is missing together, not one after the other
        let demand = ws_moe::census::census(layer, routes);
        let missing = {
            let c = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            ws_moe::census::missing(&demand, |k| c.contains(k))
        };
        // only as many as the cache can hold beside what is in use, or they would push each other out before being used
        let together = {
            let size = self.pace.lock().unwrap_or_else(|p| p.into_inner()).bytes;
            let budget = self
                .cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .budget();
            if size > 0.0 {
                (budget as f64 / size / 2.0) as usize
            } else {
                0
            }
        };
        if let Some(p) = &self.precision {
            let mut g = p.lock().unwrap_or_else(|p| p.into_inner());
            let changed = g.routed(&demand, routes.len());
            if g.low.is_none() {
                // the bases stay; refinements no longer wanted go, new ones are read when first needed
                let mut held = self.refinements.lock().unwrap_or_else(|p| p.into_inner());
                held.retain(|k, _| g.full.contains(k));
            } else {
                drop(g);
                let mut c = self.cache.lock().unwrap_or_else(|p| p.into_inner());
                for k in changed {
                    // read again, in the other format, when next needed
                    c.remove(&k);
                }
            }
        }
        if missing.len() > 1 && missing.len() <= together {
            for d in &missing {
                self.spawn_read(layer, d.key.expert as usize, false);
            }
        }
        {
            let mut g = self.pace.lock().unwrap_or_else(|p| p.into_inner());
            let now = std::time::Instant::now();
            if let Some((l, at)) = g.routed.replace((layer, now))
                && l < layer
            {
                smooth(&mut g.layer_s, (now - at).as_secs_f64());
            }
        }
        let mut c = self.controller.lock().unwrap_or_else(|p| p.into_inner());
        c.observe(layer, &routes.to_vec(), hidden);
        // after the last layer, on to the first one of the next token
        let (next, p) = match self.next_moe_layer(layer + 1) {
            Some(n) => (n, c.predict(n, self.top_k())),
            None => match self.next_moe_layer(0) {
                Some(n) => (n, c.predict_next(n, self.top_k())),
                None => return,
            },
        };
        drop(c);
        self.read_ahead(next, &p);
    }

    fn resident_bytes(&self) -> usize {
        self.cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .used_bytes() as usize
            + self
                .refinements
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .values()
                .map(|e| e.bytes())
                .sum::<usize>()
    }
}

/// True when the model's tensors are a Hugging Face Mamba checkpoint.
pub fn is_mamba(p: &WeightProvider) -> bool {
    p.manifest()
        .tensor("backbone.layers.0.mixer.in_proj.weight")
        .is_some()
        || is_hybrid(p)
}

/// True for a Granite-style hybrid: ordinary decoder names with Mamba mixers in some layers.
fn is_hybrid(p: &WeightProvider) -> bool {
    p.manifest()
        .tensors
        .iter()
        .any(|t| t.name.starts_with("model.layers.") && t.name.ends_with(".mamba.A_log"))
}

/// Loads a Hugging Face Mamba checkpoint (`backbone.*` tensors).
pub async fn load_mamba(
    p: &WeightProvider,
    cfg: &crate::mamba::MambaConfig,
    opts: &LoadOptions,
) -> Result<crate::mamba::MambaModel> {
    use crate::mamba::MambaModel;
    let dim = cfg.dim;
    let mat = |name: String, rows: usize, cols: usize, requantize: bool| async move {
        let (e, b) = read(p, &name).await?;
        let m = matrix(&name, &e, &b, Scheme::Hf, opts.quantize, requantize)?;
        if (m.rows(), m.cols()) != (rows, cols) {
            return Err(bad(
                &name,
                format!("is {}×{}, expected {rows}×{cols}", m.rows(), m.cols()),
            ));
        }
        Ok::<Matrix, Error>(m)
    };
    let vec_of = |name: String, len: usize| async move {
        let (e, b) = read(p, &name).await?;
        vector(&name, &e, &b, len)
    };
    if let Some(hy) = &cfg.hybrid {
        return load_hybrid(p, cfg, hy, opts).await;
    }
    let embed = mat("backbone.embeddings.weight".into(), cfg.vocab, dim, false).await?;
    let mut layers = Vec::with_capacity(cfg.layers);
    let mut layers2 = Vec::new();
    for i in 0..cfg.layers {
        let n = |s: &str| format!("backbone.layers.{i}.{s}");
        if let Some(v2) = cfg.v2 {
            let at = format!("backbone.layers.{i}.mixer.");
            let norm = vec_of(n("norm.weight"), dim).await?;
            layers2.push(load_mamba2(p, cfg, v2, opts, &at, norm).await?);
            continue;
        }
        let norm = vec_of(n("norm.weight"), dim).await?;
        layers.push(load_mamba1(p, cfg, opts, &n("mixer."), norm, false).await?);
    }
    let norm_f = vec_of("backbone.norm_f.weight".into(), dim).await?;
    let head = if p.manifest().tensor("lm_head.weight").is_some() {
        Some(mat("lm_head.weight".into(), cfg.vocab, dim, false).await?)
    } else {
        None
    };
    Ok(MambaModel {
        cfg: cfg.clone(),
        embed,
        layers,
        layers2,
        blocks: Vec::new(),
        norm_f,
        head,
        threads: opts.threads,
    })
}

/// One matrix of a checkpoint, with its expected size.
pub(crate) async fn sized(
    p: &WeightProvider,
    name: &str,
    rows: usize,
    cols: usize,
    opts: &LoadOptions,
) -> Result<Matrix> {
    let (e, b) = read(p, name).await?;
    let m = matrix(name, &e, &b, Scheme::Hf, opts.quantize, true)?;
    if (m.rows(), m.cols()) != (rows, cols) {
        return Err(bad(
            name,
            format!("is {}×{}, expected {rows}×{cols}", m.rows(), m.cols()),
        ));
    }
    Ok(m)
}

pub(crate) async fn sized_vec(p: &WeightProvider, name: &str, len: usize) -> Result<Vec<f32>> {
    let (e, b) = read(p, name).await?;
    vector(name, &e, &b, len)
}

/// The Mamba mixer whose tensors start with `at`.
async fn load_mamba1(
    p: &WeightProvider,
    cfg: &crate::mamba::MambaConfig,
    opts: &LoadOptions,
    at: &str,
    norm: Vec<f32>,
    parameter_norms: bool,
) -> Result<crate::mamba::MambaLayer> {
    let (inner, state, dim, rank) = (cfg.inner, cfg.state, cfg.dim, cfg.dt_rank);
    let n = |s: &str| format!("{at}{s}");
    let bias = async |on: bool, name: String, len: usize| -> Result<Option<Vec<f32>>> {
        if on {
            sized_vec(p, &name, len).await.map(Some)
        } else {
            Ok(None)
        }
    };
    Ok(crate::mamba::MambaLayer {
        norm,
        in_proj: sized(p, &n("in_proj.weight"), 2 * inner, dim, opts).await?,
        in_bias: bias(cfg.proj_bias, n("in_proj.bias"), 2 * inner).await?,
        conv_w: sized_vec(p, &n("conv1d.weight"), inner * cfg.conv_kernel).await?,
        conv_b: bias(cfg.conv_bias, n("conv1d.bias"), inner).await?,
        x_proj: sized(p, &n("x_proj.weight"), rank + 2 * state, inner, opts).await?,
        dt_proj: sized(p, &n("dt_proj.weight"), inner, rank, opts).await?,
        dt_bias: sized_vec(p, &n("dt_proj.bias"), inner).await?,
        a: sized_vec(p, &n("A_log"), inner * state)
            .await?
            .iter()
            .map(|v| -v.exp())
            .collect(),
        d: sized_vec(p, &n("D"), inner).await?,
        out_proj: sized(p, &n("out_proj.weight"), dim, inner, opts).await?,
        out_bias: bias(cfg.proj_bias, n("out_proj.bias"), dim).await?,
        parameter_norms: if parameter_norms {
            Some([
                sized_vec(p, &n("dt_layernorm.weight"), rank).await?,
                sized_vec(p, &n("b_layernorm.weight"), state).await?,
                sized_vec(p, &n("c_layernorm.weight"), state).await?,
            ])
        } else {
            None
        },
    })
}

/// The Mamba-2 mixer whose tensors start with `at`.
async fn load_mamba2(
    p: &WeightProvider,
    cfg: &crate::mamba::MambaConfig,
    v2: crate::mamba::V2,
    opts: &LoadOptions,
    at: &str,
    norm: Vec<f32>,
) -> Result<crate::mamba::Mamba2Layer> {
    let (inner, dim, conv_dim) = (cfg.inner, cfg.dim, cfg.conv_dim());
    let n = |s: &str| format!("{at}{s}");
    let wide = inner + conv_dim + v2.heads;
    let bias = async |on: bool, name: String, len: usize| -> Result<Option<Vec<f32>>> {
        if on {
            sized_vec(p, &name, len).await.map(Some)
        } else {
            Ok(None)
        }
    };
    Ok(crate::mamba::Mamba2Layer {
        norm,
        in_proj: sized(p, &n("in_proj.weight"), wide, dim, opts).await?,
        in_bias: bias(cfg.proj_bias, n("in_proj.bias"), wide).await?,
        conv_w: sized_vec(p, &n("conv1d.weight"), conv_dim * cfg.conv_kernel).await?,
        conv_b: bias(cfg.conv_bias, n("conv1d.bias"), conv_dim).await?,
        dt_bias: sized_vec(p, &n("dt_bias"), v2.heads).await?,
        a: sized_vec(p, &n("A_log"), v2.heads)
            .await?
            .iter()
            .map(|v| -v.exp())
            .collect(),
        d: sized_vec(p, &n("D"), v2.heads).await?,
        gate_norm: match cfg.hybrid.as_ref().map(|h| h.gate_norm) {
            Some(crate::mamba::GateNorm::None) => Vec::new(),
            _ => sized_vec(p, &n("norm.weight"), inner).await?,
        },
        out_proj: sized(p, &n("out_proj.weight"), dim, inner, opts).await?,
        out_bias: bias(
            cfg.hybrid.as_ref().map_or(cfg.proj_bias, |h| h.out_bias),
            n("out_proj.bias"),
            dim,
        )
        .await?,
    })
}

async fn load_hybrid(
    p: &WeightProvider,
    cfg: &crate::mamba::MambaConfig,
    hy: &crate::mamba::HybridConfig,
    opts: &LoadOptions,
) -> Result<crate::mamba::MambaModel> {
    use crate::mamba::{Attention, GatedFfn, HybridBlock, Kind};
    let dim = cfg.dim;
    let exact = LoadOptions {
        quantize: None,
        ..opts.clone()
    };
    let mut blocks = Vec::with_capacity(cfg.layers);
    for (i, kind) in hy.kinds.iter().enumerate() {
        let n = |s: &str| format!("model.layers.{i}.{s}");
        let attention = if *kind != Kind::Mamba {
            let (q, kv) = (hy.heads * hy.head_dim, hy.kv_heads * hy.head_dim);
            Some(Box::new(Attention {
                q: sized(p, &n("self_attn.q_proj.weight"), q, dim, opts).await?,
                k: sized(p, &n("self_attn.k_proj.weight"), kv, dim, opts).await?,
                v: sized(p, &n("self_attn.v_proj.weight"), kv, dim, opts).await?,
                o: sized(p, &n("self_attn.o_proj.weight"), dim, q, opts).await?,
            }))
        } else {
            None
        };
        let mamba1 = if *kind != Kind::Attention && hy.jamba.is_some() {
            let l = load_mamba1(p, cfg, opts, &n("mamba."), Vec::new(), true).await?;
            Some(Box::new(l))
        } else {
            None
        };
        let mamba = if let (Some(v2), true) = (cfg.v2, *kind != Kind::Attention) {
            let l = load_mamba2(p, cfg, v2, opts, &n("mamba."), Vec::new()).await?;
            Some(Box::new(l))
        } else {
            None
        };
        let (mut router, mut experts) = (None, Vec::new());
        let sparse = hy.jamba.as_ref().is_some_and(|j| j[i]);
        if let (Some((count, _, ff)), true) = (hy.moe, sparse) {
            router = Some(sized(p, &n("feed_forward.router.weight"), count, dim, &exact).await?);
            for e in 0..count {
                let n = |s: &str| n(&format!("feed_forward.experts.{e}.{s}_proj.weight"));
                experts.push(GatedFfn {
                    gate: Some(sized(p, &n("gate"), ff, dim, opts).await?),
                    up: sized(p, &n("up"), ff, dim, opts).await?,
                    down: sized(p, &n("down"), dim, ff, opts).await?,
                });
            }
        } else if let (Some((count, _, ff)), None) = (hy.moe, &hy.jamba) {
            let r = n("block_sparse_moe.router.layer.weight");
            router = Some(sized(p, &r, count, dim, &exact).await?);
            let (up, down) = (
                n("block_sparse_moe.input_linear.weight"),
                n("block_sparse_moe.output_linear.weight"),
            );
            for e in 0..count {
                let ((ue, ub), (de, db)) = futures::future::try_join(
                    read_expert_slice(p, &up, e, count, Scheme::Hf),
                    read_expert_slice(p, &down, e, count, Scheme::Hf),
                )
                .await?;
                let x = GatedFfn {
                    gate: None,
                    up: matrix(&up, &ue, &ub, Scheme::Hf, opts.quantize, true)?,
                    down: matrix(&down, &de, &db, Scheme::Hf, opts.quantize, true)?,
                };
                if (x.up.rows(), x.up.cols(), x.down.rows(), x.down.cols())
                    != (2 * ff, dim, dim, ff)
                {
                    return Err(bad(
                        &up,
                        "the expert's shape does not fit the configuration",
                    ));
                }
                experts.push(x);
            }
        }
        let ff = hy.shared_ff;
        let (second, shared) = if hy.granite {
            let g = GatedFfn {
                gate: None,
                up: sized(p, &n("shared_mlp.input_linear.weight"), 2 * ff, dim, opts).await?,
                down: sized(p, &n("shared_mlp.output_linear.weight"), dim, ff, opts).await?,
            };
            ("post_attention_layernorm.weight", Some(g))
        } else if sparse {
            ("pre_ff_layernorm.weight", None)
        } else {
            let gate = sized(p, &n("feed_forward.gate_proj.weight"), ff, dim, opts).await?;
            let g = GatedFfn {
                gate: Some(gate),
                up: sized(p, &n("feed_forward.up_proj.weight"), ff, dim, opts).await?,
                down: sized(p, &n("feed_forward.down_proj.weight"), dim, ff, opts).await?,
            };
            ("pre_ff_layernorm.weight", Some(g))
        };
        blocks.push(HybridBlock {
            norm: sized_vec(p, &n("input_layernorm.weight"), dim).await?,
            mamba,
            mamba1,
            attention,
            ffn_norm: sized_vec(p, &n(second), dim).await?,
            shared,
            router,
            experts,
        });
    }
    let head = if p.manifest().tensor("lm_head.weight").is_some() {
        Some(sized(p, "lm_head.weight", cfg.vocab, dim, &exact).await?)
    } else if cfg.tie_embeddings {
        None
    } else {
        return Err(Error::MissingTensor("lm_head.weight".into()));
    };
    Ok(crate::mamba::MambaModel {
        cfg: cfg.clone(),
        embed: sized(p, "model.embed_tokens.weight", cfg.vocab, dim, &exact).await?,
        layers: Vec::new(),
        layers2: Vec::new(),
        blocks,
        norm_f: sized_vec(
            p,
            if hy.granite {
                "model.norm.weight"
            } else {
                "model.final_layernorm.weight"
            },
            dim,
        )
        .await?,
        head,
        threads: opts.threads,
    })
}

/// Whether the checkpoint carries a multi-token-prediction head (`model.mtp_layers.0.*`, as MiMo ships).
pub fn has_mtp(p: &WeightProvider) -> bool {
    p.manifest()
        .tensor("model.mtp_layers.0.input_proj.weight")
        .is_some()
}

/// Loads the checkpoint's MTP head (lever 91). Returns `None` when the checkpoint has none. Hostile or mis-shaped
/// tensors are refused with the tensor's name.
pub async fn load_mtp(
    p: &WeightProvider,
    cfg: &Config,
    opts: &LoadOptions,
) -> Result<Option<crate::mtp::MtpHead>> {
    if !has_mtp(p) {
        return Ok(None);
    }
    let scheme = detect_scheme(p.manifest())
        .ok_or_else(|| Error::Config("no Llama-style tensor names found".into()))?;
    let dim = cfg.dim;
    let name = |s: &str| format!("model.mtp_layers.0.{s}");
    let vec_of = |s: &'static str| {
        let full = name(s);
        async move {
            let (e, b) = read(p, &full).await?;
            vector(&full, &e, &b, dim)
        }
    };
    let (token_norm, hidden_norm, final_norm) = (
        vec_of("token_layernorm.weight").await?,
        vec_of("hidden_layernorm.weight").await?,
        vec_of("final_layernorm.weight").await?,
    );
    let full = name("input_proj.weight");
    let (e, b) = read(p, &full).await?;
    let proj = matrix(&full, &e, &b, scheme, opts.quantize, true)?;
    if (proj.rows(), proj.cols()) != (dim, 2 * dim) {
        return Err(bad(
            &full,
            format!(
                "is {}×{}, expected {dim}×{}",
                proj.rows(),
                proj.cols(),
                2 * dim
            ),
        ));
    }
    let mut one = cfg.clone();
    one.layers = 1;
    one.arch.moe = None;
    let layer = load_layer_at(
        p,
        &one,
        scheme,
        opts.quantize,
        0,
        Some("model.mtp_layers"),
        true,
        None,
        None,
    )
    .await?;
    Ok(Some(crate::mtp::MtpHead::new(
        cfg,
        token_norm,
        hidden_norm,
        proj,
        Arc::new(layer),
        final_norm,
        opts.threads,
    )?))
}

/// Whether the file is an EAGLE-1 draft head (`fc.weight`, `fc.bias`, `layers.0.*`; see `scripts/convert_eagle.py`).
pub fn has_eagle(p: &WeightProvider) -> bool {
    let m = p.manifest();
    m.tensor("fc.weight").is_some()
        && m.tensor("fc.bias").is_some()
        && m.tensor("layers.0.self_attn.q_proj.weight").is_some()
}

/// Loads an EAGLE-1 draft head for the main model `cfg`, from its own file (`p`).
pub async fn load_eagle(
    p: &WeightProvider,
    cfg: &Config,
    opts: &LoadOptions,
) -> Result<crate::mtp::MtpHead> {
    if !has_eagle(p) {
        return Err(Error::MissingTensor(
            "fc.weight / fc.bias / layers.0.* (an EAGLE draft head)".into(),
        ));
    }
    let dim = cfg.dim;
    let (e, b) = read(p, "fc.bias").await?;
    let bias = vector("fc.bias", &e, &b, dim)?;
    let (e, b) = read(p, "fc.weight").await?;
    let fc = matrix("fc.weight", &e, &b, Scheme::Hf, opts.quantize, true)?;
    if (fc.rows(), fc.cols()) != (dim, 2 * dim) {
        return Err(bad(
            "fc.weight",
            format!("is {}×{}, expected {dim}×{}", fc.rows(), fc.cols(), 2 * dim),
        ));
    }
    let mut one = cfg.clone();
    one.layers = 1;
    one.arch.moe = None;
    let layer = load_layer_at(
        p,
        &one,
        Scheme::Hf,
        opts.quantize,
        0,
        Some("layers"),
        false,
        None,
        None,
    )
    .await?;
    crate::mtp::MtpHead::eagle(cfg, fc, bias, Arc::new(layer), opts.threads)
}

/// Whether the file is a DFlash drafter (`fc.weight`, `hidden_norm.weight`, `layers.*` plus a `config.json`).
pub fn has_dflash(p: &WeightProvider) -> bool {
    let m = p.manifest();
    m.tensor("fc.weight").is_some()
        && m.tensor("hidden_norm.weight").is_some()
        && m.tensor("norm.weight").is_some()
        && m.files.iter().any(|f| f.path == "config.json")
}

/// Loads a DFlash block-diffusion drafter (lever 92) for the target model `cfg`.
pub async fn load_dflash(
    p: &WeightProvider,
    cfg: &Config,
    opts: &LoadOptions,
) -> Result<crate::dflash::DFlashDraft> {
    if !has_dflash(p) {
        return Err(Error::MissingTensor(
            "fc.weight / hidden_norm.weight / norm.weight / config.json (a DFlash drafter)".into(),
        ));
    }
    let f = p
        .manifest()
        .files
        .iter()
        .find(|f| f.path == "config.json")
        .expect("checked");
    if f.size > 1 << 20 {
        return Err(Error::Config("config.json is implausibly large".into()));
    }
    let text = String::from_utf8_lossy(
        &p.read_range(&f.path, 0, f.size, ReadOptions::default())
            .await?
            .to_bytes(),
    )
    .into_owned();
    let d = crate::dflash::DFlashConfig::from_hf_json(&text)?;
    let mut dcfg = Config::from_hf_json(&text)?;
    dcfg.tie_embeddings = true;
    if dcfg.layers == 0 || dcfg.layers > 64 {
        return Err(Error::Config(format!(
            "a drafter of {} layers is not plausible",
            dcfg.layers
        )));
    }
    let dim = cfg.dim;
    let (e, b) = read(p, "fc.weight").await?;
    let fc = matrix("fc.weight", &e, &b, Scheme::Hf, opts.quantize, true)?;
    let (e, b) = read(p, "hidden_norm.weight").await?;
    let hidden_norm = vector("hidden_norm.weight", &e, &b, dim)?;
    let (e, b) = read(p, "norm.weight").await?;
    let norm = vector("norm.weight", &e, &b, dim)?;
    let mut layers = Vec::with_capacity(dcfg.layers);
    for i in 0..dcfg.layers {
        layers.push(Arc::new(
            load_layer_at(
                p,
                &dcfg,
                Scheme::Hf,
                opts.quantize,
                i,
                Some("layers"),
                true,
                None,
                None,
            )
            .await?,
        ));
    }
    crate::dflash::DFlashDraft::new(cfg, dcfg, layers, fc, hidden_norm, norm, &d, opts.threads)
}
