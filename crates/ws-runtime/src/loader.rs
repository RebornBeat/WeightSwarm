//! Building a [`Model`] from tensors served by a [`WeightProvider`].

use crate::matrix::Matrix;
use crate::model::{Layer, Model};
use crate::{Config, Error, Result};
use ws_core::manifest::{Manifest, TensorEntry};
use ws_provider::{ReadOptions, WeightProvider};
use ws_quant::convert::decode_float;
use ws_quant::formats::Format;

/// How tensors are named, which also decides the RoPE layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// Hugging Face (`model.layers.N.self_attn.q_proj.weight`).
    Hf,
    /// GGUF / ggml (`blk.N.attn_q.weight`).
    Gguf,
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
}

impl Names {
    pub fn layer(&self, i: usize, suffix: &str) -> String {
        format!("{}.{}.{}", self.prefix, i, suffix)
    }
}

impl Scheme {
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
            },
        }
    }
}

pub fn detect_scheme(m: &Manifest) -> Option<Scheme> {
    if m.tensor(Scheme::Hf.names().embed).is_some() {
        Some(Scheme::Hf)
    } else if m.tensor(Scheme::Gguf.names().embed).is_some() {
        Some(Scheme::Gguf)
    } else {
        None
    }
}

/// `(rows, cols)` of a 2-D tensor. GGUF lists the fastest dimension first.
pub fn shape_2d(t: &TensorEntry, scheme: Scheme) -> Result<(usize, usize)> {
    match (t.shape.as_slice(), scheme) {
        ([r, c], Scheme::Hf) => Ok((*r as usize, *c as usize)),
        ([c, r], Scheme::Gguf) => Ok((*r as usize, *c as usize)),
        _ => Err(Error::BadTensor { name: t.name.clone(), why: format!("expected a 2-D tensor, found shape {:?}", t.shape) }),
    }
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// Re-quantize float layer matrices to this format while loading.
    pub quantize: Option<Format>,
    pub threads: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { quantize: None, threads: std::thread::available_parallelism().map_or(1, |n| n.get()) }
    }
}

fn bad(name: &str, why: impl Into<String>) -> Error {
    Error::BadTensor { name: name.into(), why: why.into() }
}

async fn read(p: &WeightProvider, name: &str) -> Result<(TensorEntry, bytes::Bytes)> {
    if p.manifest().tensor(name).is_none() {
        return Err(Error::MissingTensor(name.into()));
    }
    let v = p.read_tensor(name, ReadOptions::default()).await?;
    Ok((v.info, v.data.to_bytes()))
}

fn vector(name: &str, e: &TensorEntry, b: &[u8], len: usize) -> Result<Vec<f32>> {
    let v = decode_float(&e.dtype, b).ok_or_else(|| bad(name, format!("unsupported dtype {} for a vector", e.dtype)))?;
    if v.len() != len {
        return Err(bad(name, format!("has {} values, expected {len}", v.len())));
    }
    Ok(v)
}

fn matrix(name: &str, e: &TensorEntry, b: &[u8], scheme: Scheme, quantize: Option<Format>, requantize: bool) -> Result<Matrix> {
    let (rows, cols) = shape_2d(e, scheme)?;
    if let Some(kf) = ws_quant::kquants::KFormat::parse(&e.dtype) {
        return ws_quant::kquants::KMatrix::from_bytes(kf, rows, cols, b.to_vec()).map(Matrix::K).ok_or_else(|| bad(name, format!("{} tensors need a width that is a multiple of 256 and a matching byte count", kf.name())));
    }
    if let Some(fmt) = Format::parse(&e.dtype).filter(|f| !matches!(f, Format::F32 | Format::F16)) {
        return ws_quant::QuantMatrix::from_bytes(fmt, rows, cols, b.to_vec()).map(Matrix::Quant).ok_or_else(|| bad(name, "byte length does not match its quantized shape"));
    }
    let f = decode_float(&e.dtype, b).ok_or_else(|| bad(name, format!("unsupported dtype {}", e.dtype)))?;
    if f.len() != rows * cols {
        return Err(bad(name, format!("has {} values, shape implies {}", f.len(), rows * cols)));
    }
    Ok(match (quantize, requantize) {
        (Some(fmt), true) => Matrix::quantized(rows, cols, &f, fmt),
        _ => Matrix::from_f32(rows, cols, f),
    })
}

/// Loads every tensor a Llama-family model needs and assembles it.
pub async fn load_model(p: &WeightProvider, cfg: &Config, opts: &LoadOptions) -> Result<Model> {
    let scheme = detect_scheme(p.manifest()).ok_or_else(|| Error::Config("no Llama-style tensor names found".into()))?;
    let n = scheme.names();
    let q = opts.quantize;

    let (e, b) = read(p, n.embed).await?;
    let embed = matrix(n.embed, &e, &b, scheme, q, false)?;
    let (e, b) = read(p, n.final_norm).await?;
    let final_norm = vector(n.final_norm, &e, &b, cfg.dim)?;
    let output = if p.manifest().tensor(n.output).is_some() {
        let (e, b) = read(p, n.output).await?;
        Some(matrix(n.output, &e, &b, scheme, q, false)?)
    } else if cfg.tie_embeddings {
        None
    } else {
        return Err(Error::MissingTensor(n.output.into()));
    };

    let mut layers = Vec::with_capacity(cfg.layers);
    let a = &cfg.arch;
    for i in 0..cfg.layers {
        let ffn_norm = if a.post_norms { n.pre_ffn_alt } else { n.ffn_norm };
        let names = [n.attn_norm, n.q, n.k, n.v, n.o, ffn_norm, n.gate, n.up, n.down].map(|s| n.layer(i, s));
        let extra_names: Vec<String> = [(a.post_norms, n.post_attn), (a.post_norms, n.post_ffn), (a.qk_norm, n.q_norm), (a.qk_norm, n.k_norm)].iter().filter(|(on, _)| *on).map(|(_, s)| n.layer(i, s)).collect();
        let (got, extra) = futures::future::try_join(futures::future::try_join_all(names.iter().map(|nm| read(p, nm))), futures::future::try_join_all(extra_names.iter().map(|nm| read(p, nm)))).await?;
        let mat = |k: usize| matrix(&names[k], &got[k].0, &got[k].1, scheme, q, true);
        let mut extra = extra.into_iter().zip(&extra_names);
        let mut next_norm = |on: bool, len: usize| -> Result<Option<Vec<f32>>> {
            if !on {
                return Ok(None);
            }
            let ((e, b), name) = extra.next().expect("one fetched tensor per enabled norm");
            Ok(Some(vector(name, &e, &b, len)?))
        };
        let (post_attn_norm, post_ffn_norm) = (next_norm(a.post_norms, cfg.dim)?, next_norm(a.post_norms, cfg.dim)?);
        let (q_norm, k_norm) = (next_norm(a.qk_norm, cfg.head_dim)?, next_norm(a.qk_norm, cfg.head_dim)?);
        layers.push(Layer {
            attn_norm: vector(&names[0], &got[0].0, &got[0].1, cfg.dim)?,
            wq: mat(1)?,
            wk: mat(2)?,
            wv: mat(3)?,
            wo: mat(4)?,
            ffn_norm: vector(&names[5], &got[5].0, &got[5].1, cfg.dim)?,
            gate: mat(6)?,
            up: mat(7)?,
            down: mat(8)?,
            post_attn_norm,
            post_ffn_norm,
            q_norm,
            k_norm,
        });
    }
    Model::new(cfg.clone(), embed, layers, final_norm, output, opts.threads)
}

/// Reads the model's own description of itself: GGUF metadata, a stored
/// `config.json`, or (failing both) an inference from tensor shapes.
/// Returns the configuration and, for GGUF files, the embedded tokenizer.
pub async fn discover(p: &WeightProvider, heads: Option<usize>) -> Result<(Config, Option<crate::Tokenizer>)> {
    let m = p.manifest();
    let scheme = detect_scheme(m).ok_or_else(|| Error::Config("no Llama-style tensor names found".into()))?;
    let names = scheme.names();
    let (vocab, _) = m.tensor(names.embed).map(|t| shape_2d(t, scheme)).ok_or_else(|| Error::MissingTensor(names.embed.into()))??;
    // a GGUF file carries everything
    if let Some(f) = m.files.iter().find(|f| f.path.ends_with(".gguf")) {
        let mut want = 4usize << 20;
        loop {
            let len = (f.size as usize).min(want);
            let bytes = p.read_range(&f.path, 0, len as u64, ReadOptions::default()).await?.to_bytes();
            match crate::gguf::parse_header(&bytes) {
                Ok(h) => {
                    let mut cfg = h.config(vocab)?;
                    cfg.tie_embeddings = m.tensor(names.output).is_none();
                    let tok = crate::Tokenizer::from_gguf(&h).ok();
                    return Ok((cfg, tok));
                }
                Err(e) if e.to_string().contains("truncated") && len < f.size as usize && want < (512 << 20) => want *= 4,
                Err(e) => return Err(e),
            }
        }
    }
    if let Some(f) = m.files.iter().find(|f| f.path == "config.json")
        && let Ok(text) = p.read_range(&f.path, 0, f.size, ReadOptions::default()).await.map(|s| String::from_utf8_lossy(&s.to_bytes()).into_owned())
    {
        let mut cfg = Config::from_hf_json(&text)?;
        cfg.rope_interleaved = false;
        cfg.tie_embeddings = m.tensor(names.output).is_none();
        return Ok((cfg, None));
    }
    Ok((Config::infer(m, heads)?, None))
}
