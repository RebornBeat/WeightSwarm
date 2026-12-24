//! Reading the metadata section of a GGUF file: architecture hyper-parameters
//! and the tokenizer tables. (Tensor bytes are served by the provider; the
//! importer already indexes them. Here only the header is parsed.)

use crate::{Config, Error, Result};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

#[derive(Clone, Debug, Default)]
pub struct Header {
    pub metadata: BTreeMap<String, Value>,
}

struct Cur<'a> {
    b: &'a [u8],
    pos: usize,
}

fn bad(m: impl Into<String>) -> Error {
    Error::Config(format!("GGUF: {}", m.into()))
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|e| *e <= self.b.len())
            .ok_or_else(|| bad("header is truncated (more bytes are needed)"))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        if n > 1 << 28 {
            return Err(bad("string is implausibly long"));
        }
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U64(self.take(1)?[0] as u64),
            1 => Value::I64(self.take(1)?[0] as i8 as i64),
            2 => Value::U64(u16::from_le_bytes(self.take(2)?.try_into().expect("2")) as u64),
            3 => Value::I64(i16::from_le_bytes(self.take(2)?.try_into().expect("2")) as i64),
            4 => Value::U64(self.u32()? as u64),
            5 => Value::I64(self.u32()? as i32 as i64),
            6 => Value::F64(f32::from_le_bytes(self.take(4)?.try_into().expect("4")) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 2 {
                    return Err(bad("arrays nested too deeply"));
                }
                let et = self.u32()?;
                let n = self.u64()? as usize;
                if n > 8 << 20 {
                    return Err(bad("array is implausibly long"));
                }
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into().expect("8"))),
            other => return Err(bad(format!("unknown value type {other}"))),
        })
    }
}

/// Parses the key/value section from the start of a GGUF file. Pass at
/// least the whole header; a truncated buffer is reported as such.
pub fn parse_header(bytes: &[u8]) -> Result<Header> {
    let mut c = Cur { b: bytes, pos: 0 };
    if c.take(4)? != b"GGUF" {
        return Err(bad("missing magic"));
    }
    let version = c.u32()?;
    if !(2..=3).contains(&version) {
        return Err(bad(format!("unsupported version {version}")));
    }
    let _tensors = c.u64()?;
    let kvs = c.u64()?;
    if kvs > 1 << 20 {
        return Err(bad("implausible metadata count"));
    }
    let mut metadata = BTreeMap::new();
    for _ in 0..kvs {
        let key = c.string()?;
        let ty = c.u32()?;
        metadata.insert(key, c.value(ty, 0)?);
    }
    Ok(Header { metadata })
}

impl Header {
    pub fn get(&self, k: &str) -> Option<&Value> {
        self.metadata.get(k)
    }
    pub fn u64(&self, k: &str) -> Option<u64> {
        match self.get(k)? {
            Value::U64(v) => Some(*v),
            Value::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn f64(&self, k: &str) -> Option<f64> {
        match self.get(k)? {
            Value::F64(v) => Some(*v),
            Value::U64(v) => Some(*v as f64),
            Value::I64(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn str(&self, k: &str) -> Option<&str> {
        match self.get(k)? {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn bool(&self, k: &str) -> Option<bool> {
        match self.get(k)? {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn strings(&self, k: &str) -> Option<Vec<String>> {
        match self.get(k)? {
            Value::Array(a) => a
                .iter()
                .map(|v| {
                    if let Value::Str(s) = v {
                        Some(s.clone())
                    } else {
                        None
                    }
                })
                .collect(),
            _ => None,
        }
    }
    pub fn floats(&self, k: &str) -> Option<Vec<f32>> {
        match self.get(k)? {
            Value::Array(a) => a
                .iter()
                .map(|v| {
                    if let Value::F64(f) = v {
                        Some(*f as f32)
                    } else {
                        None
                    }
                })
                .collect(),
            _ => None,
        }
    }
    pub fn ints(&self, k: &str) -> Option<Vec<i64>> {
        match self.get(k)? {
            Value::Array(a) => a
                .iter()
                .map(|v| match v {
                    Value::U64(u) => Some(*u as i64),
                    Value::I64(i) => Some(*i),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    pub fn architecture(&self) -> Option<&str> {
        self.str("general.architecture")
    }

    /// Hyper-parameters from the `<arch>.*` keys. Vocabulary size comes from
    /// the embedding tensor, so the caller supplies it.
    pub fn config(&self, vocab: usize) -> Result<Config> {
        let arch_name = self
            .architecture()
            .ok_or_else(|| bad("no general.architecture"))?;
        let key = |s: &str| format!("{arch_name}.{s}");
        let need = |s: &str| {
            self.u64(&key(s))
                .map(|v| v as usize)
                .ok_or_else(|| Error::Config(format!("GGUF lacks '{}'", key(s))))
        };
        let dim = need("embedding_length")?;
        let heads = need("attention.head_count")?;
        let mut arch = crate::config::Arch::default();
        if arch_name.starts_with("gemma") {
            // GGUF conversion bakes the +1 into norm weights, so only the embedding scale remains
            arch.embed_scale = Some((dim as f32).sqrt());
            arch.activation = crate::config::Activation::GeluTanh;
            arch.sliding_window = self
                .u64(&key("attention.sliding_window"))
                .map(|v| v as usize);
            let head_dim_for_scale = self
                .u64(&key("attention.key_length"))
                .map_or(dim / heads.max(1), |v| v as usize);
            arch.attn_scale = Some(1.0 / (head_dim_for_scale as f32).sqrt());
            match arch_name {
                "gemma3" => {
                    arch.post_norms = true;
                    arch.qk_norm = true;
                    arch.local_layers = crate::config::LocalLayers::AllButEvery(6);
                    arch.rope_local_theta = Some(10_000.0);
                }
                "gemma2" => {
                    arch.post_norms = true;
                    arch.attn_softcap = self.f64(&key("attn_logit_softcapping")).map(|x| x as f32);
                    arch.logit_softcap =
                        self.f64(&key("final_logit_softcapping")).map(|x| x as f32);
                }
                _ => arch.sliding_window = None,
            }
        } else if arch_name == "muse-glimmer" {
            // the converter bakes the +1 of the centered norms and the query scale (3.87 in attn_q_norm) into the
            // weights, so every norm is an ordinary weighted one; only the structure is declared here
            arch.embed_norm = true; // idempotent if the converter already normalised the embedding rows
            arch.qk_norm = true;
            arch.gated_attention = true;
            arch.post_norms = true;
            arch.post_norm_eps = Some(1e-8);
            arch.output_multiplier = self.f64(&key("logit_scale")).map(|x| x as f32);
            arch.logit_softcap = self.f64(&key("final_logit_softcapping")).map(|x| x as f32);
            arch.sliding_window = self
                .u64(&key("attention.sliding_window"))
                .map(|v| v as usize);
            if let Some(Value::Array(p)) = self.get(&key("attention.sliding_window_pattern")) {
                let local: Vec<bool> = p
                    .iter()
                    .map(|v| {
                        matches!(v, Value::Bool(true)) || matches!(v, Value::U64(x) if *x != 0)
                    })
                    .collect();
                // RoPE is applied on sliding-window layers only; global layers carry no positional rotation
                arch.rope_layers = Some(local.clone());
                arch.local_layers = crate::config::LocalLayers::List(local);
            }
        } else if matches!(arch_name, "qwen3" | "qwen3moe" | "qwen2moe") {
            arch.qk_norm = arch_name != "qwen2moe";
        } else if arch_name == "granite" {
            // llama.cpp: Granite is Llama with four scalars; `logit_scale` divides the logits
            arch.embed_scale = self.f64(&key("embedding_scale")).map(|x| x as f32);
            arch.residual_scale = self.f64(&key("residual_scale")).map(|x| x as f32);
            arch.attn_scale = self.f64(&key("attention.scale")).map(|x| x as f32);
            arch.output_multiplier = self
                .f64(&key("logit_scale"))
                .filter(|x| *x > 0.0)
                .map(|x| (1.0 / x) as f32);
        } else if !matches!(arch_name, "llama" | "mistral" | "qwen2") {
            return Err(Error::Config(format!(
                "GGUF architecture '{arch_name}' is not supported"
            )));
        }
        // mixture of experts: llama.cpp stores Mixtral as `llama` with an expert count, Qwen MoE under its own name
        if let Some(experts) = self.u64(&key("expert_count")).filter(|n| *n > 0) {
            let layers_n = need("block_count")?;
            let top_k = self.u64(&key("expert_used_count")).ok_or_else(|| {
                Error::Config(format!("GGUF lacks '{}'", key("expert_used_count")))
            })? as usize;
            let expert_ff = self
                .u64(&key("expert_feed_forward_length"))
                .map(|v| v as usize)
                .unwrap_or(need("feed_forward_length")?);
            let dense_lead = self.u64(&key("leading_dense_block_count")).unwrap_or(0) as usize;
            arch.moe = Some(crate::config::Moe {
                alias: Vec::new(),
                experts: experts as usize,
                top_k,
                norm_topk: self
                    .bool(&key("expert_weights_norm"))
                    .unwrap_or(matches!(arch_name, "llama" | "mistral" | "qwen3moe")),
                expert_ff,
                shared_ff: self
                    .u64(&key("expert_shared_feed_forward_length"))
                    .filter(|n| *n > 0)
                    .map(|v| v as usize),
                shared_gated: arch_name == "qwen2moe",
                gate: Default::default(),
                scale: 1.0,
                layout: crate::config::MoeLayout::Gguf,
                layers: (0..layers_n).map(|i| i >= dense_lead).collect(),
            });
        }
        let cfg = Config {
            arch,
            vocab,
            dim,
            layers: need("block_count")?,
            heads,
            kv_heads: self
                .u64(&key("attention.head_count_kv"))
                .map_or(heads, |v| v as usize),
            head_dim: self
                .u64(&key("attention.key_length"))
                .map_or(dim / heads.max(1), |v| v as usize),
            ffn: need("feed_forward_length")?,
            norm_eps: self
                .f64(&key("attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-5) as f32,
            rope_theta: self.f64(&key("rope.freq_base")).unwrap_or(10_000.0) as f32,
            max_seq: self
                .u64(&key("context_length"))
                .map_or(4096, |v| v as usize),
            // llama.cpp rotates adjacent pairs for Llama-family models (whose q/k weights the converter
            // permutes to suit it) and split halves (NEOX style) for Gemma
            rope_interleaved: !(arch_name.starts_with("gemma")
                || arch_name.starts_with("qwen")
                || arch_name == "muse-glimmer"),
            tie_embeddings: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// A minimal GGUF writer for tests: metadata plus F32 / quantized tensors.
#[cfg(any(test, feature = "testing"))]
pub mod writer {
    use super::Value;

    fn s(out: &mut Vec<u8>, v: &str) {
        out.extend_from_slice(&(v.len() as u64).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    }

    fn value(out: &mut Vec<u8>, v: &Value) {
        match v {
            Value::U64(x) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&(*x as u32).to_le_bytes());
            }
            Value::I64(x) => {
                out.extend_from_slice(&5u32.to_le_bytes());
                out.extend_from_slice(&(*x as i32).to_le_bytes());
            }
            Value::F64(x) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&(*x as f32).to_le_bytes());
            }
            Value::Bool(b) => {
                out.extend_from_slice(&7u32.to_le_bytes());
                out.push(*b as u8);
            }
            Value::Str(x) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                s(out, x);
            }
            Value::Array(a) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                let mut inner = Vec::new();
                let first = a.first().cloned().unwrap_or(Value::U64(0));
                value(&mut inner, &first);
                out.extend_from_slice(&inner[..4]); // element type
                out.extend_from_slice(&(a.len() as u64).to_le_bytes());
                for e in a {
                    let mut b = Vec::new();
                    value(&mut b, e);
                    out.extend_from_slice(&b[4..]);
                }
            }
        }
    }

    pub struct T<'a> {
        pub name: &'a str,
        /// ggml dims, fastest first.
        pub dims: Vec<u64>,
        pub ggml_type: u32,
        pub data: Vec<u8>,
    }

    pub fn write(meta: &[(&str, Value)], tensors: &[T<'_>]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, v) in meta {
            s(&mut out, k);
            value(&mut out, v);
        }
        let mut off = 0u64;
        let mut offsets = Vec::new();
        for t in tensors {
            offsets.push(off);
            off += (t.data.len() as u64).div_ceil(32) * 32;
        }
        for (t, o) in tensors.iter().zip(&offsets) {
            s(&mut out, t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&o.to_le_bytes());
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        for t in tensors {
            out.extend_from_slice(&t.data);
            while !out.len().is_multiple_of(32) {
                out.push(0);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::writer::write;
    use super::*;

    #[test]
    fn metadata_round_trips_including_arrays() {
        let bytes = write(
            &[
                ("general.architecture", Value::Str("llama".into())),
                ("llama.block_count", Value::U64(4)),
                ("llama.embedding_length", Value::U64(64)),
                ("llama.attention.head_count", Value::U64(8)),
                ("llama.attention.head_count_kv", Value::U64(2)),
                ("llama.feed_forward_length", Value::U64(128)),
                ("llama.rope.freq_base", Value::F64(500000.0)),
                ("llama.attention.layer_norm_rms_epsilon", Value::F64(1e-6)),
                ("llama.context_length", Value::U64(2048)),
                (
                    "tokenizer.ggml.tokens",
                    Value::Array(vec![Value::Str("a".into()), Value::Str("b".into())]),
                ),
                (
                    "tokenizer.ggml.scores",
                    Value::Array(vec![Value::F64(-1.5), Value::F64(0.25)]),
                ),
                (
                    "tokenizer.ggml.token_type",
                    Value::Array(vec![Value::I64(1), Value::I64(3)]),
                ),
                ("tokenizer.ggml.add_bos_token", Value::Bool(true)),
            ],
            &[],
        );
        let h = parse_header(&bytes).unwrap();
        assert_eq!(h.architecture(), Some("llama"));
        assert_eq!(h.strings("tokenizer.ggml.tokens").unwrap(), vec!["a", "b"]);
        assert_eq!(h.floats("tokenizer.ggml.scores").unwrap(), vec![-1.5, 0.25]);
        assert_eq!(h.ints("tokenizer.ggml.token_type").unwrap(), vec![1, 3]);
        assert_eq!(h.bool("tokenizer.ggml.add_bos_token"), Some(true));
        let c = h.config(1000).unwrap();
        assert_eq!(
            (
                c.layers, c.dim, c.heads, c.kv_heads, c.head_dim, c.ffn, c.max_seq, c.vocab
            ),
            (4, 64, 8, 2, 8, 128, 2048, 1000)
        );
        assert_eq!(
            (c.rope_theta, c.rope_interleaved),
            (500000.0, true),
            "llama: adjacent pairs"
        );
        assert!((c.norm_eps - 1e-6).abs() < 1e-9);
    }

    #[test]
    fn a_granite_file_carries_its_four_scalars() {
        let h = write(
            &[
                ("general.architecture", Value::Str("granite".into())),
                ("granite.block_count", Value::U64(2)),
                ("granite.embedding_length", Value::U64(64)),
                ("granite.attention.head_count", Value::U64(4)),
                ("granite.feed_forward_length", Value::U64(128)),
                ("granite.embedding_scale", Value::F64(12.0)),
                ("granite.residual_scale", Value::F64(0.22)),
                ("granite.attention.scale", Value::F64(0.0078125)),
                ("granite.logit_scale", Value::F64(8.0)),
            ],
            &[],
        );
        let c = parse_header(&h).unwrap().config(100).unwrap();
        assert_eq!(
            (c.arch.embed_scale, c.arch.attn_scale),
            (Some(12.0), Some(0.0078125))
        );
        assert_eq!(c.arch.output_multiplier, Some(0.125));
        assert!((c.arch.residual_scale.unwrap() - 0.22).abs() < 1e-6);
    }

    #[test]
    fn a_muse_glimmer_header_maps_onto_the_architecture() {
        let pattern: Vec<Value> = (0..8).map(|i| Value::Bool((i + 1) % 4 != 0)).collect();
        let bytes = write(
            &[
                ("general.architecture", Value::Str("muse-glimmer".into())),
                ("muse-glimmer.block_count", Value::U64(8)),
                ("muse-glimmer.embedding_length", Value::U64(6656)),
                ("muse-glimmer.attention.head_count", Value::U64(32)),
                ("muse-glimmer.attention.head_count_kv", Value::U64(2)),
                ("muse-glimmer.attention.key_length", Value::U64(128)),
                ("muse-glimmer.feed_forward_length", Value::U64(19968)),
                ("muse-glimmer.rope.freq_base", Value::F64(500000.0)),
                (
                    "muse-glimmer.attention.layer_norm_rms_epsilon",
                    Value::F64(1e-5),
                ),
                ("muse-glimmer.attention.sliding_window", Value::U64(2048)),
                (
                    "muse-glimmer.attention.sliding_window_pattern",
                    Value::Array(pattern),
                ),
                ("muse-glimmer.final_logit_softcapping", Value::F64(20.0)),
                ("muse-glimmer.logit_scale", Value::F64(0.19611613)),
                ("muse-glimmer.context_length", Value::U64(1048576)),
            ],
            &[],
        );
        let c = parse_header(&bytes).unwrap().config(202048).unwrap();
        let a = &c.arch;
        assert!(
            a.gated_attention
                && a.qk_norm
                && a.post_norms
                && a.embed_norm
                && !a.norm_plus_one
                && !a.final_norm_plain
        );
        assert_eq!(
            (
                c.head_dim,
                c.kv_heads,
                c.rope_interleaved,
                a.sliding_window,
                a.logit_softcap
            ),
            (128, 2, false, Some(2048), Some(20.0))
        );
        assert!(a.is_local(0) && a.is_local(2) && !a.is_local(3) && !a.is_local(7));
        assert!(
            !a.rope_layers.as_ref().unwrap()[3],
            "global layers have no RoPE"
        );
        assert!((a.output_multiplier.unwrap() - 0.196_116_13).abs() < 1e-6);
    }

    #[test]
    fn expert_counts_in_a_header_describe_a_mixture_of_experts() {
        let bytes = write(
            &[
                ("general.architecture", Value::Str("qwen3moe".into())),
                ("qwen3moe.block_count", Value::U64(6)),
                ("qwen3moe.embedding_length", Value::U64(64)),
                ("qwen3moe.attention.head_count", Value::U64(4)),
                ("qwen3moe.attention.head_count_kv", Value::U64(2)),
                ("qwen3moe.attention.key_length", Value::U64(16)),
                ("qwen3moe.feed_forward_length", Value::U64(128)),
                ("qwen3moe.expert_count", Value::U64(8)),
                ("qwen3moe.expert_used_count", Value::U64(2)),
                ("qwen3moe.expert_feed_forward_length", Value::U64(32)),
                ("qwen3moe.leading_dense_block_count", Value::U64(1)),
            ],
            &[],
        );
        let c = parse_header(&bytes).unwrap().config(100).unwrap();
        let m = c.arch.moe.as_ref().unwrap();
        assert_eq!(
            (m.experts, m.top_k, m.expert_ff, m.norm_topk, m.shared_ff),
            (8, 2, 32, true, None)
        );
        assert_eq!(
            m.layers,
            vec![false, true, true, true, true, true],
            "the first block stays dense"
        );
        assert!(c.arch.qk_norm && !c.rope_interleaved);
        let plain = write(
            &[
                ("general.architecture", Value::Str("llama".into())),
                ("llama.block_count", Value::U64(2)),
                ("llama.embedding_length", Value::U64(64)),
                ("llama.attention.head_count", Value::U64(4)),
                ("llama.feed_forward_length", Value::U64(128)),
            ],
            &[],
        );
        assert!(
            parse_header(&plain)
                .unwrap()
                .config(10)
                .unwrap()
                .arch
                .moe
                .is_none()
        );
    }

    #[test]
    fn malformed_headers_are_rejected_without_panicking() {
        assert!(parse_header(b"GGUX").is_err());
        assert!(parse_header(b"").is_err());
        let good = write(&[("general.architecture", Value::Str("llama".into()))], &[]);
        for cut in 0..good.len() {
            let _ = parse_header(&good[..cut]); // every truncation errors cleanly
        }
        assert!(
            parse_header(&good[..30]).is_err(),
            "cut inside the first key"
        );
        let mut huge = good.clone();
        huge[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(parse_header(&huge).is_err(), "absurd metadata count");
        let mut v9 = good;
        v9[4..8].copy_from_slice(&9u32.to_le_bytes());
        assert!(parse_header(&v9).is_err());
        assert!(
            parse_header(&write(&[("x", Value::U64(1))], &[]))
                .unwrap()
                .config(10)
                .is_err(),
            "no architecture"
        );
    }
}
