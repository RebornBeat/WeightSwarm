//! Describing a model well enough to predict its cost.

use serde::{Deserialize, Serialize};
use ws_quant::Format;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Backend {
    /// Runtime-agnostic reference path (always available).
    Generic,
    LlamaCpp,
    Vllm,
    Sglang,
    TensorRt,
    Mlx,
    ExLlama,
}

impl Backend {
    /// Fraction of the roofline a mature implementation typically sustains.
    /// These are planning priors, not measurements: measured profiles
    /// replace them as soon as they exist.
    pub fn efficiency(self) -> f64 {
        match self {
            Backend::Generic => 0.40,
            Backend::LlamaCpp => 0.65,
            Backend::ExLlama => 0.75,
            Backend::Mlx => 0.70,
            Backend::Vllm | Backend::Sglang => 0.75,
            Backend::TensorRt => 0.85,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Backend::Generic => "generic",
            Backend::LlamaCpp => "llama.cpp",
            Backend::Vllm => "vllm",
            Backend::Sglang => "sglang",
            Backend::TensorRt => "tensorrt-llm",
            Backend::Mlx => "mlx",
            Backend::ExLlama => "exllama",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Variant {
    pub name: String,
    pub format: Format,
    /// Weight bytes of the whole model in this variant.
    pub bytes: u64,
    /// Quality relative to the full-precision reference (1.0 = identical).
    pub quality: f64,
    pub backends: Vec<Backend>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MoeSpec {
    pub experts: u32,
    pub active_per_token: u32,
    /// Fraction of the weights that live in routed experts.
    pub expert_fraction: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub name: String,
    /// Total parameters.
    pub params: u64,
    pub layers: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub moe: Option<MoeSpec>,
    pub variants: Vec<Variant>,
}

impl ModelSpec {
    /// Parameters used per generated token.
    pub fn active_params(&self) -> u64 {
        match self.moe {
            None => self.params,
            Some(m) => {
                let shared = self.params as f64 * (1.0 - m.expert_fraction);
                let routed = self.params as f64
                    * m.expert_fraction
                    * (m.active_per_token as f64 / m.experts.max(1) as f64);
                (shared + routed) as u64
            }
        }
    }

    /// KV cache bytes per token of context (K and V, all layers).
    pub fn kv_bytes_per_token(&self, kv_bytes_per_elem: f64) -> f64 {
        2.0 * self.layers as f64 * self.kv_heads as f64 * self.head_dim as f64 * kv_bytes_per_elem
    }

    /// Bytes of weights read per decoded token for a variant.
    pub fn bytes_per_token(&self, v: &Variant) -> f64 {
        v.bytes as f64 * self.active_params() as f64 / self.params.max(1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn dense_7b() -> ModelSpec {
        ModelSpec {
            name: "dense-7b".into(),
            params: 7_000_000_000,
            layers: 32,
            kv_heads: 8,
            head_dim: 128,
            moe: None,
            variants: vec![
                Variant {
                    name: "f16".into(),
                    format: Format::F16,
                    bytes: 14_000_000_000,
                    quality: 1.0,
                    backends: vec![Backend::Vllm, Backend::LlamaCpp],
                },
                Variant {
                    name: "q8_0".into(),
                    format: Format::Q8_0,
                    bytes: 7_400_000_000,
                    quality: 0.995,
                    backends: vec![Backend::LlamaCpp],
                },
                Variant {
                    name: "q4_0".into(),
                    format: Format::Q4_0,
                    bytes: 3_950_000_000,
                    quality: 0.95,
                    backends: vec![Backend::LlamaCpp],
                },
            ],
        }
    }

    #[test]
    fn dense_models_read_all_weights_per_token() {
        let m = dense_7b();
        assert_eq!(m.active_params(), m.params);
        assert!((m.bytes_per_token(&m.variants[0]) - 14e9).abs() < 1.0);
    }

    #[test]
    fn moe_reads_only_the_active_fraction() {
        let m = ModelSpec {
            moe: Some(MoeSpec {
                experts: 64,
                active_per_token: 8,
                expert_fraction: 0.9,
            }),
            ..dense_7b()
        };
        // 10% shared + 90% × 8/64 routed = 0.2125 of the weights
        let frac = m.active_params() as f64 / m.params as f64;
        assert!((frac - 0.2125).abs() < 1e-9, "{frac}");
        assert!(m.bytes_per_token(&m.variants[0]) < 0.25 * m.variants[0].bytes as f64);
    }

    #[test]
    fn kv_size_follows_the_architecture() {
        let m = dense_7b();
        // 2 × 32 layers × 8 heads × 128 dim × 2 bytes = 131072 B/token
        assert_eq!(m.kv_bytes_per_token(2.0), 131_072.0);
        assert_eq!(m.kv_bytes_per_token(1.0), 65_536.0);
    }
}
