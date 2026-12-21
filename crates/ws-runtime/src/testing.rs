//! Synthetic Llama-style weights for tests and examples.

use crate::loader::Scheme;
use crate::matrix::Matrix;
use crate::model::{Layer, Model};
use crate::Config;
use ws_core::format::testing::{StTensor, safetensors};
use ws_quant::formats::Format;

pub struct TensorSet {
    pub cfg: Config,
    pub scheme: Scheme,
    /// (name, shape in the scheme's own order, values)
    pub tensors: Vec<(String, Vec<u64>, Vec<f32>)>,
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

pub fn tiny_config() -> Config {
    Config { arch: Default::default(), vocab: 96, dim: 64, layers: 3, heads: 4, kv_heads: 2, head_dim: 16, ffn: 128, norm_eps: 1e-5, rope_theta: 10_000.0, max_seq: 256, rope_interleaved: false, tie_embeddings: false }
}

pub fn random_tensors(cfg: &Config, seed: u64, scheme: Scheme) -> TensorSet {
    let mut r = Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let n = scheme.names();
    let mut t: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    fn mat(t: &mut Vec<(String, Vec<u64>, Vec<f32>)>, scheme: Scheme, name: String, rows: usize, cols: usize, scale: f32, r: &mut Lcg) {
        let shape = if scheme == Scheme::Hf { vec![rows as u64, cols as u64] } else { vec![cols as u64, rows as u64] };
        t.push((name, shape, (0..rows * cols).map(|_| r.next() * scale).collect()));
    }
    let norm = |len: usize, r: &mut Lcg| (0..len).map(|_| 1.0 + 0.1 * r.next()).collect::<Vec<f32>>();
    mat(&mut t, scheme, n.embed.into(), cfg.vocab, cfg.dim, 0.5, &mut r);
    for i in 0..cfg.layers {
        t.push((n.layer(i, n.attn_norm), vec![cfg.dim as u64], norm(cfg.dim, &mut r)));
        mat(&mut t, scheme, n.layer(i, n.q), cfg.q_dim(), cfg.dim, 0.35, &mut r);
        mat(&mut t, scheme, n.layer(i, n.k), cfg.kv_dim(), cfg.dim, 0.35, &mut r);
        mat(&mut t, scheme, n.layer(i, n.v), cfg.kv_dim(), cfg.dim, 0.35, &mut r);
        mat(&mut t, scheme, n.layer(i, n.o), cfg.dim, cfg.q_dim(), 0.35, &mut r);
        let ffn_norm = if cfg.arch.post_norms { n.pre_ffn_alt } else { n.ffn_norm };
        t.push((n.layer(i, ffn_norm), vec![cfg.dim as u64], norm(cfg.dim, &mut r)));
        if cfg.arch.post_norms {
            t.push((n.layer(i, n.post_attn), vec![cfg.dim as u64], norm(cfg.dim, &mut r)));
            t.push((n.layer(i, n.post_ffn), vec![cfg.dim as u64], norm(cfg.dim, &mut r)));
        }
        if cfg.arch.gated_attention {
            mat(&mut t, scheme, n.layer(i, n.attn_gate), cfg.q_dim(), cfg.dim, 0.3, &mut r);
        }
        if cfg.arch.qk_norm {
            t.push((n.layer(i, n.q_norm), vec![cfg.head_dim as u64], norm(cfg.head_dim, &mut r)));
            t.push((n.layer(i, n.k_norm), vec![cfg.head_dim as u64], norm(cfg.head_dim, &mut r)));
        }
        mat(&mut t, scheme, n.layer(i, n.gate), cfg.ffn, cfg.dim, 0.3, &mut r);
        mat(&mut t, scheme, n.layer(i, n.up), cfg.ffn, cfg.dim, 0.3, &mut r);
        mat(&mut t, scheme, n.layer(i, n.down), cfg.dim, cfg.ffn, 0.3, &mut r);
    }
    t.push((n.final_norm.into(), vec![cfg.dim as u64], norm(cfg.dim, &mut r)));
    if !cfg.tie_embeddings {
        mat(&mut t, scheme, n.output.into(), cfg.vocab, cfg.dim, 0.5, &mut r);
    }
    TensorSet { cfg: cfg.clone(), scheme, tensors: t }
}

impl TensorSet {
    pub fn get(&self, name: &str) -> &[f32] {
        &self.tensors.iter().find(|t| t.0 == name).unwrap_or_else(|| panic!("no tensor {name}")).2
    }

    /// The same tensors after a round trip through `dtype` ("F16" or "BF16"), i.e. what a loader sees.
    pub fn rounded_through(&self, dtype: &str) -> TensorSet {
        let r = |x: f32| if dtype == "BF16" { half::bf16::from_f32(x).to_f32() } else { half::f16::from_f32(x).to_f32() };
        TensorSet { cfg: self.cfg.clone(), scheme: self.scheme, tensors: self.tensors.iter().map(|(n, s, v)| (n.clone(), s.clone(), v.iter().map(|x| r(*x)).collect())).collect() }
    }

    fn maybe(&self, name: &str) -> Option<Vec<f32>> {
        self.tensors.iter().find(|t| t.0 == name).map(|t| t.2.clone())
    }

    /// Builds the model directly, bypassing the provider.
    pub fn model(&self, quantize: Option<Format>, threads: usize) -> Model {
        let (c, n) = (&self.cfg, self.scheme.names());
        let m = |name: &str, rows, cols, q: bool| match (quantize, q) {
            (Some(f), true) => Matrix::quantized(rows, cols, self.get(name), f),
            _ => Matrix::from_f32(rows, cols, self.get(name).to_vec()),
        };
        let layers = (0..c.layers)
            .map(|i| Layer {
                attn_norm: self.get(&n.layer(i, n.attn_norm)).to_vec(),
                wq: m(&n.layer(i, n.q), c.q_dim(), c.dim, true),
                wk: m(&n.layer(i, n.k), c.kv_dim(), c.dim, true),
                wv: m(&n.layer(i, n.v), c.kv_dim(), c.dim, true),
                wo: m(&n.layer(i, n.o), c.dim, c.q_dim(), true),
                ffn_norm: self.get(&n.layer(i, if c.arch.post_norms { n.pre_ffn_alt } else { n.ffn_norm })).to_vec(),
                post_attn_norm: c.arch.post_norms.then(|| self.get(&n.layer(i, n.post_attn)).to_vec()),
                post_ffn_norm: c.arch.post_norms.then(|| self.get(&n.layer(i, n.post_ffn)).to_vec()),
                attn_gate: c.arch.gated_attention.then(|| m(&n.layer(i, n.attn_gate), c.q_dim(), c.dim, true)),
                bq: self.maybe(&n.layer(i, n.bq)),
                bk: self.maybe(&n.layer(i, n.bk)),
                bv: self.maybe(&n.layer(i, n.bv)),
                q_norm: c.arch.qk_norm.then(|| self.get(&n.layer(i, n.q_norm)).to_vec()),
                k_norm: c.arch.qk_norm.then(|| self.get(&n.layer(i, n.k_norm)).to_vec()),
                gate: m(&n.layer(i, n.gate), c.ffn, c.dim, true),
                up: m(&n.layer(i, n.up), c.ffn, c.dim, true),
                down: m(&n.layer(i, n.down), c.dim, c.ffn, true),
            })
            .collect();
        let output = (!c.tie_embeddings).then(|| m(n.output, c.vocab, c.dim, false));
        Model::new(c.clone(), m(n.embed, c.vocab, c.dim, false), layers, self.get(n.final_norm).to_vec(), output, threads).expect("synthetic model is consistent")
    }

    /// A safetensors file holding every tensor (`dtype` "F32", "F16" or "BF16").
    pub fn safetensors(&self, dtype: &str) -> Vec<u8> {
        let tensors: Vec<StTensor<'_>> = self
            .tensors
            .iter()
            .map(|(name, shape, v)| StTensor {
                name,
                dtype,
                shape: shape.clone(),
                data: match dtype {
                    "F16" => v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect(),
                    "BF16" => v.iter().flat_map(|x| half::bf16::from_f32(*x).to_le_bytes()).collect(),
                    _ => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                },
            })
            .collect();
        safetensors(&tensors, &[])
    }
}
