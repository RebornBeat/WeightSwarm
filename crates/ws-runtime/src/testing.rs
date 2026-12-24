//! Synthetic Llama-style weights for tests and examples.

use crate::Config;
use crate::loader::Scheme;
use crate::matrix::Matrix;
use crate::model::{Layer, Model};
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
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

pub fn tiny_config() -> Config {
    Config {
        arch: Default::default(),
        vocab: 96,
        dim: 64,
        layers: 3,
        heads: 4,
        kv_heads: 2,
        head_dim: 16,
        ffn: 128,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        max_seq: 256,
        rope_interleaved: false,
        tie_embeddings: false,
    }
}

pub fn random_tensors(cfg: &Config, seed: u64, scheme: Scheme) -> TensorSet {
    let mut r = Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let n = scheme.names();
    let mut t: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    fn mat(
        t: &mut Vec<(String, Vec<u64>, Vec<f32>)>,
        scheme: Scheme,
        name: String,
        rows: usize,
        cols: usize,
        scale: f32,
        r: &mut Lcg,
    ) {
        let shape = if scheme != Scheme::Gguf {
            vec![rows as u64, cols as u64]
        } else {
            vec![cols as u64, rows as u64]
        };
        t.push((
            name,
            shape,
            (0..rows * cols).map(|_| r.next() * scale).collect(),
        ));
    }
    let norm =
        |len: usize, r: &mut Lcg| (0..len).map(|_| 1.0 + 0.1 * r.next()).collect::<Vec<f32>>();
    mat(
        &mut t,
        scheme,
        n.embed.into(),
        cfg.vocab,
        cfg.dim,
        0.5,
        &mut r,
    );
    for i in 0..cfg.layers {
        t.push((
            n.layer(i, n.attn_norm),
            vec![cfg.dim as u64],
            norm(cfg.dim, &mut r),
        ));
        mat(
            &mut t,
            scheme,
            n.layer(i, n.q),
            cfg.q_dim(),
            cfg.dim,
            0.35,
            &mut r,
        );
        mat(
            &mut t,
            scheme,
            n.layer(i, n.k),
            cfg.kv_dim(),
            cfg.dim,
            0.35,
            &mut r,
        );
        mat(
            &mut t,
            scheme,
            n.layer(i, n.v),
            cfg.kv_dim(),
            cfg.dim,
            0.35,
            &mut r,
        );
        mat(
            &mut t,
            scheme,
            n.layer(i, n.o),
            cfg.dim,
            cfg.q_dim(),
            0.35,
            &mut r,
        );
        let ffn_norm = if cfg.arch.post_norms {
            n.pre_ffn_alt
        } else {
            n.ffn_norm
        };
        t.push((
            n.layer(i, ffn_norm),
            vec![cfg.dim as u64],
            norm(cfg.dim, &mut r),
        ));
        if cfg.arch.post_norms {
            t.push((
                n.layer(i, n.post_attn),
                vec![cfg.dim as u64],
                norm(cfg.dim, &mut r),
            ));
            t.push((
                n.layer(i, n.post_ffn),
                vec![cfg.dim as u64],
                norm(cfg.dim, &mut r),
            ));
        }
        if cfg.arch.gated_attention {
            mat(
                &mut t,
                scheme,
                n.layer(i, n.attn_gate),
                cfg.q_dim(),
                cfg.dim,
                0.3,
                &mut r,
            );
        }
        if cfg.arch.qk_norm {
            t.push((
                n.layer(i, n.q_norm),
                vec![cfg.head_dim as u64],
                norm(cfg.head_dim, &mut r),
            ));
            t.push((
                n.layer(i, n.k_norm),
                vec![cfg.head_dim as u64],
                norm(cfg.head_dim, &mut r),
            ));
        }
        match cfg
            .arch
            .moe
            .as_ref()
            .filter(|m| m.layers.get(i).copied().unwrap_or(false))
        {
            None => {
                mat(
                    &mut t,
                    scheme,
                    n.layer(i, n.gate),
                    cfg.ffn,
                    cfg.dim,
                    0.3,
                    &mut r,
                );
                mat(
                    &mut t,
                    scheme,
                    n.layer(i, n.up),
                    cfg.ffn,
                    cfg.dim,
                    0.3,
                    &mut r,
                );
                mat(
                    &mut t,
                    scheme,
                    n.layer(i, n.down),
                    cfg.dim,
                    cfg.ffn,
                    0.3,
                    &mut r,
                );
            }
            Some(moe) => {
                let layout = crate::loader::effective_layout(cfg, scheme);
                let (router, per, _, shared, shared_gate) = crate::loader::moe_suffixes(layout);
                mat(
                    &mut t,
                    scheme,
                    n.layer(i, router),
                    moe.experts,
                    cfg.dim,
                    1.2,
                    &mut r,
                );
                let (e, ff, d) = (moe.experts, moe.expert_ff, cfg.dim);
                let mut stacked = |name: String, shape: Vec<u64>, r: &mut Lcg| {
                    let len: u64 = shape.iter().product();
                    t.push((name, shape, (0..len).map(|_| r.next() * 0.3).collect()));
                };
                match layout {
                    crate::config::MoeLayout::Qwen
                    | crate::config::MoeLayout::Mixtral
                    | crate::config::MoeLayout::DeepSeek => {
                        for x in 0..e {
                            for (k, suffix) in per.iter().enumerate() {
                                let (rows, cols) = if k == 2 { (d, ff) } else { (ff, d) };
                                stacked(
                                    n.layer(i, &suffix.replace("{e}", &x.to_string())),
                                    vec![rows as u64, cols as u64],
                                    &mut r,
                                );
                            }
                        }
                    }
                    crate::config::MoeLayout::GraniteFused => {
                        stacked(
                            n.layer(i, per[0]),
                            vec![e as u64, 2 * ff as u64, d as u64],
                            &mut r,
                        );
                        stacked(
                            n.layer(i, per[2]),
                            vec![e as u64, d as u64, ff as u64],
                            &mut r,
                        );
                    }
                    crate::config::MoeLayout::Gguf => {
                        stacked(
                            n.layer(i, per[0]),
                            vec![d as u64, ff as u64, e as u64],
                            &mut r,
                        );
                        stacked(
                            n.layer(i, per[1]),
                            vec![d as u64, ff as u64, e as u64],
                            &mut r,
                        );
                        stacked(
                            n.layer(i, per[2]),
                            vec![ff as u64, d as u64, e as u64],
                            &mut r,
                        );
                    }
                }
                if let Some(w) = moe.shared_ff {
                    for (k, suffix) in shared.iter().enumerate() {
                        let (rows, cols) = if k == 2 { (d, w) } else { (w, d) };
                        mat(&mut t, scheme, n.layer(i, suffix), rows, cols, 0.3, &mut r);
                    }
                    if moe.shared_gated {
                        mat(&mut t, scheme, n.layer(i, shared_gate), 1, d, 0.5, &mut r);
                    }
                }
            }
        }
    }
    t.push((
        n.final_norm.into(),
        vec![cfg.dim as u64],
        norm(cfg.dim, &mut r),
    ));
    if !cfg.tie_embeddings {
        mat(
            &mut t,
            scheme,
            n.output.into(),
            cfg.vocab,
            cfg.dim,
            0.5,
            &mut r,
        );
    }
    TensorSet {
        cfg: cfg.clone(),
        scheme,
        tensors: t,
    }
}

impl TensorSet {
    pub fn get(&self, name: &str) -> &[f32] {
        &self
            .tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("no tensor {name}"))
            .2
    }

    /// The same tensors after a round trip through `dtype` ("F16" or "BF16"), i.e. what a loader sees.
    pub fn rounded_through(&self, dtype: &str) -> TensorSet {
        let r = |x: f32| {
            if dtype == "BF16" {
                half::bf16::from_f32(x).to_f32()
            } else {
                half::f16::from_f32(x).to_f32()
            }
        };
        TensorSet {
            cfg: self.cfg.clone(),
            scheme: self.scheme,
            tensors: self
                .tensors
                .iter()
                .map(|(n, s, v)| (n.clone(), s.clone(), v.iter().map(|x| r(*x)).collect()))
                .collect(),
        }
    }

    fn maybe(&self, name: &str) -> Option<Vec<f32>> {
        self.tensors
            .iter()
            .find(|t| t.0 == name)
            .map(|t| t.2.clone())
    }

    /// The raw values of expert `e` in MoE layer `layer` as `(gate, up, down)`, whatever the stored layout.
    pub fn expert_values(&self, layer: usize, e: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let moe = c.arch.moe.as_ref().expect("a MoE configuration");
        let n = self.scheme.names();
        let layout = crate::loader::effective_layout(c, self.scheme);
        let (_, per, _, _, _) = crate::loader::moe_suffixes(layout);
        let (ff, d) = (moe.expert_ff, c.dim);
        match layout {
            crate::config::MoeLayout::Qwen
            | crate::config::MoeLayout::Mixtral
            | crate::config::MoeLayout::DeepSeek => {
                let g = |k: usize| {
                    self.get(&n.layer(layer, &per[k].replace("{e}", &e.to_string())))
                        .to_vec()
                };
                (g(0), g(1), g(2))
            }
            crate::config::MoeLayout::GraniteFused => {
                let inp = self.get(&n.layer(layer, per[0]));
                let out = self.get(&n.layer(layer, per[2]));
                let base = e * 2 * ff * d;
                (
                    inp[base..base + ff * d].to_vec(),
                    inp[base + ff * d..base + 2 * ff * d].to_vec(),
                    out[e * d * ff..(e + 1) * d * ff].to_vec(),
                )
            }
            crate::config::MoeLayout::Gguf => {
                let s = |k: usize| {
                    self.get(&n.layer(layer, per[k]))[e * ff * d..(e + 1) * ff * d].to_vec()
                };
                (s(0), s(1), s(2))
            }
        }
    }

    /// Builds the model directly, bypassing the provider.
    pub fn model(&self, quantize: Option<Format>, threads: usize) -> Model {
        let (c, n) = (&self.cfg, self.scheme.names());
        let m = |name: &str, rows, cols, q: bool| match (quantize, q) {
            (Some(f), true) => Matrix::quantized(rows, cols, self.get(name), f),
            _ => Matrix::from_f32(rows, cols, self.get(name).to_vec()),
        };
        let mat_from = |v: &[f32], rows: usize, cols: usize| match quantize {
            Some(f) => Matrix::quantized(rows, cols, v, f),
            None => Matrix::from_f32(rows, cols, v.to_vec()),
        };
        let moe_layers: Vec<bool> = (0..c.layers)
            .map(|i| {
                c.arch
                    .moe
                    .as_ref()
                    .is_some_and(|m| m.layers.get(i).copied().unwrap_or(false))
            })
            .collect();
        let resident: Option<std::sync::Arc<crate::model::ResidentExperts>> =
            c.arch.moe.as_ref().map(|moe| {
                std::sync::Arc::new(crate::model::ResidentExperts(
                    (0..c.layers)
                        .map(|i| {
                            if !moe_layers[i] {
                                return Vec::new();
                            }
                            (0..moe.experts)
                                .map(|e| {
                                    let (g, u, dn) = self.expert_values(i, e);
                                    std::sync::Arc::new(crate::model::Expert {
                                        gate: mat_from(&g, moe.expert_ff, c.dim),
                                        up: mat_from(&u, moe.expert_ff, c.dim),
                                        down: mat_from(&dn, c.dim, moe.expert_ff),
                                    })
                                })
                                .collect()
                        })
                        .collect(),
                ))
            });
        let layout_names =
            c.arch.moe.as_ref().map(|_| {
                crate::loader::moe_suffixes(crate::loader::effective_layout(c, self.scheme))
            });
        let layers = (0..c.layers)
            .map(|i| Layer {
                attn_norm: self.get(&n.layer(i, n.attn_norm)).to_vec(),
                wq: m(&n.layer(i, n.q), c.q_dim(), c.dim, true),
                wk: m(&n.layer(i, n.k), c.kv_dim(), c.dim, true),
                wv: m(&n.layer(i, n.v), c.kv_dim(), c.dim, true),
                wo: m(&n.layer(i, n.o), c.dim, c.q_dim(), true),
                attn_norm_bias: None,
                ffn_norm_bias: None,
                q_norm_bias: None,
                k_norm_bias: None,
                bo: None,
                b_up: None,
                b_down: None,
                ffn_norm: self
                    .get(&n.layer(
                        i,
                        if c.arch.post_norms {
                            n.pre_ffn_alt
                        } else {
                            n.ffn_norm
                        },
                    ))
                    .to_vec(),
                post_attn_norm: c
                    .arch
                    .post_norms
                    .then(|| self.get(&n.layer(i, n.post_attn)).to_vec()),
                post_ffn_norm: c
                    .arch
                    .post_norms
                    .then(|| self.get(&n.layer(i, n.post_ffn)).to_vec()),
                sub_norms: None,
                mla: None,
                attn_gate: c
                    .arch
                    .gated_attention
                    .then(|| m(&n.layer(i, n.attn_gate), c.q_dim(), c.dim, true)),
                bq: self.maybe(&n.layer(i, n.bq)),
                bk: self.maybe(&n.layer(i, n.bk)),
                bv: self.maybe(&n.layer(i, n.bv)),
                q_norm: c
                    .arch
                    .qk_norm
                    .then(|| self.get(&n.layer(i, n.q_norm)).to_vec()),
                k_norm: c
                    .arch
                    .qk_norm
                    .then(|| self.get(&n.layer(i, n.k_norm)).to_vec()),
                ffn: if moe_layers[i] {
                    let moe = c.arch.moe.as_ref().expect("checked");
                    let (router, _, _, shared, shared_gate) = layout_names.expect("a MoE layout");
                    crate::model::Ffn::Moe(crate::model::MoeFfn {
                        bias: None,
                        layer: i,
                        router: m(&n.layer(i, router), moe.experts, c.dim, false),
                        experts: resident.clone().expect("experts"),
                        shared: moe.shared_ff.map(|w| crate::model::SharedExpert {
                            expert: crate::model::Expert {
                                gate: m(&n.layer(i, shared[0]), w, c.dim, true),
                                up: m(&n.layer(i, shared[1]), w, c.dim, true),
                                down: m(&n.layer(i, shared[2]), c.dim, w, true),
                            },
                            gate: moe
                                .shared_gated
                                .then(|| m(&n.layer(i, shared_gate), 1, c.dim, false)),
                        }),
                    })
                } else {
                    crate::model::Ffn::Dense {
                        gate: m(&n.layer(i, n.gate), c.ffn, c.dim, true),
                        up: m(&n.layer(i, n.up), c.ffn, c.dim, true),
                        down: m(&n.layer(i, n.down), c.dim, c.ffn, true),
                    }
                },
            })
            .collect();
        let output = (!c.tie_embeddings).then(|| m(n.output, c.vocab, c.dim, false));
        let model = Model::new(
            c.clone(),
            m(n.embed, c.vocab, c.dim, false),
            layers,
            self.get(n.final_norm).to_vec(),
            output,
            threads,
        )
        .expect("synthetic model is consistent");
        match resident {
            Some(r) => model.with_experts(r),
            None => model,
        }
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
                    "F16" => v
                        .iter()
                        .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
                        .collect(),
                    "BF16" => v
                        .iter()
                        .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                        .collect(),
                    _ => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                },
            })
            .collect();
        safetensors(&tensors, &[])
    }
}
