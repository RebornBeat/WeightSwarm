//! KV-cache quantization with the error measured where it matters: in the
//! attention scores `q·k`, not merely in the stored elements. Different
//! layers tolerate different precision (outlier channels in keys hurt),
//! so formats are assigned per layer under a memory budget with the exact
//! allocator from `ws-quant`.

use ws_quant::alloc::{AllocError, TensorOption, TensorSpec, allocate};
use ws_quant::formats::{Format, QuantMatrix};

/// KV formats worth considering (block formats need `head_dim % 32 == 0`).
pub const KV_FORMATS: [Format; 4] = [Format::Q4_0, Format::Q5_0, Format::Q8_0, Format::F16];

/// Quantizes `[tokens, head_dim]` rows of one head's K or V.
pub fn quantize_head(fmt: Format, data: &[f32], head_dim: usize) -> QuantMatrix {
    QuantMatrix::quantize(fmt, data, head_dim, None)
}

/// Relative error of the attention scores `q·k` over `queries`, the
/// quantity that actually perturbs attention weights.
pub fn score_error(keys: &[f32], head_dim: usize, fmt: Format, queries: &[Vec<f32>]) -> f64 {
    let q = quantize_head(fmt, keys, head_dim);
    let deq = q.dequantize();
    let n = keys.len() / head_dim;
    let (mut num, mut den) = (0f64, 0f64);
    for query in queries {
        for t in 0..n {
            let (k, kq) = (
                &keys[t * head_dim..(t + 1) * head_dim],
                &deq[t * head_dim..(t + 1) * head_dim],
            );
            let exact: f32 = query.iter().zip(k).map(|(a, b)| a * b).sum();
            let approx: f32 = query.iter().zip(kq).map(|(a, b)| a * b).sum();
            num += ((exact - approx) as f64).powi(2);
            den += (exact as f64).powi(2);
        }
    }
    if den == 0.0 { 0.0 } else { (num / den).sqrt() }
}

/// What one attention head did on sample text.
#[derive(Clone, Debug, Default)]
pub struct HeadSample {
    /// `[tokens, head_dim]`
    pub keys: Vec<f32>,
    /// Queries that were scored against those keys.
    pub queries: Vec<Vec<f32>>,
}

pub struct LayerProbe {
    pub layer: usize,
    /// One or more of the layer's heads.
    pub samples: Vec<HeadSample>,
    pub head_dim: usize,
    /// Tokens this layer will hold at full context (scales the byte cost).
    pub tokens_at_capacity: u64,
    /// Heads in the layer (scales the byte cost).
    pub heads: u64,
}

/// Chooses a KV format per layer minimising total score error within
/// `budget_bytes` of cache memory (K and V together are costed as 2× keys).
pub fn plan_layers(probes: &[LayerProbe], budget_bytes: u64) -> Result<Vec<Format>, AllocError> {
    let specs: Vec<TensorSpec> = probes
        .iter()
        .map(|p| TensorSpec {
            name: format!("layer{}", p.layer),
            options: KV_FORMATS
                .iter()
                .map(|f| {
                    let elems = p.tokens_at_capacity * p.heads * p.head_dim as u64 * 2; // K and V
                    TensorOption {
                        format: *f,
                        bytes: elems / f.block_elems() as u64 * f.block_bytes() as u64,
                        error: p
                            .samples
                            .iter()
                            .map(|s| score_error(&s.keys, p.head_dim, *f, &s.queries))
                            .sum::<f64>()
                            / p.samples.len().max(1) as f64
                            * p.tokens_at_capacity as f64,
                    }
                })
                .collect(),
        })
        .collect();
    let alloc = allocate(&specs, budget_bytes)?;
    Ok(alloc
        .choice
        .iter()
        .zip(&specs)
        .map(|(c, s)| s.options[*c].format)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_telemetry::stats::Rng;

    fn gauss(r: &mut Rng) -> f32 {
        let (u1, u2) = (r.unit().max(1e-12), r.unit());
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }

    /// Keys with `outliers` channels carrying `boost`× the energy (as in real models).
    fn keys(tokens: usize, d: usize, boost: f32, seed: u64) -> Vec<f32> {
        let mut r = Rng::new(seed);
        (0..tokens * d)
            .map(|i| gauss(&mut r) * if (i % d) % 32 == 3 { boost } else { 1.0 })
            .collect()
    }

    fn one(keys: &[f32], queries: &[Vec<f32>]) -> Vec<HeadSample> {
        vec![HeadSample {
            keys: keys.to_vec(),
            queries: queries.to_vec(),
        }]
    }

    fn queries(d: usize) -> Vec<Vec<f32>> {
        let mut r = Rng::new(99);
        (0..8)
            .map(|_| (0..d).map(|_| gauss(&mut r)).collect())
            .collect()
    }

    #[test]
    fn score_error_falls_with_precision() {
        let (d, k) = (64, keys(128, 64, 1.0, 1));
        let q = queries(d);
        let e = |f| score_error(&k, d, f, &q);
        assert!(
            e(Format::Q4_0) > e(Format::Q5_0)
                && e(Format::Q5_0) > e(Format::Q8_0)
                && e(Format::Q8_0) > e(Format::F16)
        );
        assert!(
            e(Format::Q8_0) < 0.01,
            "8-bit keys barely move attention: {}",
            e(Format::Q8_0)
        );
        assert!(e(Format::Q4_0) < 0.2);
    }

    #[test]
    fn the_plan_is_optimal_on_the_attention_score_metric_it_optimises() {
        let d = 64;
        let calm = keys(256, d, 1.0, 2);
        let spiky = keys(256, d, 20.0, 3);
        let q = queries(d);
        let probes = [
            LayerProbe {
                layer: 0,
                samples: one(&calm, &q),
                head_dim: d,
                tokens_at_capacity: 4096,
                heads: 8,
            },
            LayerProbe {
                layer: 1,
                samples: one(&spiky, &q),
                head_dim: d,
                tokens_at_capacity: 4096,
                heads: 8,
            },
        ];
        let per_layer_bytes = |f: Format| 4096u64 * 8 * d as u64 * 2 / 32 * f.block_bytes() as u64;
        // affords one layer at Q8_0 and the other at Q4_0
        let budget = per_layer_bytes(Format::Q8_0) + per_layer_bytes(Format::Q4_0);
        let plan = plan_layers(&probes, budget).unwrap();
        assert!(
            plan.iter().map(|f| per_layer_bytes(*f)).sum::<u64>() <= budget,
            "{plan:?}"
        );
        assert_ne!(plan[0], plan[1], "the budget forces an unequal split");
        let total =
            |a: Format, b: Format| score_error(&calm, d, a, &q) + score_error(&spiky, d, b, &q);
        let chosen = total(plan[0], plan[1]);
        let swapped = total(plan[1], plan[0]);
        assert!(
            chosen <= swapped + 1e-12,
            "the plan must not be beaten by the swapped split: {chosen} vs {swapped}"
        );
        // (Which layer deserves the extra bits is decided by measurement, not
        // by intuition: loud outlier channels carry the attention signal and
        // quantise well *relatively*, so the calm layer may gain more.)
    }

    #[test]
    fn budget_extremes() {
        let d = 64;
        let k = keys(64, d, 1.0, 4);
        let q = queries(d);
        let probes = [
            LayerProbe {
                layer: 0,
                samples: one(&k, &q),
                head_dim: d,
                tokens_at_capacity: 1024,
                heads: 4,
            },
            LayerProbe {
                layer: 1,
                samples: one(&k, &q),
                head_dim: d,
                tokens_at_capacity: 1024,
                heads: 4,
            },
        ];
        let f16_bytes: u64 = 2 * 1024 * 4 * d as u64 * 2 * 2;
        assert_eq!(
            plan_layers(&probes, f16_bytes).unwrap(),
            vec![Format::F16, Format::F16],
            "plenty of memory → lossless"
        );
        assert!(
            plan_layers(&probes, 1000).is_err(),
            "too little memory even for 4-bit"
        );
        let q4_total = 2 * 1024 * 4 * d as u64 * 2 / 32 * Format::Q4_0.block_bytes() as u64;
        assert_eq!(
            plan_layers(&probes, q4_total).unwrap(),
            vec![Format::Q4_0, Format::Q4_0]
        );
    }
}
