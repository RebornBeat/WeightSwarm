//! End-to-end checks of the runtime against an independent, deliberately
//! naive reference implementation, plus loading through the real provider.

use std::sync::Arc;
use ws_core::builder::{ImportOptions, import_path};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_quant::formats::Format;
use ws_runtime::engine::ModelLm;
use ws_runtime::loader::{LoadOptions, Scheme, load_model};
use ws_runtime::testing::{TensorSet, random_tensors, tiny_config};
use ws_runtime::{Config, Engine, GenParams, KvCache, KvFormat, Sampler, SamplerConfig, Want};
use ws_spec::draft::{ModelDrafter, NgramDrafter};

/// Full-sequence forward with no cache and no cleverness: every position
/// recomputes attention over all earlier positions from scratch, using plain
/// `Vec<Vec<f32>>` matrices. Returns logits per position. Written against the
/// published architecture descriptions, independently of the optimised code.
fn reference_logits(set: &TensorSet, tokens: &[u32]) -> Vec<Vec<f32>> {
    use ws_runtime::config::{Activation, LocalLayers};
    let c = &set.cfg;
    let a = &c.arch;
    let n = set.scheme.names();
    let mv = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
        (0..rows)
            .map(|r| (0..cols).map(|k| w[r * cols + k] * x[k]).sum())
            .collect()
    };
    let plus = if a.norm_plus_one { 1.0 } else { 0.0 };
    let norm_with = |x: &[f32], w: &[f32], eps: f32, plus: f32| -> Vec<f32> {
        let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        x.iter()
            .zip(w)
            .map(|(v, w)| v / (ms + eps).sqrt() * (w + plus))
            .collect()
    };
    let norm = |x: &[f32], w: &[f32]| norm_with(x, w, c.norm_eps, plus);
    let plain = |x: &[f32]| -> Vec<f32> { norm_with(x, &vec![1.0; x.len()], c.norm_eps, 0.0) };
    let post_eps = a.post_norm_eps.unwrap_or(c.norm_eps);
    let rd = a.rotary_dim.unwrap_or(c.head_dim);
    let lr_factors: Option<Vec<f32>> = a.longrope.as_ref().map(|l| {
        if c.max_seq > l.original_max_position {
            l.long.clone()
        } else {
            l.short.clone()
        }
    });
    let mscale = a.longrope.as_ref().map_or(1.0, |l| l.attention_factor);
    let rope = |v: &mut [f32], heads: usize, pos: usize, theta_base: f32, factor: f32| {
        for h in 0..heads {
            for i in 0..rd / 2 {
                let div = lr_factors.as_ref().map_or(1.0, |f| f[i]);
                let theta =
                    pos as f32 / factor * theta_base.powf(-2.0 * i as f32 / rd as f32) / div;
                let (p, q) = if c.rope_interleaved {
                    (2 * i, 2 * i + 1)
                } else {
                    (i, i + rd / 2)
                };
                let (x0, x1) = (v[h * c.head_dim + p], v[h * c.head_dim + q]);
                v[h * c.head_dim + p] = x0 * theta.cos() - x1 * theta.sin();
                v[h * c.head_dim + q] = x0 * theta.sin() + x1 * theta.cos();
            }
        }
    };
    let gelu = |x: f32| {
        0.5 * x * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
    };
    let mut x: Vec<Vec<f32>> = tokens
        .iter()
        .map(|t| {
            let e: Vec<f32> = set.get(n.embed)[*t as usize * c.dim..(*t as usize + 1) * c.dim]
                .iter()
                .map(|v| v * a.embed_scale.unwrap_or(1.0))
                .collect();
            if a.embed_norm { plain(&e) } else { e }
        })
        .collect();
    for li in 0..c.layers {
        let g = |s: &str| set.get(&n.layer(li, s)).to_vec();
        let moe_layer = a.moe.as_ref().is_some_and(|m| m.layers[li]);
        let (wq, wk, wv, wo) = (g(n.q), g(n.k), g(n.v), g(n.o));
        let (wg, wu, wd) = if moe_layer {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            (g(n.gate), g(n.up), g(n.down))
        };
        let an = g(n.attn_norm);
        let fnw = g(if a.post_norms {
            n.pre_ffn_alt
        } else {
            n.ffn_norm
        });
        let local = match (a.sliding_window, &a.local_layers) {
            (None, _) => false,
            (Some(_), LocalLayers::AllButEvery(k)) => (li + 1) % k != 0,
            (Some(_), LocalLayers::EvenOnly) => li % 2 == 0,
            (Some(_), LocalLayers::All) => true,
            (Some(_), LocalLayers::List(l)) => l[li],
        };
        let use_rope = a.rope_layers.as_ref().is_none_or(|r| r[li]);
        let (base, factor) = if local {
            (a.rope_local_theta.unwrap_or(c.rope_theta), 1.0)
        } else {
            (c.rope_theta, a.rope_linear_factor)
        };
        let (mut qs, mut ks, mut vs) = (Vec::new(), Vec::new(), Vec::new());
        let mut gate_in: Vec<Vec<f32>> = Vec::new();
        for (pos, xi) in x.iter().enumerate() {
            let h = norm(xi, &an);
            let (mut q, mut k, v) = (
                mv(&wq, c.q_dim(), c.dim, &h),
                mv(&wk, c.kv_dim(), c.dim, &h),
                mv(&wv, c.kv_dim(), c.dim, &h),
            );
            let bias = |name: &str, v: &mut Vec<f32>| {
                if let Some(t) = set.tensors.iter().find(|t| t.0 == n.layer(li, name)) {
                    v.iter_mut().zip(&t.2).for_each(|(x, b)| *x += b);
                }
            };
            let mut v = v;
            bias(n.bq, &mut q);
            bias(n.bk, &mut k);
            bias(n.bv, &mut v);
            if a.qk_norm {
                let (qn, kn) = (g(n.q_norm), g(n.k_norm));
                for hh in 0..c.heads {
                    let r = norm(&q[hh * c.head_dim..(hh + 1) * c.head_dim], &qn);
                    q[hh * c.head_dim..(hh + 1) * c.head_dim].copy_from_slice(&r);
                }
                for hh in 0..c.kv_heads {
                    let r = norm(&k[hh * c.head_dim..(hh + 1) * c.head_dim], &kn);
                    k[hh * c.head_dim..(hh + 1) * c.head_dim].copy_from_slice(&r);
                }
            }
            if a.qk_plain_norm {
                for hh in 0..c.heads {
                    let r = plain(&q[hh * c.head_dim..(hh + 1) * c.head_dim]);
                    q[hh * c.head_dim..(hh + 1) * c.head_dim].copy_from_slice(&r);
                }
                for hh in 0..c.kv_heads {
                    let r = plain(&k[hh * c.head_dim..(hh + 1) * c.head_dim]);
                    k[hh * c.head_dim..(hh + 1) * c.head_dim].copy_from_slice(&r);
                }
            }
            if let Some(qs) = a.q_scale {
                q.iter_mut().for_each(|x| *x *= qs);
            }
            if use_rope {
                rope(&mut q, c.heads, pos, base, factor);
                rope(&mut k, c.kv_heads, pos, base, factor);
                q.iter_mut().for_each(|x| *x *= mscale);
                k.iter_mut().for_each(|x| *x *= mscale);
            }
            gate_in.push(h.clone());
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        let scale = a.attn_scale.unwrap_or(1.0 / (c.head_dim as f32).sqrt());
        for pos in 0..x.len() {
            let mut att = vec![0.0f32; c.q_dim()];
            let lo = if local {
                (pos + 1).saturating_sub(a.sliding_window.unwrap())
            } else {
                0
            };
            for h in 0..c.heads {
                let kvh = h / (c.heads / c.kv_heads);
                let mut sc: Vec<f32> = (lo..=pos)
                    .map(|t| {
                        let s = (0..c.head_dim)
                            .map(|d| qs[pos][h * c.head_dim + d] * ks[t][kvh * c.head_dim + d])
                            .sum::<f32>()
                            * scale;
                        a.attn_softcap.map_or(s, |cap| cap * (s / cap).tanh())
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = sc.iter_mut().map(|s| (*s - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for d in 0..c.head_dim {
                    att[h * c.head_dim + d] = (lo..=pos)
                        .map(|t| e[t - lo] / z * vs[t][kvh * c.head_dim + d])
                        .sum();
                }
            }
            if a.gated_attention {
                let gate = mv(&g(n.attn_gate), c.q_dim(), c.dim, &gate_in[pos]);
                att.iter_mut()
                    .zip(&gate)
                    .for_each(|(x, gv)| *x *= 1.0 / (1.0 + (-gv).exp()));
            }
            let mut o = mv(&wo, c.dim, c.q_dim(), &att);
            if a.post_norms {
                o = norm_with(&o, &g(n.post_attn), post_eps, plus);
            }
            for (xa, b) in x[pos].iter_mut().zip(&o) {
                *xa += b * a.residual_scale.unwrap_or(1.0);
            }
            let h = norm(&x[pos], &fnw);
            let swiglu = |wg: &[f32], wu: &[f32], wd: &[f32], ff: usize, h: &[f32]| -> Vec<f32> {
                let (gt, up) = (mv(wg, ff, c.dim, h), mv(wu, ff, c.dim, h));
                let act: Vec<f32> = gt
                    .iter()
                    .zip(&up)
                    .map(|(gv, u)| {
                        (match a.activation {
                            Activation::Silu => gv / (1.0 + (-gv).exp()),
                            Activation::GeluTanh => gelu(*gv),
                            Activation::Gelu => {
                                0.5 * gv * (1.0 + libm::erff(gv / std::f32::consts::SQRT_2))
                            }
                            Activation::Relu => gv.max(0.0),
                            Activation::ReluSquared => gv.max(0.0).powi(2),
                        }) * u
                    })
                    .collect();
                mv(wd, c.dim, ff, &act)
            };
            let mut d = if moe_layer {
                let moe = a.moe.as_ref().unwrap();
                let (router, _, _, shared, shared_gate) = ws_runtime::loader::moe_suffixes(
                    ws_runtime::loader::effective_layout(c, set.scheme),
                );
                let logits = mv(&g(router), moe.experts, c.dim, &h);
                let mx = logits.iter().cloned().fold(f32::MIN, f32::max);
                let ex: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
                let z: f32 = ex.iter().sum();
                let probs: Vec<f32> = ex.iter().map(|v| v / z).collect();
                let mut order: Vec<usize> = (0..moe.experts).collect();
                order.sort_by(|p, q| probs[*q].total_cmp(&probs[*p]).then(p.cmp(q)));
                order.truncate(moe.top_k);
                let norm_sum: f32 = order.iter().map(|e| probs[*e]).sum();
                let mut out = vec![0.0f32; c.dim];
                for e in &order {
                    let w = if moe.norm_topk {
                        probs[*e] / norm_sum
                    } else {
                        probs[*e]
                    };
                    let (eg, eu, ed) = set.expert_values(li, *e);
                    let y = swiglu(&eg, &eu, &ed, moe.expert_ff, &h);
                    out.iter_mut().zip(&y).for_each(|(o, v)| *o += w * v);
                }
                if let Some(wd_) = moe.shared_ff {
                    let y = swiglu(&g(shared[0]), &g(shared[1]), &g(shared[2]), wd_, &h);
                    let s = if moe.shared_gated {
                        1.0 / (1.0 + (-mv(&g(shared_gate), 1, c.dim, &h)[0]).exp())
                    } else {
                        1.0
                    };
                    out.iter_mut().zip(&y).for_each(|(o, v)| *o += s * v);
                }
                out
            } else {
                swiglu(&wg, &wu, &wd, c.ffn, &h)
            };
            if a.post_norms {
                d = norm_with(&d, &g(n.post_ffn), post_eps, plus);
            }
            for (xa, b) in x[pos].iter_mut().zip(&d) {
                *xa += b * a.residual_scale.unwrap_or(1.0);
            }
        }
    }
    let fnorm = set.get(n.final_norm).to_vec();
    let out = if c.tie_embeddings {
        set.get(n.embed).to_vec()
    } else {
        set.get(n.output).to_vec()
    };
    x.iter()
        .map(|xi| {
            let fplus = if a.final_norm_plain { 0.0 } else { plus };
            let mut l = mv(
                &out,
                c.vocab,
                c.dim,
                &norm_with(xi, &fnorm, c.norm_eps, fplus),
            );
            if let Some(m) = a.output_multiplier {
                l.iter_mut().for_each(|x| *x *= m);
            }
            match a.logit_softcap {
                Some(cap) => l.iter().map(|v| cap * (v / cap).tanh()).collect(),
                None => l,
            }
        })
        .collect()
}

fn provider_for(
    store: &ws_store::ObjectStore,
    dir: &std::path::Path,
    name: &str,
) -> WeightProvider {
    let mut sink = ws_store::StoreSink(store);
    let opts = ImportOptions {
        name: name.into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let imp = import_path(dir, &opts, &mut sink).unwrap();
    WeightProvider::new(
        imp.manifest,
        ws_store::local_sources(store).unwrap(),
        Some(store.clone()),
        ProviderConfig::default(),
    )
    .unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn prompt(n: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % vocab as u64) as u32
        })
        .collect()
}

#[test]
fn the_cached_forward_pass_matches_the_naive_reference_for_both_layouts_and_gqa() {
    for (scheme, interleaved, kv_heads) in [
        (Scheme::Hf, false, 2),
        (Scheme::Gguf, true, 2),
        (Scheme::Hf, false, 4),
        (Scheme::Hf, false, 1),
    ] {
        let cfg = Config {
            rope_interleaved: interleaved,
            kv_heads,
            ..tiny_config()
        };
        let set = random_tensors(&cfg, 7, scheme);
        let model = set.model(None, 1);
        let toks = prompt(12, cfg.vocab, 3);
        let mut cache = KvCache::new(&cfg, KvFormat::F32);
        let got = model.forward(&toks, &mut cache, Want::All).unwrap();
        let want = reference_logits(&set, &toks);
        assert_eq!(got.len(), toks.len());
        for (p, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                max_abs_diff(g, w) < 2e-3,
                "{scheme:?} kv_heads={kv_heads} position {p}: {}",
                max_abs_diff(g, w)
            );
        }
    }
}

#[test]
fn incremental_decoding_equals_one_big_pass_and_the_future_never_leaks_into_the_past() {
    let cfg = tiny_config();
    let set = random_tensors(&cfg, 11, Scheme::Hf);
    let m = set.model(None, 2);
    let toks = prompt(10, cfg.vocab, 5);
    let mut whole = KvCache::new(&cfg, KvFormat::F32);
    let all = m.forward(&toks, &mut whole, Want::All).unwrap();
    let mut step = KvCache::new(&cfg, KvFormat::F32);
    for (i, t) in toks.iter().enumerate() {
        let l = m.forward(&[*t], &mut step, Want::Last).unwrap().remove(0);
        assert_eq!(
            l, all[i],
            "token-by-token and batched decoding are bit-identical at {i}"
        );
    }
    // changing a later token cannot change earlier logits
    let mut other = toks.clone();
    other[8] = (other[8] + 1) % cfg.vocab as u32;
    let mut c2 = KvCache::new(&cfg, KvFormat::F32);
    let changed = m.forward(&other, &mut c2, Want::All).unwrap();
    assert_eq!(changed[..8], all[..8]);
    assert_ne!(changed[8], all[8]);
    // rolling back and replaying reproduces the same logits
    whole.truncate(5);
    let replay = m.forward(&toks[5..], &mut whole, Want::All).unwrap();
    assert_eq!(replay, all[5..]);
}

#[test]
fn quantized_weights_and_quantized_kv_stay_close_and_save_memory() {
    let cfg = Config {
        head_dim: 32,
        dim: 128,
        heads: 4,
        kv_heads: 2,
        ffn: 256,
        ..tiny_config()
    };
    let set = random_tensors(&cfg, 21, Scheme::Hf);
    let toks = prompt(16, cfg.vocab, 9);
    let run = |model: &ws_runtime::Model, kv| {
        let mut c = KvCache::new(&cfg, kv);
        let l = model.forward(&toks, &mut c, Want::Last).unwrap().remove(0);
        (l, c.bytes())
    };
    let exact_model = set.model(None, 1);
    let (exact, exact_kv) = run(&exact_model, KvFormat::F32);
    let spread = exact.iter().cloned().fold(f32::MIN, f32::max)
        - exact.iter().cloned().fold(f32::MAX, f32::min);
    // random weights have no structure for quantization to exploit, so the bounds are loose;
    // what must hold is that error grows as precision falls and stays well inside the logit spread
    let mut last = 0.0;
    for (fmt, tol) in [
        (Format::Q8_0, 0.02),
        (Format::Q5_0, 0.3),
        (Format::Q4_0, 0.6),
    ] {
        let q = set.model(Some(fmt), 1);
        assert!(
            q.bytes() < exact_model.bytes(),
            "{fmt:?} must shrink the model"
        );
        let (l, _) = run(&q, KvFormat::F32);
        let rel = max_abs_diff(&l, &exact) / spread;
        assert!(
            rel < tol && rel >= last,
            "{fmt:?}: relative logit error {rel} (previous {last})"
        );
        last = rel;
    }
    let (lq, q8_kv) = run(&exact_model, KvFormat::Q8_0);
    assert!(
        max_abs_diff(&lq, &exact) / spread < 0.03,
        "8-bit KV barely moves the logits: {}",
        max_abs_diff(&lq, &exact) / spread
    );
    assert!(q8_kv * 3 < exact_kv, "{q8_kv} vs {exact_kv}");
    let (l4, q4_kv) = run(&exact_model, KvFormat::Q4_0);
    let (e8, e4) = (max_abs_diff(&lq, &exact), max_abs_diff(&l4, &exact));
    assert!(
        e4 / spread < 0.5,
        "4-bit KV stays well inside the logit spread: {}",
        e4 / spread
    );
    assert!(e4 >= e8, "error grows as KV precision falls ({e4} vs {e8})");
    assert!(
        q4_kv * 5 < exact_kv && q4_kv < q8_kv,
        "{q4_kv} vs {q8_kv} vs {exact_kv}"
    );
    // FP8: one byte per value plus a scale per row, so about 3x smaller than floats on these tiny heads,
    // and E4M3 (3 mantissa bits) is closer to the floats than E5M2 (2)
    // tiled keys hold the same floats; only the order scores are summed in differs, so logits move in the last bits
    let (lt, _) = run(&exact_model, KvFormat::Tiled);
    assert!(
        max_abs_diff(&lt, &exact) / spread < 1e-5,
        "tiled keys: {}",
        max_abs_diff(&lt, &exact) / spread
    );
    let (l43, f43_kv) = run(&exact_model, KvFormat::Fp8E4M3);
    let (l52, f52_kv) = run(&exact_model, KvFormat::Fp8E5M2);
    let (e43, e52) = (max_abs_diff(&l43, &exact), max_abs_diff(&l52, &exact));
    eprintln!(
        "kv errors: q8 {} q4 {} e4m3 {} e5m2 {}",
        max_abs_diff(&lq, &exact) / spread,
        e4 / spread,
        e43 / spread,
        e52 / spread
    );
    assert!(
        e43 / spread < 0.2,
        "E4M3 KV stays well inside the logit spread: {}",
        e43 / spread
    );
    assert!(
        e52 / spread < 0.35,
        "E5M2 KV stays inside the logit spread: {}",
        e52 / spread
    );
    assert!(
        f43_kv * 2 < exact_kv && f43_kv == f52_kv,
        "{f43_kv} vs {f52_kv} vs {exact_kv}"
    );
}

#[test]
fn greedy_speculative_decoding_emits_exactly_the_plain_greedy_tokens() {
    let cfg = tiny_config();
    let set = random_tensors(&cfg, 31, Scheme::Hf);
    let model = Arc::new(set.model(None, 1));
    // a repetitive prompt so the n-gram drafter has something to propose
    let mut p = prompt(6, cfg.vocab, 4);
    let again = p.clone();
    p.extend_from_slice(&again);
    let head = p[..4].to_vec();
    p.extend_from_slice(&head);
    let params = GenParams {
        max_new: 40,
        stop: vec![],
    };
    let mut plain = Engine::new(model.clone(), KvFormat::F32);
    let want = plain
        .generate(&p, &params, &mut Sampler::new(SamplerConfig::greedy()))
        .unwrap();
    assert_eq!(want.len(), 40);

    let mut spec = Engine::new(model.clone(), KvFormat::F32);
    let got = spec
        .generate_speculative(
            &p,
            &params,
            &mut Sampler::new(SamplerConfig::greedy()),
            &mut NgramDrafter::default(),
            4,
        )
        .unwrap();
    assert_eq!(got, want, "exact verification means identical output");
    assert!(
        spec.stats.drafted > 0,
        "the drafter must have proposed something"
    );
    assert!(
        spec.stats.forwards <= plain.stats.forwards,
        "speculation never costs extra passes: {} vs {}",
        spec.stats.forwards,
        plain.stats.forwards
    );

    // a draft *model*: a slightly different network drafting for the target
    let draft_set = random_tensors(&cfg, 31, Scheme::Hf);
    let mut noisy = draft_set;
    for (_, _, v) in noisy.tensors.iter_mut() {
        v.iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x *= 1.0 + 0.02 * ((i % 7) as f32 - 3.0) / 3.0);
    }
    let lm = ModelLm::new(Arc::new(noisy.model(None, 1)), SamplerConfig::greedy());
    let mut drafter = ModelDrafter {
        model: lm,
        label: "noisy-copy".into(),
    };
    let mut spec2 = Engine::new(model.clone(), KvFormat::F32);
    let got2 = spec2
        .generate_speculative(
            &p,
            &params,
            &mut Sampler::new(SamplerConfig::greedy()),
            &mut drafter,
            3,
        )
        .unwrap();
    assert_eq!(got2, want);
    assert!(
        spec2.stats.accepted * 2 > spec2.stats.drafted,
        "a near-identical draft model should be accepted most of the time: {:?}",
        spec2.stats
    );
    assert!(
        spec2.stats.forwards < plain.stats.forwards,
        "and that must save target passes: {:?}",
        spec2.stats
    );
}

#[test]
fn sampled_speculative_decoding_preserves_the_output_distribution() {
    // first-token distribution under plain sampling vs speculative sampling
    let cfg = Config {
        vocab: 24,
        dim: 32,
        layers: 1,
        heads: 2,
        kv_heads: 2,
        head_dim: 16,
        ffn: 48,
        ..tiny_config()
    };
    let set = random_tensors(&cfg, 41, Scheme::Hf);
    let model = Arc::new(set.model(None, 1));
    let p = vec![3, 5, 3, 5, 3];
    let scfg = |seed| SamplerConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed,
    };
    let (mut plain, mut spec) = (vec![0usize; 24], vec![0usize; 24]);
    let params = GenParams {
        max_new: 2,
        stop: vec![],
    };
    let n = 6000;
    for i in 0..n {
        let mut e = Engine::new(model.clone(), KvFormat::F32);
        let t = e
            .generate(&p, &params, &mut Sampler::new(scfg(i as u64 + 1)))
            .unwrap();
        plain[t[1] as usize] += 1;
        let mut e = Engine::new(model.clone(), KvFormat::F32);
        let t = e
            .generate_speculative(
                &p,
                &params,
                &mut Sampler::new(scfg(1_000_000 + i as u64)),
                &mut NgramDrafter::default(),
                3,
            )
            .unwrap();
        spec[t[1] as usize] += 1;
    }
    // compare second-token histograms (the position where a draft can be accepted or rejected)
    let tv: f64 = plain
        .iter()
        .zip(&spec)
        .map(|(a, b)| (*a as f64 - *b as f64).abs() / n as f64)
        .sum::<f64>()
        / 2.0;
    assert!(tv < 0.05, "total-variation distance {tv}");
}

#[test]
fn a_chat_turn_reuses_the_cached_prefix_and_gives_the_same_answer() {
    let cfg = tiny_config();
    let model = Arc::new(random_tensors(&cfg, 51, Scheme::Hf).model(None, 1));
    let params = GenParams {
        max_new: 8,
        stop: vec![],
    };
    let first = prompt(20, cfg.vocab, 6);
    let mut e = Engine::new(model.clone(), KvFormat::F32);
    let a = e
        .generate(&first, &params, &mut Sampler::new(SamplerConfig::greedy()))
        .unwrap();
    // next turn = previous context + the reply + new user tokens
    let mut second = first.clone();
    second.extend(&a);
    second.extend(prompt(5, cfg.vocab, 8));
    let before = e.stats.forwards;
    let b = e
        .generate(&second, &params, &mut Sampler::new(SamplerConfig::greedy()))
        .unwrap();
    assert!(
        e.stats.reused_prefix >= 20 + a.len() - 1,
        "reused {}",
        e.stats.reused_prefix
    );
    let mut fresh = Engine::new(model, KvFormat::F32);
    assert_eq!(
        b,
        fresh
            .generate(&second, &params, &mut Sampler::new(SamplerConfig::greedy()))
            .unwrap(),
        "prefix reuse must not change the answer"
    );
    assert!(e.stats.forwards > before);
}

#[test]
fn stop_tokens_context_limits_and_bad_input_are_handled() {
    let cfg = Config {
        max_seq: 24,
        ..tiny_config()
    };
    let model = Arc::new(random_tensors(&cfg, 61, Scheme::Hf).model(None, 1));
    let mut e = Engine::new(model.clone(), KvFormat::F32);
    let free = e
        .generate(
            &[1, 2, 3],
            &GenParams {
                max_new: 10,
                stop: vec![],
            },
            &mut Sampler::new(SamplerConfig::greedy()),
        )
        .unwrap();
    let stop_at = free[3];
    let first_hit = free.iter().position(|t| *t == stop_at).unwrap();
    let mut e2 = Engine::new(model.clone(), KvFormat::F32);
    let cut = e2
        .generate(
            &[1, 2, 3],
            &GenParams {
                max_new: 10,
                stop: vec![stop_at],
            },
            &mut Sampler::new(SamplerConfig::greedy()),
        )
        .unwrap();
    assert_eq!(
        cut,
        free[..=first_hit],
        "generation ends right after the stop token"
    );
    // the context window bounds generation instead of erroring
    let mut e3 = Engine::new(model.clone(), KvFormat::F32);
    let long = e3
        .generate(
            &[1, 2, 3],
            &GenParams {
                max_new: 1000,
                stop: vec![],
            },
            &mut Sampler::new(SamplerConfig::greedy()),
        )
        .unwrap();
    assert!(long.len() <= 24 - 3 && long.len() >= 19, "{}", long.len());
    assert!(
        e3.generate(
            &[],
            &GenParams {
                max_new: 1,
                stop: vec![]
            },
            &mut Sampler::new(SamplerConfig::greedy())
        )
        .is_err()
    );
    let mut c = KvCache::new(&cfg, KvFormat::F32);
    assert!(
        model.forward(&[9999], &mut c, Want::Last).is_err(),
        "out-of-vocabulary token"
    );
}

#[tokio::test]
async fn a_model_streamed_through_the_provider_runs_identically_to_the_in_memory_one() {
    let cfg = tiny_config();
    let set = random_tensors(&cfg, 71, Scheme::Hf);
    let home = tempfile::tempdir().unwrap();
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let src = home.path().join("model");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("model.safetensors"), set.safetensors("F32")).unwrap();
    let provider = provider_for(&store, &src, "tiny-llama");

    // the config can be inferred from the weights plus the head count
    let inferred = Config::infer(provider.manifest(), Some(cfg.heads)).unwrap();
    assert_eq!(
        (
            inferred.vocab,
            inferred.dim,
            inferred.layers,
            inferred.kv_heads,
            inferred.ffn,
            inferred.head_dim
        ),
        (
            cfg.vocab,
            cfg.dim,
            cfg.layers,
            cfg.kv_heads,
            cfg.ffn,
            cfg.head_dim
        )
    );
    assert!(
        Config::infer(provider.manifest(), None).is_err(),
        "heads cannot be derived from weights"
    );

    let streamed = load_model(
        &provider,
        &inferred,
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 2,
            adapter: None,
        },
    )
    .await
    .unwrap();
    let direct = set.model(None, 1);
    let toks = prompt(9, cfg.vocab, 2);
    let (mut c1, mut c2) = (
        KvCache::new(&cfg, KvFormat::F32),
        KvCache::new(&cfg, KvFormat::F32),
    );
    assert_eq!(
        streamed.forward(&toks, &mut c1, Want::All).unwrap(),
        direct.forward(&toks, &mut c2, Want::All).unwrap()
    );

    // quantize-on-load shrinks it; an F16 file loads and stays close
    let q8 = load_model(
        &provider,
        &inferred,
        &LoadOptions {
            prepack: false,
            quantize: Some(Format::Q8_0),
            threads: 1,
            adapter: None,
        },
    )
    .await
    .unwrap();
    assert!(q8.bytes() < streamed.bytes());
    let mut c3 = KvCache::new(&cfg, KvFormat::F32);
    let lq = q8.forward(&toks, &mut c3, Want::Last).unwrap().remove(0);
    let mut c4 = KvCache::new(&cfg, KvFormat::F32);
    let le = streamed
        .forward(&toks, &mut c4, Want::Last)
        .unwrap()
        .remove(0);
    assert!(max_abs_diff(&lq, &le) < 0.5);
}

#[tokio::test]
async fn gguf_style_tensors_are_recognised_and_missing_ones_reported() {
    let cfg = Config {
        rope_interleaved: true,
        ..tiny_config()
    };
    let set = random_tensors(&cfg, 81, Scheme::Gguf);
    let home = tempfile::tempdir().unwrap();
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let src = home.path().join("m");
    std::fs::create_dir_all(&src).unwrap();
    // a safetensors file that uses ggml tensor *names* and ggml's dimension order
    std::fs::write(src.join("model.safetensors"), set.safetensors("F32")).unwrap();
    let provider = provider_for(&store, &src, "g");
    let inferred = Config::infer(provider.manifest(), Some(cfg.heads)).unwrap();
    assert!(
        inferred.rope_interleaved,
        "ggml naming implies the interleaved rope layout"
    );
    let model = load_model(
        &provider,
        &inferred,
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: None,
        },
    )
    .await
    .unwrap();
    let toks = prompt(6, cfg.vocab, 1);
    let mut c = KvCache::new(&cfg, KvFormat::F32);
    let got = model.forward(&toks, &mut c, Want::All).unwrap();
    let want = reference_logits(&set, &toks);
    assert!(
        got.iter()
            .zip(&want)
            .all(|(g, w)| max_abs_diff(g, w) < 2e-3)
    );

    // a model with a layer removed reports exactly what is missing
    let mut broken = random_tensors(&tiny_config(), 82, Scheme::Hf);
    broken
        .tensors
        .retain(|t| t.0 != "model.layers.1.mlp.up_proj.weight");
    let dir2 = home.path().join("b");
    std::fs::create_dir_all(&dir2).unwrap();
    std::fs::write(dir2.join("model.safetensors"), broken.safetensors("F32")).unwrap();
    let p2 = provider_for(&store, &dir2, "b");
    let c2 = Config {
        layers: 3,
        ..tiny_config()
    };
    let err = load_model(&p2, &c2, &LoadOptions::default())
        .await
        .err()
        .expect("must fail");
    assert!(
        err.to_string()
            .contains("model.layers.1.mlp.up_proj.weight"),
        "{err}"
    );
}

fn gemma_like(kind: &str) -> Config {
    use ws_runtime::config::{Activation, Arch, LocalLayers};
    let base = Config {
        layers: 4,
        head_dim: 16,
        heads: 4,
        kv_heads: 1,
        dim: 48,
        ffn: 96,
        ..tiny_config()
    };
    let arch = match kind {
        "gemma3" => Arch {
            norm_plus_one: true,
            embed_scale: Some((48f32).sqrt()),
            activation: Activation::GeluTanh,
            post_norms: true,
            qk_norm: true,
            attn_scale: Some(1.0 / 20.0f32.sqrt()),
            sliding_window: Some(5),
            local_layers: LocalLayers::AllButEvery(3),
            rope_local_theta: Some(10_000.0),
            rope_linear_factor: 2.0,
            ..Arch::default()
        },
        "gemma2" => Arch {
            norm_plus_one: true,
            embed_scale: Some((48f32).sqrt()),
            activation: Activation::GeluTanh,
            post_norms: true,
            attn_softcap: Some(8.0),
            logit_softcap: Some(6.0),
            sliding_window: Some(4),
            local_layers: LocalLayers::EvenOnly,
            ..Arch::default()
        },
        _ => Arch {
            norm_plus_one: true,
            embed_scale: Some((48f32).sqrt()),
            activation: Activation::GeluTanh,
            ..Arch::default()
        },
    };
    Config {
        arch,
        rope_theta: 1_000_000.0,
        tie_embeddings: true,
        ..base
    }
}

#[test]
fn gemma_family_architectures_match_the_naive_reference() {
    for kind in ["gemma1", "gemma2", "gemma3"] {
        for scheme in [Scheme::Hf, Scheme::Gguf] {
            let cfg = Config {
                rope_interleaved: scheme == Scheme::Gguf,
                ..gemma_like(kind)
            };
            let set = random_tensors(&cfg, 13, scheme);
            let model = set.model(None, 1);
            let toks = prompt(14, cfg.vocab, 17); // longer than every sliding window
            let mut cache = KvCache::new(&cfg, KvFormat::F32);
            let got = model.forward(&toks, &mut cache, Want::All).unwrap();
            let want = reference_logits(&set, &toks);
            for (p, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    max_abs_diff(g, w) < 3e-3,
                    "{kind} {scheme:?} position {p}: {}",
                    max_abs_diff(g, w)
                );
            }
            // and incremental decoding still equals the batched pass with all these features on
            let mut step = KvCache::new(&cfg, KvFormat::F32);
            for (i, t) in toks.iter().enumerate() {
                assert_eq!(
                    model
                        .forward(&[*t], &mut step, Want::Last)
                        .unwrap()
                        .remove(0),
                    got[i],
                    "{kind} position {i}"
                );
            }
        }
    }
}

#[test]
fn the_features_really_change_the_output() {
    // guards against a flag that is parsed but never applied
    let cfg = gemma_like("gemma3");
    let set = random_tensors(&cfg, 23, Scheme::Hf);
    let toks = prompt(14, cfg.vocab, 3);
    let logits = |c: &Config| {
        let mut s2 = random_tensors(c, 23, Scheme::Hf);
        s2.tensors = set
            .tensors
            .iter()
            .filter(|t| s2.tensors.iter().any(|u| u.0 == t.0))
            .cloned()
            .collect();
        let mut cache = KvCache::new(c, KvFormat::F32);
        s2.model(None, 1)
            .forward(&toks, &mut cache, Want::Last)
            .unwrap()
            .remove(0)
    };
    let base = logits(&cfg);
    let mut flipped = vec![];
    let mut push =
        |name: &str, c: Config| flipped.push((name.to_string(), max_abs_diff(&base, &logits(&c))));
    push(
        "embed_scale",
        Config {
            arch: ws_runtime::config::Arch {
                embed_scale: None,
                ..cfg.arch.clone()
            },
            ..cfg.clone()
        },
    );
    push(
        "attn_scale",
        Config {
            arch: ws_runtime::config::Arch {
                attn_scale: None,
                ..cfg.arch.clone()
            },
            ..cfg.clone()
        },
    );
    push(
        "sliding_window",
        Config {
            arch: ws_runtime::config::Arch {
                sliding_window: Some(2),
                ..cfg.arch.clone()
            },
            ..cfg.clone()
        },
    );
    push(
        "rope_local",
        Config {
            arch: ws_runtime::config::Arch {
                rope_local_theta: Some(500.0),
                ..cfg.arch.clone()
            },
            ..cfg.clone()
        },
    );
    push(
        "rope_factor",
        Config {
            arch: ws_runtime::config::Arch {
                rope_linear_factor: 4.0,
                ..cfg.arch.clone()
            },
            ..cfg.clone()
        },
    );
    push(
        "activation",
        Config {
            arch: ws_runtime::config::Arch {
                activation: ws_runtime::config::Activation::Silu,
                ..cfg.arch.clone()
            },
            ..cfg.clone()
        },
    );
    push(
        "norm_plus_one",
        Config {
            arch: ws_runtime::config::Arch {
                norm_plus_one: false,
                ..cfg.arch.clone()
            },
            ..cfg.clone()
        },
    );
    for (name, d) in flipped {
        assert!(d > 1e-4, "{name} has no effect on the output ({d})");
    }
}

#[test]
fn sliding_window_attention_really_forgets_distant_tokens() {
    use ws_runtime::config::{Arch, LocalLayers};
    // one layer, every layer local, window 4: position 9 cannot see position 0
    let cfg = Config {
        layers: 1,
        arch: Arch {
            sliding_window: Some(4),
            local_layers: LocalLayers::AllButEvery(1000),
            ..Arch::default()
        },
        ..tiny_config()
    };
    let m = random_tensors(&cfg, 5, Scheme::Hf).model(None, 1);
    let a = prompt(10, cfg.vocab, 1);
    let mut b = a.clone();
    b[0] = (b[0] + 7) % cfg.vocab as u32;
    let run = |t: &[u32]| {
        m.forward(t, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
            .unwrap()
    };
    let (la, lb) = (run(&a), run(&b));
    assert_ne!(la[2], lb[2], "inside the window the token matters");
    assert_eq!(
        la[4..],
        lb[4..],
        "from position 4 on, token 0 is out of sight"
    );
}

#[test]
fn hf_gemma_configs_parse_into_the_right_architecture() {
    let g3 = Config::from_hf_json(
        r#"{"model_type":"gemma3_text","vocab_size":262144,"hidden_size":640,"num_hidden_layers":18,"num_attention_heads":4,"num_key_value_heads":1,"head_dim":256,"intermediate_size":2048,
            "rms_norm_eps":1e-6,"rope_theta":1000000.0,"rope_local_base_freq":10000.0,"sliding_window":512,"sliding_window_pattern":6,"query_pre_attn_scalar":256,"max_position_embeddings":32768}"#,
    )
    .unwrap();
    let a = &g3.arch;
    assert!(a.norm_plus_one && a.post_norms && a.qk_norm);
    assert_eq!(
        (
            g3.head_dim,
            g3.heads,
            g3.kv_heads,
            a.sliding_window,
            a.rope_local_theta
        ),
        (256, 4, 1, Some(512), Some(10000.0))
    );
    assert!(
        (a.attn_scale.unwrap() - 1.0 / 16.0).abs() < 1e-6,
        "query_pre_attn_scalar 256 → 1/16"
    );
    assert!((a.embed_scale.unwrap() - 640f32.sqrt()).abs() < 1e-4);
    assert!(
        a.is_local(0) && a.is_local(4) && !a.is_local(5) && !a.is_local(11),
        "every 6th layer is global"
    );
    let g2 = Config::from_hf_json(
        r#"{"model_type":"gemma2","vocab_size":256000,"hidden_size":2304,"num_hidden_layers":26,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":256,"intermediate_size":9216,
            "sliding_window":4096,"attn_logit_softcapping":50.0,"final_logit_softcapping":30.0,"query_pre_attn_scalar":256}"#,
    )
    .unwrap();
    assert_eq!(
        (g2.arch.attn_softcap, g2.arch.logit_softcap),
        (Some(50.0), Some(30.0))
    );
    assert!(g2.arch.is_local(0) && !g2.arch.is_local(1));
    let scaled = Config::from_hf_json(r#"{"model_type":"gemma3_text","vocab_size":10,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":64,"rope_scaling":{"rope_type":"linear","factor":8.0}}"#).unwrap();
    assert_eq!(scaled.arch.rope_linear_factor, 8.0);
    assert!(Config::from_hf_json(r#"{"model_type":"gemma3_text","vocab_size":10,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":64,"rope_scaling":{"rope_type":"yarn","factor":2.0}}"#).is_err());
    assert!(Config::from_hf_json(r#"{"model_type":"mamba","vocab_size":10,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":64}"#).is_err());
    let llama = Config::from_hf_json(r#"{"vocab_size":10,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":64}"#).unwrap();
    assert_eq!(llama.arch, ws_runtime::config::Arch::default());
}

/// Writes `set` as a complete GGUF file: Gemma-3 style metadata, a SentencePiece tokenizer,
/// Q8_0 matrices and F32 norms.
fn gguf_file(set: &TensorSet, tokens: &[String]) -> Vec<u8> {
    use ws_runtime::gguf::{Value, writer};
    let c = &set.cfg;
    let s = |x: &str| Value::Str(x.into());
    let meta = vec![
        ("general.architecture", s("gemma3")),
        ("gemma3.block_count", Value::U64(c.layers as u64)),
        ("gemma3.embedding_length", Value::U64(c.dim as u64)),
        ("gemma3.attention.head_count", Value::U64(c.heads as u64)),
        (
            "gemma3.attention.head_count_kv",
            Value::U64(c.kv_heads as u64),
        ),
        ("gemma3.attention.key_length", Value::U64(c.head_dim as u64)),
        ("gemma3.feed_forward_length", Value::U64(c.ffn as u64)),
        ("gemma3.rope.freq_base", Value::F64(c.rope_theta as f64)),
        (
            "gemma3.attention.layer_norm_rms_epsilon",
            Value::F64(c.norm_eps as f64),
        ),
        ("gemma3.context_length", Value::U64(c.max_seq as u64)),
        ("gemma3.attention.sliding_window", Value::U64(5)),
        ("tokenizer.ggml.model", s("llama")),
        (
            "tokenizer.ggml.tokens",
            Value::Array(tokens.iter().map(|t| s(t)).collect()),
        ),
        (
            "tokenizer.ggml.scores",
            Value::Array(
                tokens
                    .iter()
                    .enumerate()
                    .map(|(i, _)| Value::F64(-(i as f64) / 10.0))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.token_type",
            Value::Array(
                tokens
                    .iter()
                    .enumerate()
                    .map(|(i, _)| {
                        Value::I64(if i == 0 {
                            2
                        } else if i < 3 {
                            3
                        } else if (3..259).contains(&i) {
                            6
                        } else {
                            1
                        })
                    })
                    .collect(),
            ),
        ),
        ("tokenizer.ggml.bos_token_id", Value::U64(1)),
        ("tokenizer.ggml.eos_token_id", Value::U64(2)),
        ("tokenizer.ggml.add_bos_token", Value::Bool(true)),
    ];
    let datas: Vec<(String, Vec<u64>, u32, Vec<u8>)> = set
        .tensors
        .iter()
        .map(|(name, shape, v)| {
            let quantizable = shape.len() == 2 && shape[0] % 32 == 0 && name != "token_embd.weight";
            if quantizable {
                let q = ws_quant::QuantMatrix::quantize(Format::Q8_0, v, shape[0] as usize, None);
                (name.clone(), shape.clone(), 8, q.data.to_vec())
            } else {
                (
                    name.clone(),
                    shape.clone(),
                    0,
                    v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                )
            }
        })
        .collect();
    let ts: Vec<writer::T<'_>> = datas
        .iter()
        .map(|(n, d, ty, b)| writer::T {
            name: n,
            dims: d.clone(),
            ggml_type: *ty,
            data: b.clone(),
        })
        .collect();
    writer::write(&meta, &ts)
}

#[tokio::test]
async fn a_gguf_file_describes_itself_and_runs_end_to_end() {
    use ws_runtime::config::{Activation, Arch, LocalLayers};
    // SentencePiece tokens: <unk> <s> </s> + 256 byte tokens + pieces
    let mut tokens: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
    tokens.extend((0..=255u32).map(|b| format!("<0x{b:02X}>")));
    tokens.extend(
        [
            "▁", "t", "h", "e", "▁t", "th", "▁th", "▁the", "d", "o", "g", "▁d", "▁do", "▁dog",
        ]
        .map(String::from),
    );
    // the config the file's metadata should produce (norm +1 is baked into GGUF weights; attention scale comes from key_length)
    let expect = Config {
        arch: Arch {
            embed_scale: Some((48f32).sqrt()),
            activation: Activation::GeluTanh,
            post_norms: true,
            qk_norm: true,
            attn_scale: Some(1.0 / 4.0),
            sliding_window: Some(5),
            local_layers: LocalLayers::AllButEvery(6),
            rope_local_theta: Some(10_000.0),
            ..Arch::default()
        },
        vocab: tokens.len(),
        dim: 48,
        layers: 6,
        heads: 4,
        kv_heads: 1,
        head_dim: 16,
        ffn: 96,
        norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        max_seq: 512,
        rope_interleaved: false, // Gemma GGUFs use split-half (NEOX) rotation
        tie_embeddings: true,
    };
    let set = random_tensors(&expect, 29, Scheme::Gguf);
    let home = tempfile::tempdir().unwrap();
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let dir = home.path().join("gemma");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tiny-gemma3-Q8_0.gguf"), gguf_file(&set, &tokens)).unwrap();
    let provider = provider_for(&store, &dir, "tiny-gemma3");

    let (cfg, tok) = ws_runtime::loader::discover(&provider, None).await.unwrap();
    assert_eq!(
        cfg, expect,
        "the GGUF metadata fully determines the architecture"
    );
    let tok = tok.expect("the file embeds its tokenizer");
    assert_eq!(tok.bos, Some(1));
    assert!(tok.add_bos && tok.eos == vec![2]);
    let ids = tok.encode_prompt("the dog");
    assert_eq!(ids[0], 1, "BOS first");
    assert_eq!(tok.decode(&ids[1..]), " the dog");

    let streamed = load_model(
        &provider,
        &cfg,
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: None,
        },
    )
    .await
    .unwrap();
    // the same file served in place from a read-only mapping: Q8_0 blocks are used where they lie
    {
        let opts = ImportOptions {
            name: "mapped".into(),
            revision: "1".into(),
            license: None,
            source: None,
            created_unix: 1,
            base: None,
        };
        let imp = import_path(&dir, &opts, &mut ws_core::builder::NullSink).unwrap();
        let rec = ws_store::LinkRecord {
            manifest: imp.manifest.root_id().unwrap(),
            base: dir.clone(),
            files: imp
                .files
                .iter()
                .map(|f| ws_store::LinkFile {
                    path: f.rel.clone(),
                    size: f.size,
                    mtime_ns: f.mtime_ns,
                    at: None,
                })
                .collect(),
        };
        let index = Arc::new(ws_store::LinkIndex::new());
        index.add(&imp.manifest, &rec);
        let sources: Vec<Arc<dyn ws_store::ObjectSource>> =
            vec![Arc::new(ws_store::LinkSource::new(index))];
        let mp =
            WeightProvider::new(imp.manifest, sources, None, ProviderConfig::default()).unwrap();
        let mapped = load_model(
            &mp,
            &cfg,
            &LoadOptions {
                prepack: false,
                quantize: None,
                threads: 1,
                adapter: None,
            },
        )
        .await
        .unwrap();
        let (mut m1, mut m2) = (
            KvCache::new(&cfg, KvFormat::F32),
            KvCache::new(&cfg, KvFormat::F32),
        );
        let t = prompt(12, cfg.vocab, 4);
        assert_eq!(
            mapped.forward(&t, &mut m1, Want::All).unwrap(),
            streamed.forward(&t, &mut m2, Want::All).unwrap(),
            "mapped GGUF weights are exact"
        );
        assert_eq!(
            mp.stats().fetched_chunks,
            0,
            "no chunk was read into memory"
        );
    }
    // the same weights built directly (matrices quantized to Q8_0 exactly as the file stores them)
    let direct = set.model(Some(Format::Q8_0), 1);
    let (mut c1, mut c2) = (
        KvCache::new(&cfg, KvFormat::F32),
        KvCache::new(&cfg, KvFormat::F32),
    );
    let toks = prompt(12, cfg.vocab, 4);
    assert_eq!(
        streamed.forward(&toks, &mut c1, Want::All).unwrap(),
        direct.forward(&toks, &mut c2, Want::All).unwrap(),
        "loading from GGUF is exact"
    );
    // and a full generation through the engine
    let model = Arc::new(streamed);
    let mut e = Engine::new(model, KvFormat::Q8_0);
    let out = e
        .generate(
            &ids,
            &GenParams {
                max_new: 10,
                stop: tok.eos.clone(),
            },
            &mut Sampler::new(SamplerConfig::greedy()),
        )
        .unwrap();
    assert!(!out.is_empty() && out.iter().all(|t| (*t as usize) < cfg.vocab));
}

#[tokio::test]
async fn k_quant_gguf_tensors_load_and_compute_like_their_dequantized_weights() {
    use ws_quant::kquants::{KFormat, KMatrix};
    use ws_runtime::gguf::{Value, writer};
    let cfg = Config {
        vocab: 64,
        dim: 256,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 64,
        ffn: 512,
        rope_interleaved: true,
        ..tiny_config()
    };
    let mut set = random_tensors(&cfg, 91, Scheme::Gguf);
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut rnd = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as u8
    };
    let mut raw: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut k = 0;
    for (name, shape, values) in set.tensors.iter_mut() {
        let (cols, rows) = (
            shape[0] as usize,
            if shape.len() == 2 {
                shape[1] as usize
            } else {
                1
            },
        );
        let is_matrix = shape.len() == 2 && cols % 256 == 0 && name != "token_embd.weight";
        if !is_matrix {
            raw.push((
                name.clone(),
                shape.clone(),
                0,
                values.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ));
            continue;
        }
        k += 1;
        // alternate Q4_K and Q6_K like a Q4_K_M file; random payload bytes, sane f16 scales
        let (fmt, ty, d_off) = if k % 2 == 0 {
            (KFormat::Q6K, 14u32, 208usize)
        } else {
            (KFormat::Q4K, 12u32, 0usize)
        };
        let mut data: Vec<u8> = (0..rows * fmt.row_bytes(cols)).map(|_| rnd()).collect();
        for blk in data.chunks_exact_mut(fmt.block_bytes()) {
            blk[d_off..d_off + 2].copy_from_slice(&half::f16::from_f32(0.004).to_le_bytes());
            if fmt == KFormat::Q4K {
                blk[2..4].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
            }
        }
        let m = KMatrix::from_bytes(fmt, rows, cols, data.clone()).unwrap();
        // the F32 reference model uses exactly the weights these bytes decode to
        for r in 0..rows {
            m.dequantize_row(r, &mut values[r * cols..(r + 1) * cols]);
        }
        raw.push((name.clone(), shape.clone(), ty, data));
    }
    let s = |x: &str| Value::Str(x.into());
    let meta = vec![
        ("general.architecture", s("llama")),
        ("llama.block_count", Value::U64(cfg.layers as u64)),
        ("llama.embedding_length", Value::U64(cfg.dim as u64)),
        ("llama.attention.head_count", Value::U64(cfg.heads as u64)),
        (
            "llama.attention.head_count_kv",
            Value::U64(cfg.kv_heads as u64),
        ),
        ("llama.feed_forward_length", Value::U64(cfg.ffn as u64)),
        ("llama.context_length", Value::U64(256)),
    ];
    let ts: Vec<writer::T<'_>> = raw
        .iter()
        .map(|(n, d, ty, b)| writer::T {
            name: n,
            dims: d.clone(),
            ggml_type: *ty,
            data: b.clone(),
        })
        .collect();
    let home = tempfile::tempdir().unwrap();
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let dir = home.path().join("kq");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("m-Q4_K_M.gguf"), writer::write(&meta, &ts)).unwrap();
    let provider = provider_for(&store, &dir, "kq");
    assert!(
        provider
            .manifest()
            .tensors
            .iter()
            .any(|t| t.dtype == "Q4_K")
            && provider
                .manifest()
                .tensors
                .iter()
                .any(|t| t.dtype == "Q6_K")
    );
    let (found, tok) = ws_runtime::loader::discover(&provider, None).await.unwrap();
    assert!(tok.is_none(), "no tokenizer in this file");
    assert_eq!(
        (
            found.dim,
            found.layers,
            found.kv_heads,
            found.rope_interleaved
        ),
        (256, 2, 2, true)
    );
    let model = load_model(
        &provider,
        &Config {
            max_seq: 256,
            ..found
        },
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 2,
            adapter: None,
        },
    )
    .await
    .unwrap();
    assert!(
        model.layer(0).unwrap().wq.bytes() * 5 < 256 * 256 * 4 * 2,
        "the K-quant bytes stay packed in memory"
    );
    let reference = set.model(None, 1);
    let toks = prompt(10, cfg.vocab, 5);
    let (mut c1, mut c2) = (
        KvCache::new(&cfg, KvFormat::F32),
        KvCache::new(&cfg, KvFormat::F32),
    );
    let a = model.forward(&toks, &mut c1, Want::All).unwrap();
    let b = reference.forward(&toks, &mut c2, Want::All).unwrap();
    for (x, y) in a.iter().zip(&b) {
        assert!(
            max_abs_diff(x, y) < 1e-3 * y.iter().fold(1.0f32, |m, v| m.max(v.abs())),
            "{}",
            max_abs_diff(x, y)
        );
    }
}

#[tokio::test]
async fn sixteen_bit_checkpoints_stay_sixteen_bit_in_memory_and_compute_the_same() {
    let cfg = tiny_config();
    let set = random_tensors(&cfg, 97, Scheme::Hf);
    for dtype in ["F16", "BF16"] {
        let home = tempfile::tempdir().unwrap();
        let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
        let dir = home.path().join("m");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), set.safetensors(dtype)).unwrap();
        let provider = provider_for(&store, &dir, "half");
        let inferred = Config::infer(provider.manifest(), Some(cfg.heads)).unwrap();
        let loaded = load_model(
            &provider,
            &inferred,
            &LoadOptions {
                prepack: false,
                quantize: None,
                threads: 1,
                adapter: None,
            },
        )
        .await
        .unwrap();
        let widened = set.rounded_through(dtype).model(None, 1);
        assert!(
            loaded.bytes() * 19 < widened.bytes() * 10,
            "{dtype}: {} vs {} bytes",
            loaded.bytes(),
            widened.bytes()
        );
        let toks = prompt(9, cfg.vocab, 3);
        let (mut c1, mut c2) = (
            KvCache::new(&cfg, KvFormat::F32),
            KvCache::new(&cfg, KvFormat::F32),
        );
        assert_eq!(
            loaded.forward(&toks, &mut c1, Want::All).unwrap(),
            widened.forward(&toks, &mut c2, Want::All).unwrap(),
            "{dtype}"
        );
        // asking to re-quantize still works from a 16-bit file
        let q = load_model(
            &provider,
            &inferred,
            &LoadOptions {
                prepack: false,
                quantize: Some(Format::Q8_0),
                threads: 1,
                adapter: None,
            },
        )
        .await
        .unwrap();
        assert!(q.bytes() < loaded.bytes());
    }
}

#[test]
fn qwen_style_projection_biases_and_plain_qk_norm_match_the_reference() {
    use ws_runtime::config::Arch;
    for (name, arch, biased) in [
        ("qwen2", Arch::default(), true),
        (
            "qwen3",
            Arch {
                qk_norm: true,
                ..Arch::default()
            },
            false,
        ),
    ] {
        let cfg = Config {
            arch,
            rope_interleaved: false,
            ..tiny_config()
        };
        let mut set = random_tensors(&cfg, 55, Scheme::Hf);
        if biased {
            let n = Scheme::Hf.names();
            let mut s = 1u64;
            for i in 0..cfg.layers {
                for (suffix, len) in [
                    (n.bq, cfg.q_dim()),
                    (n.bk, cfg.kv_dim()),
                    (n.bv, cfg.kv_dim()),
                ] {
                    let vals: Vec<f32> = (0..len)
                        .map(|_| {
                            s = s
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
                        })
                        .collect();
                    set.tensors
                        .push((n.layer(i, suffix), vec![len as u64], vals));
                }
            }
        }
        let model = set.model(None, 1);
        let toks = prompt(11, cfg.vocab, 8);
        let got = model
            .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
            .unwrap();
        let want = reference_logits(&set, &toks);
        for (p, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                max_abs_diff(g, w) < 3e-3,
                "{name} position {p}: {}",
                max_abs_diff(g, w)
            );
        }
        if biased {
            // the biases really matter
            let plain = TensorSet {
                cfg: cfg.clone(),
                scheme: Scheme::Hf,
                tensors: set
                    .tensors
                    .iter()
                    .filter(|t| !t.0.ends_with(".bias"))
                    .cloned()
                    .collect(),
            };
            let without = plain
                .model(None, 1)
                .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::Last)
                .unwrap()
                .remove(0);
            assert!(
                max_abs_diff(&without, got.last().unwrap()) > 1e-2,
                "biases have no effect"
            );
        }
    }
}

#[test]
fn qwen_configs_are_recognised() {
    let q2 = Config::from_hf_json(r#"{"model_type":"qwen2","vocab_size":151936,"hidden_size":896,"num_hidden_layers":24,"num_attention_heads":14,"num_key_value_heads":2,"intermediate_size":4864,"rope_theta":1000000.0,"rms_norm_eps":1e-6,"tie_word_embeddings":true}"#).unwrap();
    assert_eq!(
        (q2.head_dim, q2.kv_heads, q2.arch.qk_norm, q2.tie_embeddings),
        (64, 2, false, true)
    );
    let q3 = Config::from_hf_json(r#"{"model_type":"qwen3","vocab_size":151936,"hidden_size":1024,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"intermediate_size":3072,"rope_theta":1000000.0}"#).unwrap();
    assert_eq!(
        (q3.head_dim, q3.q_dim(), q3.arch.qk_norm),
        (128, 2048, true)
    );
}

fn glimmer_like() -> Config {
    use ws_runtime::config::{Arch, LocalLayers};
    let local: Vec<bool> = (0..8).map(|i| (i + 1) % 4 != 0).collect();
    Config {
        layers: 8,
        heads: 4,
        kv_heads: 1,
        head_dim: 16,
        dim: 64,
        ffn: 96,
        rope_theta: 500_000.0,
        tie_embeddings: false,
        arch: Arch {
            norm_plus_one: true,
            embed_norm: true,
            qk_plain_norm: true,
            q_scale: Some(3.87),
            gated_attention: true,
            post_norms: true,
            final_norm_plain: true,
            post_norm_eps: Some(1e-8),
            output_multiplier: Some(0.196),
            logit_softcap: Some(20.0),
            sliding_window: Some(5),
            local_layers: LocalLayers::List(local),
            rope_layers: Some((0..8).map(|i| (i + 1) % 4 != 0).collect()),
            ..Arch::default()
        },
        ..tiny_config()
    }
}

#[test]
fn the_muse_glimmer_architecture_matches_the_reference() {
    let cfg = glimmer_like();
    for scheme in [Scheme::Hf, Scheme::HfNested] {
        let set = random_tensors(&cfg, 61, scheme);
        let model = set.model(None, 1);
        let toks = prompt(14, cfg.vocab, 23); // longer than the window, with NoPE layers in play
        let got = model
            .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
            .unwrap();
        let want = reference_logits(&set, &toks);
        for (p, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                max_abs_diff(g, w) < 3e-3,
                "{scheme:?} position {p}: {}",
                max_abs_diff(g, w)
            );
        }
        let mut step = KvCache::new(&cfg, KvFormat::F32);
        for (i, t) in toks.iter().enumerate() {
            assert_eq!(
                model
                    .forward(&[*t], &mut step, Want::Last)
                    .unwrap()
                    .remove(0),
                got[i],
                "incremental decoding at {i}"
            );
        }
        let finite = got
            .iter()
            .all(|l| l.iter().all(|x| x.is_finite() && x.abs() <= 20.0));
        assert!(finite, "the soft cap bounds every logit by 20");
    }
}

#[test]
fn every_glimmer_feature_changes_the_output() {
    use ws_runtime::config::Arch;
    let cfg = glimmer_like();
    let toks = prompt(14, cfg.vocab, 5);
    let run = |a: Arch| {
        let c = Config {
            arch: a,
            ..cfg.clone()
        };
        let mut set = random_tensors(&cfg, 62, Scheme::Hf); // same weights; the architecture flags differ
        set.cfg = c.clone();
        set.model(None, 1)
            .forward(&toks, &mut KvCache::new(&c, KvFormat::F32), Want::Last)
            .unwrap()
            .remove(0)
    };
    let base = run(cfg.arch.clone());
    for (name, a) in [
        (
            "embed_norm",
            Arch {
                embed_norm: false,
                ..cfg.arch.clone()
            },
        ),
        (
            "qk_plain_norm",
            Arch {
                qk_plain_norm: false,
                ..cfg.arch.clone()
            },
        ),
        (
            "q_scale",
            Arch {
                q_scale: Some(1.0),
                ..cfg.arch.clone()
            },
        ),
        (
            "nope",
            Arch {
                rope_layers: None,
                ..cfg.arch.clone()
            },
        ),
        (
            "output_multiplier",
            Arch {
                output_multiplier: Some(0.5),
                ..cfg.arch.clone()
            },
        ),
        (
            "softcap",
            Arch {
                logit_softcap: Some(2.0),
                ..cfg.arch.clone()
            },
        ),
        (
            "final_norm_plain",
            Arch {
                final_norm_plain: false,
                ..cfg.arch.clone()
            },
        ),
    ] {
        assert!(max_abs_diff(&base, &run(a)) > 1e-4, "{name} has no effect");
    }
}

#[test]
fn a_muse_glimmer_config_json_maps_onto_the_architecture() {
    let json = r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text","vocab_size":202048,"hidden_size":6656,"num_hidden_layers":8,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"intermediate_size":19968,
      "rms_norm_eps":1e-5,"post_norm_eps":1e-8,"qk_scale_factor":3.87,"output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0,"sliding_window":2048,"max_position_embeddings":1048576,
      "rope_parameters":{"rope_theta":500000.0,"rope_type":"default"},"layer_rope_theta":[500000,500000,500000,0,500000,500000,500000,0],
      "layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],"tie_word_embeddings":false}}"#;
    let c = Config::from_hf_json(json).unwrap();
    let a = &c.arch;
    assert_eq!(
        (
            c.dim,
            c.heads,
            c.kv_heads,
            c.head_dim,
            c.rope_theta,
            c.tie_embeddings
        ),
        (6656, 32, 2, 128, 500_000.0, false)
    );
    assert!(
        a.embed_norm
            && a.qk_plain_norm
            && a.gated_attention
            && a.post_norms
            && a.norm_plus_one
            && a.final_norm_plain
    );
    assert_eq!(
        (
            a.q_scale,
            a.logit_softcap,
            a.sliding_window,
            a.post_norm_eps
        ),
        (Some(3.87), Some(20.0), Some(2048), Some(1e-8))
    );
    assert!(a.is_local(0) && a.is_local(2) && !a.is_local(3) && a.is_local(4) && !a.is_local(7));
    assert_eq!(
        a.rope_layers.as_ref().unwrap(),
        &vec![true, true, true, false, true, true, true, false]
    );
    assert!((a.output_multiplier.unwrap() - 0.196_116_13).abs() < 1e-6);
}

#[test]
fn partial_rotary_and_longrope_match_the_reference_and_the_context_picks_the_factor_set() {
    use ws_runtime::config::{Arch, LongRope};
    let half = 4; // rotary_dim 8 of head_dim 16
    let lr = LongRope {
        short: (0..half).map(|i| 1.0 + 0.1 * i as f32).collect(),
        long: (0..half).map(|i| 2.0 + 0.5 * i as f32).collect(),
        original_max_position: 100,
        attention_factor: 1.17,
    };
    let base = Config {
        arch: Arch {
            rotary_dim: Some(8),
            longrope: Some(lr.clone()),
            ..Arch::default()
        },
        ..tiny_config()
    };
    let toks = prompt(13, base.vocab, 31);
    let mut outs = Vec::new();
    for max_seq in [64usize, 200] {
        // 64 <= original (short factors), 200 > original (long factors)
        let cfg = Config {
            max_seq,
            ..base.clone()
        };
        let set = random_tensors(&cfg, 71, Scheme::Hf);
        let got = set
            .model(None, 1)
            .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
            .unwrap();
        let want = reference_logits(&set, &toks);
        for (p, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                max_abs_diff(g, w) < 3e-3,
                "max_seq {max_seq} position {p}: {}",
                max_abs_diff(g, w)
            );
        }
        outs.push(got.last().unwrap().clone());
    }
    assert!(
        max_abs_diff(&outs[0], &outs[1]) > 1e-3,
        "the configured context must select different factors"
    );
}

#[tokio::test]
async fn fused_qkv_and_gate_up_tensors_load_like_separate_ones() {
    let cfg = tiny_config();
    let set = random_tensors(&cfg, 83, Scheme::Hf);
    let n = Scheme::Hf.names();
    // fuse q|k|v and gate|up row-wise, the way Phi-3 stores them
    let mut fused = TensorSet {
        cfg: cfg.clone(),
        scheme: Scheme::Hf,
        tensors: Vec::new(),
    };
    for (name, shape, vals) in &set.tensors {
        let is = |suffix: &str| (0..cfg.layers).any(|i| *name == n.layer(i, suffix));
        if is(n.k) || is(n.v) || is(n.up) {
            continue;
        }
        if let Some(i) = (0..cfg.layers).find(|i| *name == n.layer(*i, n.q)) {
            let mut v = vals.clone();
            v.extend(set.get(&n.layer(i, n.k)));
            v.extend(set.get(&n.layer(i, n.v)));
            fused.tensors.push((
                n.layer(i, n.qkv),
                vec![(cfg.q_dim() + 2 * cfg.kv_dim()) as u64, cfg.dim as u64],
                v,
            ));
        } else if let Some(i) = (0..cfg.layers).find(|i| *name == n.layer(*i, n.gate)) {
            let mut v = vals.clone();
            v.extend(set.get(&n.layer(i, n.up)));
            fused.tensors.push((
                n.layer(i, n.gate_up),
                vec![(2 * cfg.ffn) as u64, cfg.dim as u64],
                v,
            ));
        } else {
            fused
                .tensors
                .push((name.clone(), shape.clone(), vals.clone()));
        }
    }
    let home = tempfile::tempdir().unwrap();
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let dir = home.path().join("phi");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), fused.safetensors("F32")).unwrap();
    let provider = provider_for(&store, &dir, "phi");
    let streamed = load_model(
        &provider,
        &cfg,
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: None,
        },
    )
    .await
    .unwrap();
    let direct = set.model(None, 1);
    let toks = prompt(9, cfg.vocab, 4);
    assert_eq!(
        streamed
            .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
            .unwrap(),
        direct
            .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
            .unwrap()
    );
    // a wrong row count is reported, not mis-sliced
    let small = Config {
        heads: 2,
        ..cfg.clone()
    };
    assert!(
        load_model(
            &provider,
            &small,
            &LoadOptions {
                prepack: false,
                quantize: None,
                threads: 1,
                adapter: None
            }
        )
        .await
        .is_err()
    );
}

/// Fuses q/k/v the way GPT-NeoX (heads = kv heads) and Falcon (grouped) store them: one
/// `[q × (heads / kv_heads), k, v]` block of head-sized rows per key/value head.
fn fuse_grouped(cfg: &Config, q: &[f32], k: &[f32], v: &[f32], width: usize) -> Vec<f32> {
    let (hd, per) = (cfg.head_dim, cfg.heads / cfg.kv_heads);
    let mut out = Vec::new();
    for g in 0..cfg.kv_heads {
        out.extend(&q[g * per * hd * width..(g + 1) * per * hd * width]);
        out.extend(&k[g * hd * width..(g + 1) * hd * width]);
        out.extend(&v[g * hd * width..(g + 1) * hd * width]);
    }
    out
}

#[tokio::test]
async fn grouped_fused_qkv_with_fused_bias_loads_like_separate_tensors() {
    for kv_heads in [4, 2, 1] {
        let mut cfg = Config {
            kv_heads,
            ..tiny_config()
        };
        let n = Scheme::Hf.names();
        let mut set = random_tensors(&cfg, 84, Scheme::Hf);
        // give the separate projections biases so the fused bias path is exercised too
        let mut r = 12345u64;
        let mut rnd = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    r = r
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((r >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
                })
                .collect()
        };
        for i in 0..cfg.layers {
            set.tensors
                .push((n.layer(i, n.bq), vec![cfg.q_dim() as u64], rnd(cfg.q_dim())));
            set.tensors.push((
                n.layer(i, n.bk),
                vec![cfg.kv_dim() as u64],
                rnd(cfg.kv_dim()),
            ));
            set.tensors.push((
                n.layer(i, n.bv),
                vec![cfg.kv_dim() as u64],
                rnd(cfg.kv_dim()),
            ));
        }
        let mut fused = TensorSet {
            cfg: cfg.clone(),
            scheme: Scheme::Hf,
            tensors: Vec::new(),
        };
        for (name, shape, vals) in &set.tensors {
            let skip = (0..cfg.layers).any(|i| {
                [n.k, n.v, n.bk, n.bv]
                    .iter()
                    .any(|s| *name == n.layer(i, s))
            });
            if skip {
                continue;
            }
            if let Some(i) = (0..cfg.layers).find(|i| *name == n.layer(*i, n.q)) {
                let v = fuse_grouped(
                    &cfg,
                    vals,
                    set.get(&n.layer(i, n.k)),
                    set.get(&n.layer(i, n.v)),
                    cfg.dim,
                );
                fused.tensors.push((
                    n.layer(i, n.qkv),
                    vec![(cfg.q_dim() + 2 * cfg.kv_dim()) as u64, cfg.dim as u64],
                    v,
                ));
            } else if let Some(i) = (0..cfg.layers).find(|i| *name == n.layer(*i, n.bq)) {
                let v = fuse_grouped(
                    &cfg,
                    vals,
                    set.get(&n.layer(i, n.bk)),
                    set.get(&n.layer(i, n.bv)),
                    1,
                );
                fused.tensors.push((
                    n.layer(i, "self_attn.qkv_proj.bias"),
                    vec![v.len() as u64],
                    v,
                ));
            } else {
                fused
                    .tensors
                    .push((name.clone(), shape.clone(), vals.clone()));
            }
        }
        cfg.arch.qkv_grouped = true;
        let home = tempfile::tempdir().unwrap();
        let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
        let dir = home.path().join("neox");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), fused.safetensors("F32")).unwrap();
        let provider = provider_for(&store, &dir, "neox");
        let loaded = load_model(
            &provider,
            &cfg,
            &LoadOptions {
                prepack: false,
                quantize: None,
                threads: 1,
                adapter: None,
            },
        )
        .await
        .unwrap();
        let direct = set.model(None, 1);
        let toks = prompt(11, cfg.vocab, 5);
        let a = loaded
            .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
            .unwrap();
        let b = direct
            .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
            .unwrap();
        assert_eq!(a, b, "kv_heads {kv_heads}");
        // the flag must matter: reading the same tensors as plain (non-grouped) fusion gives different logits
        if kv_heads > 1 {
            let plain = Config {
                arch: ws_runtime::config::Arch {
                    qkv_grouped: false,
                    ..cfg.arch.clone()
                },
                ..cfg.clone()
            };
            let wrong = load_model(
                &provider,
                &plain,
                &LoadOptions {
                    prepack: false,
                    quantize: None,
                    threads: 1,
                    adapter: None,
                },
            )
            .await
            .unwrap();
            let c = wrong
                .forward(&toks, &mut KvCache::new(&plain, KvFormat::F32), Want::All)
                .unwrap();
            assert!(
                max_abs_diff(c.last().unwrap(), b.last().unwrap()) > 1e-3,
                "grouped and plain layouts must differ (kv_heads {kv_heads})"
            );
        }
    }
}

#[test]
fn falcon_configs_parse_all_three_layouts() {
    use ws_runtime::config::TensorStyle;
    let seven = Config::from_hf_json(r#"{"model_type":"falcon","vocab_size":100,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":8,"multi_query":true,"parallel_attn":true,"new_decoder_architecture":false,"bias":false}"#).unwrap();
    assert_eq!(
        (seven.kv_heads, seven.ffn, seven.tie_embeddings),
        (1, 256, true)
    );
    assert!(seven.arch.parallel_residual && seven.arch.shares_norm() && seven.arch.qkv_grouped);
    let forty = Config::from_hf_json(r#"{"model_type":"falcon","vocab_size":100,"hidden_size":64,"n_layer":2,"n_head":8,"num_kv_heads":2,"new_decoder_architecture":true}"#).unwrap();
    assert_eq!(
        (forty.kv_heads, forty.layers, forty.arch.tensor_style),
        (2, 2, TensorStyle::FalconTwoNorms)
    );
    assert!(!forty.arch.shares_norm());
    let rw = Config::from_hf_json(r#"{"model_type":"falcon","vocab_size":100,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":8,"multi_query":false,"parallel_attn":false}"#).unwrap();
    assert_eq!(rw.kv_heads, 8);
    assert!(!rw.arch.parallel_residual);
    assert!(Config::from_hf_json(r#"{"model_type":"falcon","vocab_size":100,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":8,"alibi":true}"#).is_err());
}

#[test]
fn gpt_neox_configs_parse() {
    let c = Config::from_hf_json(r#"{"model_type":"gpt_neox","vocab_size":50304,"hidden_size":512,"num_hidden_layers":6,"num_attention_heads":8,"intermediate_size":2048,"rotary_pct":0.25,"rotary_emb_base":10000,"layer_norm_eps":1e-5,"hidden_act":"gelu","use_parallel_residual":true}"#).unwrap();
    assert!(
        c.arch.parallel_residual
            && c.arch.parallel_two_norms
            && c.arch.qkv_grouped
            && c.arch.layer_norm
            && c.arch.plain_mlp
    );
    assert!(!c.arch.shares_norm(), "NeoX keeps two norms");
    assert_eq!(c.arch.rotary_dim, Some(16));
    assert_eq!(c.arch.activation, ws_runtime::config::Activation::Gelu);
    let seq = Config::from_hf_json(r#"{"model_type":"gpt_neox","vocab_size":10,"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":4,"intermediate_size":8,"use_parallel_residual":false}"#).unwrap();
    assert!(!seq.arch.parallel_residual);
    assert_eq!(
        seq.arch.rotary_dim,
        Some(0),
        "the default rotary fraction of a 4-wide head rounds down to nothing rotated"
    );
}

#[test]
fn phi3_configs_parse_longrope_and_partial_rotary() {
    let c = Config::from_hf_json(r#"{"model_type":"phi3","vocab_size":32064,"hidden_size":16,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":32,"max_position_embeddings":131072,"original_max_position_embeddings":4096,
        "rope_scaling":{"type":"su","short_factor":[1.0,1.1],"long_factor":[2.0,2.1]},"partial_rotary_factor":0.5}"#).unwrap();
    let lr = c.arch.longrope.as_ref().unwrap();
    assert_eq!((lr.short.len(), lr.original_max_position), (2, 4096));
    assert!((lr.attention_factor - (1.0f32 + (32f32).ln() / (4096f32).ln()).sqrt()).abs() < 1e-5);
    assert_eq!(c.arch.rotary_dim, Some(2));
    assert!(Config::from_hf_json(r#"{"model_type":"phi3","vocab_size":10,"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":4,"intermediate_size":8,"rope_scaling":{"type":"yarn"}}"#).is_err());
}

fn moe_config(kind: &str) -> Config {
    use ws_runtime::config::{Arch, Moe, MoeLayout};
    let layers = 4;
    let mk = |layout, norm_topk, shared_ff: Option<usize>, shared_gated, dense: &[usize]| Moe {
        alias: Vec::new(),
        experts: 6,
        top_k: 2,
        norm_topk,
        expert_ff: 24,
        shared_ff,
        shared_gated,
        layout,
        layers: (0..layers).map(|i| !dense.contains(&i)).collect(),
        gate: Default::default(),
        scale: 1.0,
    };
    let (arch, ffn) = match kind {
        "qwen3" => (
            Arch {
                qk_norm: true,
                moe: Some(mk(MoeLayout::Qwen, true, None, false, &[0])),
                ..Arch::default()
            },
            40,
        ),
        "qwen2" => (
            Arch {
                moe: Some(mk(MoeLayout::Qwen, false, Some(16), true, &[])),
                ..Arch::default()
            },
            40,
        ),
        "mixtral" => (
            Arch {
                moe: Some(mk(MoeLayout::Mixtral, true, None, false, &[])),
                ..Arch::default()
            },
            24,
        ),
        "granite" => (
            Arch {
                moe: Some(mk(MoeLayout::GraniteFused, true, None, false, &[])),
                embed_scale: Some(2.0),
                attn_scale: Some(0.2),
                residual_scale: Some(0.5),
                output_multiplier: Some(0.25),
                ..Arch::default()
            },
            24,
        ),
        _ => unreachable!(),
    };
    Config {
        layers,
        ffn,
        arch,
        ..tiny_config()
    }
}

#[test]
fn mixture_of_experts_layers_match_the_reference_in_every_layout() {
    for kind in ["qwen3", "qwen2", "mixtral", "granite"] {
        let cfg = moe_config(kind);
        let set = random_tensors(&cfg, 91, Scheme::Hf);
        let model = set.model(None, 1);
        let toks = prompt(12, cfg.vocab, 41);
        let got = model
            .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
            .unwrap();
        let want = reference_logits(&set, &toks);
        for (p, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                max_abs_diff(g, w) < 3e-3,
                "{kind} position {p}: {}",
                max_abs_diff(g, w)
            );
        }
        // batched decoding of independent sequences equals running each alone (experts are grouped per pass)
        let mut a = KvCache::new(&cfg, KvFormat::F32);
        let mut b = KvCache::new(&cfg, KvFormat::F32);
        model.forward(&toks[..5], &mut a, Want::None).unwrap();
        model.forward(&toks[..8], &mut b, Want::None).unwrap();
        let both = model
            .decode_batch(&mut [
                ws_runtime::Slot {
                    cache: &mut a,
                    token: toks[5],
                },
                ws_runtime::Slot {
                    cache: &mut b,
                    token: toks[8],
                },
            ])
            .unwrap();
        assert_eq!(both[0], got[5], "{kind}: sequence A inside a batch");
        assert_eq!(both[1], got[8], "{kind}: sequence B inside a batch");
    }
}

#[test]
fn the_configured_activation_is_used_not_assumed() {
    use ws_runtime::config::Activation;
    let cfg_for = |act: &str| {
        Config::from_hf_json(&format!(r#"{{"vocab_size":10,"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":4,"intermediate_size":8,"hidden_act":"{act}"}}"#)).map(|c| c.arch.activation)
    };
    assert_eq!(cfg_for("silu").unwrap(), Activation::Silu);
    assert_eq!(cfg_for("gelu").unwrap(), Activation::Gelu);
    assert_eq!(cfg_for("gelu_pytorch_tanh").unwrap(), Activation::GeluTanh);
    assert_eq!(cfg_for("relu").unwrap(), Activation::Relu);
    assert!(cfg_for("mish").is_err());
    // and each one changes the output of a model built from the same weights
    let base = tiny_config();
    let toks = prompt(8, base.vocab, 3);
    let run = |a: Activation| {
        let c = Config {
            arch: ws_runtime::config::Arch {
                activation: a,
                ..base.arch.clone()
            },
            ..base.clone()
        };
        let mut set = random_tensors(&base, 5, Scheme::Hf);
        set.cfg = c.clone();
        set.model(None, 1)
            .forward(&toks, &mut KvCache::new(&c, KvFormat::F32), Want::Last)
            .unwrap()
            .remove(0)
    };
    let silu = run(Activation::Silu);
    for a in [Activation::Gelu, Activation::GeluTanh, Activation::Relu] {
        assert!(
            max_abs_diff(&silu, &run(a)) > 1e-4,
            "{a:?} behaves like silu"
        );
    }
}

#[test]
fn self_speculation_with_an_early_exit_drafter_is_exact_and_hidden_states_feed_the_head() {
    use ws_runtime::engine::ModelLm;
    let cfg = tiny_config();
    let model = Arc::new(random_tensors(&cfg, 99, Scheme::Hf).model(None, 1));
    let mut p = prompt(6, cfg.vocab, 12);
    let again = p.clone();
    p.extend_from_slice(&again);
    let params = GenParams {
        max_new: 30,
        stop: vec![],
    };
    let mut plain = Engine::new(model.clone(), KvFormat::F32);
    let want = plain
        .generate(&p, &params, &mut Sampler::new(SamplerConfig::greedy()))
        .unwrap();
    for depth in [1usize, 2] {
        let mut drafter = ModelDrafter {
            model: ModelLm::early_exit(model.clone(), depth, SamplerConfig::greedy()),
            label: format!("exit@{depth}"),
        };
        let mut e = Engine::new(model.clone(), KvFormat::F32);
        let got = e
            .generate_speculative(
                &p,
                &params,
                &mut Sampler::new(SamplerConfig::greedy()),
                &mut drafter,
                3,
            )
            .unwrap();
        assert_eq!(
            got, want,
            "verification keeps self-speculative output identical (depth {depth})"
        );
        assert!(e.stats.drafted > 0);
    }
    // a shallow forward is genuinely different from the full one
    let toks = prompt(7, cfg.vocab, 4);
    let full = model
        .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::Last)
        .unwrap();
    let shallow = model
        .forward_depth(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::Last, 1)
        .unwrap();
    assert!(max_abs_diff(&full[0], &shallow[0]) > 1e-3);
    // hidden states are exactly the output head's input
    let hidden = model
        .forward_hidden(&toks, &mut KvCache::new(&cfg, KvFormat::F32))
        .unwrap();
    assert_eq!(hidden.len(), toks.len());
    let head = model.output.as_ref().unwrap_or(&model.embed);
    let mut logits = vec![0.0; cfg.vocab];
    head.matmul(hidden.last().unwrap(), 1, &mut logits, 1);
    assert_eq!(logits, full[0], "head(hidden) = logits");
}

#[test]
fn quantised_kv_caches_roll_back_exactly() {
    let cfg = tiny_config();
    let model = random_tensors(&cfg, 77, Scheme::Hf).model(None, 1);
    let toks = prompt(8, cfg.vocab, 9);
    for fmt in [
        KvFormat::Q8_0,
        KvFormat::Q4_0,
        KvFormat::Fp8E4M3,
        KvFormat::Fp8E5M2,
        KvFormat::Tiled,
        KvFormat::Q5_0,
        KvFormat::F16,
        KvFormat::PerLayer(&[KvFormat::Q4_0, KvFormat::F32, KvFormat::Q8_0]),
    ] {
        let mut straight = KvCache::new(&cfg, fmt);
        let want = model.forward(&toks, &mut straight, Want::Last).unwrap();
        // feed everything, discard the last four positions, feed them again
        let mut rolled = KvCache::new(&cfg, fmt);
        model.forward(&toks, &mut rolled, Want::Last).unwrap();
        let bytes_full = rolled.bytes();
        rolled.truncate(4);
        assert_eq!(rolled.len(), 4);
        if fmt != KvFormat::Tiled {
            // tiled keys are allocated a whole block at a time, so a short cut frees nothing until a block empties
            assert_eq!(
                rolled.bytes() * 2,
                bytes_full,
                "{fmt:?}: truncation frees exactly the dropped rows"
            );
        }
        let got = model.forward(&toks[4..], &mut rolled, Want::Last).unwrap();
        assert_eq!(
            got, want,
            "{fmt:?}: a rolled-back cache reproduces the straight run bit for bit"
        );
    }
}

#[test]
fn forked_kv_caches_share_blocks_and_never_see_each_others_writes() {
    let cfg = tiny_config();
    let model = random_tensors(&cfg, 123, Scheme::Hf).model(None, 1);
    for fmt in [
        KvFormat::F32,
        KvFormat::Q8_0,
        KvFormat::Q4_0,
        KvFormat::Fp8E4M3,
        KvFormat::Fp8E5M2,
        KvFormat::Tiled,
        KvFormat::Q5_0,
        KvFormat::F16,
        KvFormat::PerLayer(&[KvFormat::Q4_0, KvFormat::F32, KvFormat::Q8_0]),
    ] {
        let shared = prompt(150, cfg.vocab, 5); // 2 full 64-position blocks and a partial third
        let (tail_a, tail_b) = (prompt(9, cfg.vocab, 6), prompt(11, cfg.vocab, 7));
        // references: each continuation run alone from a cold cache
        let straight = |tail: &[u32]| {
            let mut c = KvCache::new(&cfg, fmt);
            let all: Vec<u32> = shared[..130].iter().chain(tail).copied().collect();
            model.forward(&all, &mut c, Want::Last).unwrap()
        };
        let (want_a, want_b) = (straight(&tail_a), straight(&tail_b));
        let mut base = KvCache::new(&cfg, fmt);
        model
            .forward(&shared[..130], &mut base, Want::Last)
            .unwrap();
        let mut fork = base.prefix(130);
        // every block, the partial third included, is shared until somebody writes into it
        assert_eq!(
            fork.shared_blocks(),
            3 * 2 * cfg.layers,
            "{fmt:?}: 3 blocks x (k,v) x layers"
        );
        let got_b = model.forward(&tail_b, &mut fork, Want::Last).unwrap();
        assert_eq!(
            fork.shared_blocks(),
            2 * 2 * cfg.layers,
            "{fmt:?}: writing copied only the partial block"
        );
        let got_a = model.forward(&tail_a, &mut base, Want::Last).unwrap();
        assert_eq!(
            got_a, want_a,
            "{fmt:?}: the original is unaffected by the fork's writes"
        );
        assert_eq!(
            got_b, want_b,
            "{fmt:?}: the fork reads the shared prefix exactly"
        );
        // truncating one holder inside a shared block copies it first
        let mut third = base.prefix(100);
        let before = base.shared_blocks();
        third.truncate(70);
        assert_eq!(third.len(), 70);
        assert!(base.shared_blocks() <= before, "{fmt:?}");
        let mut again = KvCache::new(&cfg, fmt);
        let _ = model
            .forward(&shared[..70], &mut again, Want::Last)
            .unwrap();
        let (x, y) = (
            model.forward(&tail_a, &mut third, Want::Last).unwrap(),
            model.forward(&tail_a, &mut again, Want::Last).unwrap(),
        );
        assert_eq!(
            x, y,
            "{fmt:?}: a truncated fork equals a cold run of the same prefix"
        );
    }
}

/// A tree used by the next tests: node 0 is the pending token; two branches leave it and one of them forks again.
fn sample_tree(vocab: usize, seed: u64) -> (Vec<u32>, Vec<usize>) {
    let t = prompt(9, vocab, seed);
    //           0
    //        /  |  \
    //       1   4   7
    //      / \  |   |
    //     2   3 5   8
    //           |
    //           6
    (t, vec![usize::MAX, 0, 1, 1, 0, 4, 5, 0, 7])
}

fn branch_of(parents: &[usize], mut node: usize) -> Vec<usize> {
    let mut v = vec![node];
    while parents[node] != usize::MAX {
        node = parents[node];
        v.push(node);
    }
    v.reverse();
    v
}

#[test]
fn a_token_tree_pass_gives_every_branch_the_logits_it_would_get_alone_and_compacts_exactly() {
    use ws_runtime::config::{Arch, LocalLayers};
    let base_cfg = Config {
        layers: 3,
        ..tiny_config()
    };
    let variants = [
        ("plain", base_cfg.clone()),
        (
            "sliding window",
            Config {
                arch: Arch {
                    sliding_window: Some(6),
                    local_layers: LocalLayers::AllButEvery(2),
                    ..Arch::default()
                },
                ..base_cfg.clone()
            },
        ),
        (
            "single kv head",
            Config {
                kv_heads: 1,
                ..base_cfg.clone()
            },
        ),
        (
            "interleaved rope",
            Config {
                rope_interleaved: true,
                ..base_cfg.clone()
            },
        ),
    ];
    for (label, cfg) in variants {
        let model = random_tensors(&cfg, 41, Scheme::Hf).model(None, 2);
        for fmt in [
            KvFormat::F32,
            KvFormat::Q8_0,
            KvFormat::Q4_0,
            KvFormat::Fp8E4M3,
            KvFormat::Fp8E5M2,
            KvFormat::Tiled,
            KvFormat::Q5_0,
            KvFormat::F16,
            KvFormat::PerLayer(&[KvFormat::Q4_0, KvFormat::F32, KvFormat::Q8_0]),
        ] {
            // 70 cached positions: the tree's own entries straddle a 64-position block boundary
            let ctx = prompt(70, cfg.vocab, 12);
            let (toks, parents) = sample_tree(cfg.vocab, 3);
            let mut cache = KvCache::new(&cfg, fmt);
            model.forward(&ctx, &mut cache, Want::None).unwrap();
            let tree_logits = model.forward_tree(&toks, &parents, &mut cache).unwrap();
            assert_eq!(cache.len(), ctx.len() + toks.len());
            for (node, got) in tree_logits.iter().enumerate() {
                let path: Vec<u32> = branch_of(&parents, node).iter().map(|i| toks[*i]).collect();
                let mut alone = KvCache::new(&cfg, fmt);
                model.forward(&ctx, &mut alone, Want::None).unwrap();
                let want = model
                    .forward(&path, &mut alone, Want::Last)
                    .unwrap()
                    .remove(0);
                assert_eq!(
                    *got, want,
                    "{label} {fmt:?}: node {node} equals its branch run alone, bit for bit"
                );
            }
            // the lazy head gives the same rows whether asked for singly, in a group or in another order
            let mut again = KvCache::new(&cfg, fmt);
            model.forward(&ctx, &mut again, Want::None).unwrap();
            let mut pass = model
                .forward_tree_lazy(&toks, &parents, &mut again)
                .unwrap();
            assert_eq!(pass.len(), toks.len());
            for node in [6usize, 0, 3, 8] {
                assert_eq!(
                    pass.logits(&[node]).remove(0),
                    tree_logits[node],
                    "{label} {fmt:?}: lazy node {node}"
                );
            }
            assert_eq!(
                pass.logits(&[5, 2]),
                vec![tree_logits[5].clone(), tree_logits[2].clone()]
            );
            // keep the branch 0 → 4 → 5 → 6 and continue from it
            let kept = [0usize, 4, 5, 6];
            cache.keep_path(ctx.len(), &kept);
            assert_eq!(cache.len(), ctx.len() + kept.len());
            let next = prompt(3, cfg.vocab, 99);
            let mut cold = KvCache::new(&cfg, fmt);
            let path: Vec<u32> = kept.iter().map(|i| toks[*i]).collect();
            model
                .forward(&[ctx.clone(), path].concat(), &mut cold, Want::None)
                .unwrap();
            assert_eq!(
                model.forward(&next, &mut cache, Want::All).unwrap(),
                model.forward(&next, &mut cold, Want::All).unwrap(),
                "{label} {fmt:?}: after compaction the cache equals a cold run of the branch"
            );
        }
    }
}

#[test]
fn malformed_trees_are_refused_not_run() {
    let cfg = tiny_config();
    let model = random_tensors(&cfg, 5, Scheme::Hf).model(None, 1);
    let mut cache = KvCache::new(&cfg, KvFormat::F32);
    assert!(
        model
            .forward_tree(&[1, 2], &[usize::MAX], &mut cache)
            .is_err(),
        "length mismatch"
    );
    assert!(
        model
            .forward_tree(&[1, 2], &[usize::MAX, 1], &mut cache)
            .is_err(),
        "a parent must precede its child"
    );
    assert!(
        model
            .forward_tree(&[1, 2], &[usize::MAX, 5], &mut cache)
            .is_err()
    );
    assert!(
        model
            .forward_tree(&[1, cfg.vocab as u32], &[usize::MAX, 0], &mut cache)
            .is_err(),
        "token out of vocabulary"
    );
    assert_eq!(cache.len(), 0, "a refused tree leaves nothing behind");
    assert!(model.forward_tree(&[], &[], &mut cache).unwrap().is_empty());
}

#[test]
fn lookahead_decoding_emits_exactly_the_plain_tokens_greedy_and_sampled() {
    use ws_spec::lookahead::{Lookahead, LookaheadConfig};
    let cfg = Config {
        layers: 3,
        ..tiny_config()
    };
    let model = Arc::new(random_tensors(&cfg, 23, Scheme::Hf).model(None, 2));
    let samplers = [
        SamplerConfig::greedy(),
        SamplerConfig {
            temperature: 0.9,
            top_k: 20,
            top_p: 0.95,
            repetition_penalty: 1.0,
            seed: 5,
        },
        SamplerConfig {
            temperature: 0.7,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.3,
            seed: 11,
        },
    ];
    let mut tokens_per_pass_best = 0.0f64;
    for fmt in [
        KvFormat::F32,
        KvFormat::Q8_0,
        KvFormat::Q4_0,
        KvFormat::Fp8E4M3,
        KvFormat::Fp8E5M2,
        KvFormat::Tiled,
        KvFormat::Q5_0,
        KvFormat::F16,
        KvFormat::PerLayer(&[KvFormat::Q4_0, KvFormat::F32, KvFormat::Q8_0]),
    ] {
        for sc in &samplers {
            for (seed, la_cfg) in [
                (1u64, LookaheadConfig::default()),
                (
                    2,
                    LookaheadConfig {
                        window: 6,
                        ngram: 3,
                        candidates: 6,
                        min_gain: 0.0,
                        ..LookaheadConfig::default()
                    },
                ),
                (
                    3,
                    LookaheadConfig {
                        window: 0,
                        ngram: 2,
                        candidates: 4,
                        min_gain: 0.0,
                        ..LookaheadConfig::default()
                    },
                ),
                (
                    4,
                    LookaheadConfig {
                        window: 3,
                        ngram: 4,
                        candidates: 3,
                        ..LookaheadConfig::default()
                    },
                ),
            ] {
                let p = prompt(11, cfg.vocab, seed);
                let params = GenParams {
                    max_new: 70,
                    stop: vec![],
                };
                let mut plain = Engine::new(model.clone(), fmt);
                let want = plain
                    .generate(&p, &params, &mut Sampler::new(sc.clone()))
                    .unwrap();
                let mut fast = Engine::new(model.clone(), fmt);
                let got = fast
                    .generate_lookahead(
                        &p,
                        &params,
                        &mut Sampler::new(sc.clone()),
                        &mut Lookahead::new(la_cfg),
                    )
                    .unwrap();
                assert_eq!(
                    got, want,
                    "{fmt:?} {sc:?} seed {seed}: lookahead decoding changes nothing but the pass count"
                );
                assert_eq!(fast.stats.generated, want.len());
                assert_eq!(
                    fast.cache().len(),
                    plain.cache().len(),
                    "the cache ends in the same state"
                );
                tokens_per_pass_best = tokens_per_pass_best
                    .max(got.len() as f64 / (fast.stats.forwards.max(1)) as f64);
            }
        }
    }
    println!("best tokens per pass: {tokens_per_pass_best:.2}");
}

#[test]
fn lookahead_decoding_honours_stop_tokens_limits_and_a_full_context() {
    use ws_spec::lookahead::{Lookahead, LookaheadConfig};
    let cfg = Config {
        max_seq: 40,
        ..tiny_config()
    };
    let model = Arc::new(random_tensors(&cfg, 31, Scheme::Hf).model(None, 1));
    let p = prompt(9, cfg.vocab, 8);
    let free = Engine::new(model.clone(), KvFormat::F32)
        .generate(
            &p,
            &GenParams {
                max_new: 25,
                stop: vec![],
            },
            &mut Sampler::new(SamplerConfig::greedy()),
        )
        .unwrap();
    // a stop token in the middle of the plain output ends both runs at the same place
    let stop = free[7];
    let params = GenParams {
        max_new: 25,
        stop: vec![stop],
    };
    let want = Engine::new(model.clone(), KvFormat::F32)
        .generate(&p, &params, &mut Sampler::new(SamplerConfig::greedy()))
        .unwrap();
    let mut e = Engine::new(model.clone(), KvFormat::F32);
    let got = e
        .generate_lookahead(
            &p,
            &params,
            &mut Sampler::new(SamplerConfig::greedy()),
            &mut Lookahead::new(LookaheadConfig::default()),
        )
        .unwrap();
    assert_eq!(got, want);
    assert!(got.len() <= 8 && got.last() == Some(&stop));
    // the cache is left consistent, so the conversation continues exactly like a plain one
    let mut again = p.clone();
    again.extend(&got);
    again.push(free[0]);
    let a = e
        .generate(
            &again,
            &GenParams {
                max_new: 5,
                stop: vec![],
            },
            &mut Sampler::new(SamplerConfig::greedy()),
        )
        .unwrap();
    let b = Engine::new(model.clone(), KvFormat::F32)
        .generate(
            &again,
            &GenParams {
                max_new: 5,
                stop: vec![],
            },
            &mut Sampler::new(SamplerConfig::greedy()),
        )
        .unwrap();
    assert_eq!(a, b);
    // a token budget that ends mid-tree
    for max_new in [1, 2, 3, 6] {
        let w = Engine::new(model.clone(), KvFormat::F32)
            .generate(
                &p,
                &GenParams {
                    max_new,
                    stop: vec![],
                },
                &mut Sampler::new(SamplerConfig::greedy()),
            )
            .unwrap();
        let g = Engine::new(model.clone(), KvFormat::F32)
            .generate_lookahead(
                &p,
                &GenParams {
                    max_new,
                    stop: vec![],
                },
                &mut Sampler::new(SamplerConfig::greedy()),
                &mut Lookahead::new(LookaheadConfig::default()),
            )
            .unwrap();
        assert_eq!(g, w, "max_new {max_new}");
    }
    // running into the end of the context: both stop at the same length
    let long = GenParams {
        max_new: 1000,
        stop: vec![],
    };
    let w = Engine::new(model.clone(), KvFormat::F32)
        .generate(&p, &long, &mut Sampler::new(SamplerConfig::greedy()))
        .unwrap();
    let g = Engine::new(model.clone(), KvFormat::F32)
        .generate_lookahead(
            &p,
            &long,
            &mut Sampler::new(SamplerConfig::greedy()),
            &mut Lookahead::new(LookaheadConfig::default()),
        )
        .unwrap();
    assert_eq!(g, w);
}

#[test]
fn a_measured_kv_plan_fits_its_budget_and_beats_the_uniform_format_of_the_same_size() {
    let cfg = Config {
        layers: 4,
        max_seq: 256,
        head_dim: 32,
        ..tiny_config()
    };
    let model = random_tensors(&cfg, 31, Scheme::Hf).model(None, 1);
    let sample = prompt(100, cfg.vocab, 3);
    let bytes = |f: KvFormat| {
        let mut c = KvCache::new(&cfg, f);
        model
            .forward(&prompt(200, cfg.vocab, 8), &mut c, Want::None)
            .unwrap();
        c.bytes() as u64
    };
    let full = |f: KvFormat| bytes(f) * cfg.max_seq as u64 / 200;
    let (q4, q8) = (full(KvFormat::Q4_0), full(KvFormat::Q8_0));
    let budget = (q4 + q8) / 2;
    let plan = ws_runtime::kv::plan(&model, &sample, budget).unwrap();
    assert!(full(plan) <= budget, "{plan:?}");
    assert!(full(plan) > q4, "spare memory is used: {plan:?}");
    let error = |f: KvFormat| {
        let toks = prompt(120, cfg.vocab, 4);
        let run = |f| {
            model
                .forward(&toks, &mut KvCache::new(&cfg, f), Want::Last)
                .unwrap()
                .remove(0)
        };
        let (a, b) = (run(KvFormat::F32), run(f));
        a.iter()
            .zip(&b)
            .map(|(x, y)| ((x - y) as f64).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let (planned, uniform) = (error(plan), error(KvFormat::Q4_0));
    eprintln!("logit error: plan {planned:.4}, all Q4_0 {uniform:.4}; {plan:?}");
    assert!(planned < uniform);
    assert!(ws_runtime::kv::plan(&model, &sample, q4 / 2).is_err());
}
