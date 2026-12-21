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
/// `Vec<Vec<f32>>` matrices. Returns logits per position.
fn reference_logits(set: &TensorSet, tokens: &[u32]) -> Vec<Vec<f32>> {
    let c = &set.cfg;
    let n = set.scheme.names();
    let mv = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> { (0..rows).map(|r| (0..cols).map(|k| w[r * cols + k] * x[k]).sum()).collect() };
    let norm = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        x.iter().zip(w).map(|(v, w)| v / (ms + c.norm_eps).sqrt() * w).collect()
    };
    let rope = |v: &mut [f32], heads: usize, pos: usize| {
        for h in 0..heads {
            for i in 0..c.head_dim / 2 {
                let theta = pos as f32 * c.rope_theta.powf(-2.0 * i as f32 / c.head_dim as f32);
                let (a, b) = if c.rope_interleaved { (2 * i, 2 * i + 1) } else { (i, i + c.head_dim / 2) };
                let (x0, x1) = (v[h * c.head_dim + a], v[h * c.head_dim + b]);
                v[h * c.head_dim + a] = x0 * theta.cos() - x1 * theta.sin();
                v[h * c.head_dim + b] = x0 * theta.sin() + x1 * theta.cos();
            }
        }
    };
    let mut x: Vec<Vec<f32>> = tokens.iter().map(|t| set.get(n.embed)[*t as usize * c.dim..(*t as usize + 1) * c.dim].to_vec()).collect();
    for li in 0..c.layers {
        let g = |s: &str| set.get(&n.layer(li, s)).to_vec();
        let (wq, wk, wv, wo, wg, wu, wd) = (g(n.q), g(n.k), g(n.v), g(n.o), g(n.gate), g(n.up), g(n.down));
        let (an, fnw) = (g(n.attn_norm), g(n.ffn_norm));
        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for (pos, xi) in x.iter().enumerate() {
            let h = norm(xi, &an);
            let (mut q, mut k, v) = (mv(&wq, c.q_dim(), c.dim, &h), mv(&wk, c.kv_dim(), c.dim, &h), mv(&wv, c.kv_dim(), c.dim, &h));
            rope(&mut q, c.heads, pos);
            rope(&mut k, c.kv_heads, pos);
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        for pos in 0..x.len() {
            let mut att = vec![0.0f32; c.q_dim()];
            for h in 0..c.heads {
                let kvh = h / (c.heads / c.kv_heads);
                let mut sc: Vec<f32> = (0..=pos).map(|t| (0..c.head_dim).map(|d| qs[pos][h * c.head_dim + d] * ks[t][kvh * c.head_dim + d]).sum::<f32>() / (c.head_dim as f32).sqrt()).collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = sc.iter_mut().map(|s| (*s - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for d in 0..c.head_dim {
                    att[h * c.head_dim + d] = (0..=pos).map(|t| e[t] / z * vs[t][kvh * c.head_dim + d]).sum();
                }
            }
            let o = mv(&wo, c.dim, c.q_dim(), &att);
            for (a, b) in x[pos].iter_mut().zip(&o) {
                *a += b;
            }
            let h = norm(&x[pos], &fnw);
            let (gt, up) = (mv(&wg, c.ffn, c.dim, &h), mv(&wu, c.ffn, c.dim, &h));
            let act: Vec<f32> = gt.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let d = mv(&wd, c.dim, c.ffn, &act);
            for (a, b) in x[pos].iter_mut().zip(&d) {
                *a += b;
            }
        }
    }
    let fnorm = set.get(n.final_norm).to_vec();
    let out = if c.tie_embeddings { set.get(n.embed).to_vec() } else { set.get(n.output).to_vec() };
    x.iter().map(|xi| mv(&out, c.vocab, c.dim, &norm(xi, &fnorm))).collect()
}

fn provider_for(store: &ws_store::ObjectStore, dir: &std::path::Path, name: &str) -> WeightProvider {
    let mut sink = ws_store::StoreSink(store);
    let opts = ImportOptions { name: name.into(), revision: "1".into(), license: None, source: None, created_unix: 1, base: None };
    let imp = import_path(dir, &opts, &mut sink).unwrap();
    WeightProvider::new(imp.manifest, ws_store::local_sources(store).unwrap(), Some(store.clone()), ProviderConfig::default()).unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn prompt(n: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % vocab as u64) as u32
        })
        .collect()
}

#[test]
fn the_cached_forward_pass_matches_the_naive_reference_for_both_layouts_and_gqa() {
    for (scheme, interleaved, kv_heads) in [(Scheme::Hf, false, 2), (Scheme::Gguf, true, 2), (Scheme::Hf, false, 4), (Scheme::Hf, false, 1)] {
        let cfg = Config { rope_interleaved: interleaved, kv_heads, ..tiny_config() };
        let set = random_tensors(&cfg, 7, scheme);
        let model = set.model(None, 1);
        let toks = prompt(12, cfg.vocab, 3);
        let mut cache = KvCache::new(&cfg, KvFormat::F32);
        let got = model.forward(&toks, &mut cache, Want::All).unwrap();
        let want = reference_logits(&set, &toks);
        assert_eq!(got.len(), toks.len());
        for (p, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(max_abs_diff(g, w) < 2e-3, "{scheme:?} kv_heads={kv_heads} position {p}: {}", max_abs_diff(g, w));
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
        assert_eq!(l, all[i], "token-by-token and batched decoding are bit-identical at {i}");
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
    let cfg = Config { head_dim: 32, dim: 128, heads: 4, kv_heads: 2, ffn: 256, ..tiny_config() };
    let set = random_tensors(&cfg, 21, Scheme::Hf);
    let toks = prompt(16, cfg.vocab, 9);
    let run = |model: &ws_runtime::Model, kv| {
        let mut c = KvCache::new(&cfg, kv);
        let l = model.forward(&toks, &mut c, Want::Last).unwrap().remove(0);
        (l, c.bytes())
    };
    let exact_model = set.model(None, 1);
    let (exact, exact_kv) = run(&exact_model, KvFormat::F32);
    let spread = exact.iter().cloned().fold(f32::MIN, f32::max) - exact.iter().cloned().fold(f32::MAX, f32::min);
    // random weights have no structure for quantization to exploit, so the bounds are loose;
    // what must hold is that error grows as precision falls and stays well inside the logit spread
    let mut last = 0.0;
    for (fmt, tol) in [(Format::Q8_0, 0.02), (Format::Q5_0, 0.3), (Format::Q4_0, 0.6)] {
        let q = set.model(Some(fmt), 1);
        assert!(q.bytes() < exact_model.bytes(), "{fmt:?} must shrink the model");
        let (l, _) = run(&q, KvFormat::F32);
        let rel = max_abs_diff(&l, &exact) / spread;
        assert!(rel < tol && rel >= last, "{fmt:?}: relative logit error {rel} (previous {last})");
        last = rel;
    }
    let (lq, q8_kv) = run(&exact_model, KvFormat::Q8_0);
    assert!(max_abs_diff(&lq, &exact) / spread < 0.03, "8-bit KV barely moves the logits: {}", max_abs_diff(&lq, &exact) / spread);
    assert!(q8_kv * 3 < exact_kv, "{q8_kv} vs {exact_kv}");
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
    let params = GenParams { max_new: 40, stop: vec![] };
    let mut plain = Engine::new(model.clone(), KvFormat::F32);
    let want = plain.generate(&p, &params, &mut Sampler::new(SamplerConfig::greedy())).unwrap();
    assert_eq!(want.len(), 40);

    let mut spec = Engine::new(model.clone(), KvFormat::F32);
    let got = spec.generate_speculative(&p, &params, &mut Sampler::new(SamplerConfig::greedy()), &mut NgramDrafter::default(), 4).unwrap();
    assert_eq!(got, want, "exact verification means identical output");
    assert!(spec.stats.drafted > 0, "the drafter must have proposed something");
    assert!(spec.stats.forwards <= plain.stats.forwards, "speculation never costs extra passes: {} vs {}", spec.stats.forwards, plain.stats.forwards);

    // a draft *model*: a slightly different network drafting for the target
    let draft_set = random_tensors(&cfg, 31, Scheme::Hf);
    let mut noisy = draft_set;
    for (_, _, v) in noisy.tensors.iter_mut() {
        v.iter_mut().enumerate().for_each(|(i, x)| *x *= 1.0 + 0.02 * ((i % 7) as f32 - 3.0) / 3.0);
    }
    let lm = ModelLm::new(Arc::new(noisy.model(None, 1)), SamplerConfig::greedy());
    let mut drafter = ModelDrafter { model: lm, label: "noisy-copy".into() };
    let mut spec2 = Engine::new(model.clone(), KvFormat::F32);
    let got2 = spec2.generate_speculative(&p, &params, &mut Sampler::new(SamplerConfig::greedy()), &mut drafter, 3).unwrap();
    assert_eq!(got2, want);
    assert!(spec2.stats.accepted * 2 > spec2.stats.drafted, "a near-identical draft model should be accepted most of the time: {:?}", spec2.stats);
    assert!(spec2.stats.forwards < plain.stats.forwards, "and that must save target passes: {:?}", spec2.stats);
}

#[test]
fn sampled_speculative_decoding_preserves_the_output_distribution() {
    // first-token distribution under plain sampling vs speculative sampling
    let cfg = Config { vocab: 24, dim: 32, layers: 1, heads: 2, kv_heads: 2, head_dim: 16, ffn: 48, ..tiny_config() };
    let set = random_tensors(&cfg, 41, Scheme::Hf);
    let model = Arc::new(set.model(None, 1));
    let p = vec![3, 5, 3, 5, 3];
    let scfg = |seed| SamplerConfig { temperature: 1.0, top_k: 0, top_p: 1.0, repetition_penalty: 1.0, seed };
    let (mut plain, mut spec) = (vec![0usize; 24], vec![0usize; 24]);
    let params = GenParams { max_new: 2, stop: vec![] };
    let n = 6000;
    for i in 0..n {
        let mut e = Engine::new(model.clone(), KvFormat::F32);
        let t = e.generate(&p, &params, &mut Sampler::new(scfg(i as u64 + 1))).unwrap();
        plain[t[1] as usize] += 1;
        let mut e = Engine::new(model.clone(), KvFormat::F32);
        let t = e.generate_speculative(&p, &params, &mut Sampler::new(scfg(1_000_000 + i as u64)), &mut NgramDrafter::default(), 3).unwrap();
        spec[t[1] as usize] += 1;
    }
    // compare second-token histograms (the position where a draft can be accepted or rejected)
    let tv: f64 = plain.iter().zip(&spec).map(|(a, b)| (*a as f64 - *b as f64).abs() / n as f64).sum::<f64>() / 2.0;
    assert!(tv < 0.05, "total-variation distance {tv}");
}

#[test]
fn a_chat_turn_reuses_the_cached_prefix_and_gives_the_same_answer() {
    let cfg = tiny_config();
    let model = Arc::new(random_tensors(&cfg, 51, Scheme::Hf).model(None, 1));
    let params = GenParams { max_new: 8, stop: vec![] };
    let first = prompt(20, cfg.vocab, 6);
    let mut e = Engine::new(model.clone(), KvFormat::F32);
    let a = e.generate(&first, &params, &mut Sampler::new(SamplerConfig::greedy())).unwrap();
    // next turn = previous context + the reply + new user tokens
    let mut second = first.clone();
    second.extend(&a);
    second.extend(prompt(5, cfg.vocab, 8));
    let before = e.stats.forwards;
    let b = e.generate(&second, &params, &mut Sampler::new(SamplerConfig::greedy())).unwrap();
    assert!(e.stats.reused_prefix >= 20 + a.len() - 1, "reused {}", e.stats.reused_prefix);
    let mut fresh = Engine::new(model, KvFormat::F32);
    assert_eq!(b, fresh.generate(&second, &params, &mut Sampler::new(SamplerConfig::greedy())).unwrap(), "prefix reuse must not change the answer");
    assert!(e.stats.forwards > before);
}

#[test]
fn stop_tokens_context_limits_and_bad_input_are_handled() {
    let cfg = Config { max_seq: 24, ..tiny_config() };
    let model = Arc::new(random_tensors(&cfg, 61, Scheme::Hf).model(None, 1));
    let mut e = Engine::new(model.clone(), KvFormat::F32);
    let free = e.generate(&[1, 2, 3], &GenParams { max_new: 10, stop: vec![] }, &mut Sampler::new(SamplerConfig::greedy())).unwrap();
    let stop_at = free[3];
    let first_hit = free.iter().position(|t| *t == stop_at).unwrap();
    let mut e2 = Engine::new(model.clone(), KvFormat::F32);
    let cut = e2.generate(&[1, 2, 3], &GenParams { max_new: 10, stop: vec![stop_at] }, &mut Sampler::new(SamplerConfig::greedy())).unwrap();
    assert_eq!(cut, free[..=first_hit], "generation ends right after the stop token");
    // the context window bounds generation instead of erroring
    let mut e3 = Engine::new(model.clone(), KvFormat::F32);
    let long = e3.generate(&[1, 2, 3], &GenParams { max_new: 1000, stop: vec![] }, &mut Sampler::new(SamplerConfig::greedy())).unwrap();
    assert!(long.len() <= 24 - 3 && long.len() >= 19, "{}", long.len());
    assert!(e3.generate(&[], &GenParams { max_new: 1, stop: vec![] }, &mut Sampler::new(SamplerConfig::greedy())).is_err());
    let mut c = KvCache::new(&cfg, KvFormat::F32);
    assert!(model.forward(&[9999], &mut c, Want::Last).is_err(), "out-of-vocabulary token");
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
    assert_eq!((inferred.vocab, inferred.dim, inferred.layers, inferred.kv_heads, inferred.ffn, inferred.head_dim), (cfg.vocab, cfg.dim, cfg.layers, cfg.kv_heads, cfg.ffn, cfg.head_dim));
    assert!(Config::infer(provider.manifest(), None).is_err(), "heads cannot be derived from weights");

    let streamed = load_model(&provider, &inferred, &LoadOptions { quantize: None, threads: 2 }).await.unwrap();
    let direct = set.model(None, 1);
    let toks = prompt(9, cfg.vocab, 2);
    let (mut c1, mut c2) = (KvCache::new(&cfg, KvFormat::F32), KvCache::new(&cfg, KvFormat::F32));
    assert_eq!(streamed.forward(&toks, &mut c1, Want::All).unwrap(), direct.forward(&toks, &mut c2, Want::All).unwrap());

    // quantize-on-load shrinks it; an F16 file loads and stays close
    let q8 = load_model(&provider, &inferred, &LoadOptions { quantize: Some(Format::Q8_0), threads: 1 }).await.unwrap();
    assert!(q8.bytes() < streamed.bytes());
    let mut c3 = KvCache::new(&cfg, KvFormat::F32);
    let lq = q8.forward(&toks, &mut c3, Want::Last).unwrap().remove(0);
    let mut c4 = KvCache::new(&cfg, KvFormat::F32);
    let le = streamed.forward(&toks, &mut c4, Want::Last).unwrap().remove(0);
    assert!(max_abs_diff(&lq, &le) < 0.5);
}

#[tokio::test]
async fn gguf_style_tensors_are_recognised_and_missing_ones_reported() {
    let cfg = Config { rope_interleaved: true, ..tiny_config() };
    let set = random_tensors(&cfg, 81, Scheme::Gguf);
    let home = tempfile::tempdir().unwrap();
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let src = home.path().join("m");
    std::fs::create_dir_all(&src).unwrap();
    // a safetensors file that uses ggml tensor *names* and ggml's dimension order
    std::fs::write(src.join("model.safetensors"), set.safetensors("F32")).unwrap();
    let provider = provider_for(&store, &src, "g");
    let inferred = Config::infer(provider.manifest(), Some(cfg.heads)).unwrap();
    assert!(inferred.rope_interleaved, "ggml naming implies the interleaved rope layout");
    let model = load_model(&provider, &inferred, &LoadOptions { quantize: None, threads: 1 }).await.unwrap();
    let toks = prompt(6, cfg.vocab, 1);
    let mut c = KvCache::new(&cfg, KvFormat::F32);
    let got = model.forward(&toks, &mut c, Want::All).unwrap();
    let want = reference_logits(&set, &toks);
    assert!(got.iter().zip(&want).all(|(g, w)| max_abs_diff(g, w) < 2e-3));

    // a model with a layer removed reports exactly what is missing
    let mut broken = random_tensors(&tiny_config(), 82, Scheme::Hf);
    broken.tensors.retain(|t| t.0 != "model.layers.1.mlp.up_proj.weight");
    let dir2 = home.path().join("b");
    std::fs::create_dir_all(&dir2).unwrap();
    std::fs::write(dir2.join("model.safetensors"), broken.safetensors("F32")).unwrap();
    let p2 = provider_for(&store, &dir2, "b");
    let c2 = Config { layers: 3, ..tiny_config() };
    let err = load_model(&p2, &c2, &LoadOptions::default()).await.err().expect("must fail");
    assert!(err.to_string().contains("model.layers.1.mlp.up_proj.weight"), "{err}");
}
