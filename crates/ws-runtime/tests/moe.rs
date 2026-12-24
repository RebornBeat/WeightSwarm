//! Mixture-of-experts models through the provider: every checkpoint layout, quantized stacked
//! experts, and experts streamed on demand.

use std::sync::Arc;
use ws_core::builder::{ImportOptions, import_path};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_quant::formats::Format;
use ws_runtime::config::{Arch, Moe, MoeLayout};
use ws_runtime::gguf::{Value, writer};
use ws_runtime::loader::{LoadOptions, Scheme, load_model, load_streamed_moe};
use ws_runtime::testing::{TensorSet, random_tensors, tiny_config};
use ws_runtime::{Config, KvCache, KvFormat, Want};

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

fn cfg(layout: MoeLayout, ff: usize, shared: Option<usize>) -> Config {
    let layers = 4;
    let moe = Moe {
        alias: Vec::new(),
        experts: 6,
        top_k: 2,
        norm_topk: true,
        expert_ff: ff,
        shared_ff: shared,
        shared_gated: shared.is_some(),
        gate: Default::default(),
        scale: 1.0,
        layout,
        layers: (0..layers).map(|i| i != 1).collect(),
    };
    Config {
        layers,
        ffn: 40,
        arch: Arch {
            moe: Some(moe),
            ..Arch::default()
        },
        ..tiny_config()
    }
}

fn toks(n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + 11) % 90) as u32).collect()
}

fn logits(m: &ws_runtime::Model, t: &[u32]) -> Vec<Vec<f32>> {
    m.forward(t, &mut KvCache::new(&m.cfg, KvFormat::F32), Want::All)
        .unwrap()
}

fn store_with(set_bytes: Vec<u8>, file: &str) -> (tempfile::TempDir, WeightProvider) {
    let home = tempfile::tempdir().unwrap();
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let dir = home.path().join("m");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(file), set_bytes).unwrap();
    let p = provider_for(&store, &dir, "moe");
    (home, p)
}

#[tokio::test]
async fn every_hf_layout_loads_through_the_provider_exactly_like_the_in_memory_model() {
    for (name, layout, shared) in [
        ("qwen", MoeLayout::Qwen, Some(16)),
        ("mixtral", MoeLayout::Mixtral, None),
        ("granite", MoeLayout::GraniteFused, None),
    ] {
        let c = cfg(layout, 24, shared);
        let set = random_tensors(&c, 5, Scheme::Hf);
        let (_h, p) = store_with(set.safetensors("F32"), "model.safetensors");
        let loaded = load_model(
            &p,
            &c,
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
        assert_eq!(
            logits(&loaded, &toks(10)),
            logits(&direct, &toks(10)),
            "{name}"
        );
        assert!(loaded.bytes() > 0 && loaded.experts.is_some());
    }
}

#[tokio::test]
async fn ggml_stacked_experts_load_f32_and_q8_0_by_byte_range() {
    // expert tensors are [dim, ff, E] stacks, as in llama.cpp files; ff = 32 so Q8_0 blocks fit
    let c = Config {
        rope_interleaved: false,
        ..cfg(MoeLayout::Gguf, 32, None)
    };
    let set = random_tensors(&c, 6, Scheme::Gguf);
    let s = |x: &str| Value::Str(x.into());
    let meta = vec![
        ("general.architecture", s("llama")),
        ("llama.block_count", Value::U64(4)),
        ("llama.embedding_length", Value::U64(64)),
        ("llama.attention.head_count", Value::U64(4)),
        ("llama.feed_forward_length", Value::U64(40)),
    ];
    for q8 in [false, true] {
        let datas: Vec<(String, Vec<u64>, u32, Vec<u8>)> = set
            .tensors
            .iter()
            .map(|(name, shape, v)| {
                let stacked = name.contains("_exps");
                if q8 && stacked {
                    let cols = shape[0] as usize;
                    (
                        name.clone(),
                        shape.clone(),
                        8,
                        ws_quant::QuantMatrix::quantize(Format::Q8_0, v, cols, None)
                            .data
                            .to_vec(),
                    )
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
        let (_h, p) = store_with(writer::write(&meta, &ts), "m.gguf");
        let loaded = load_model(
            &p,
            &c,
            &LoadOptions {
                prepack: false,
                quantize: None,
                threads: 1,
                adapter: None,
            },
        )
        .await
        .unwrap();
        // the reference: the same weights, quantized exactly as the file stores them
        let direct = set.model(q8.then_some(Format::Q8_0), 1);
        let (a, b) = (logits(&loaded, &toks(9)), logits(&direct, &toks(9)));
        if q8 {
            // the file quantizes only the stacked experts; the reference quantizes every matrix, so compare loosely
            let spread = b.last().unwrap().iter().cloned().fold(f32::MIN, f32::max)
                - b.last().unwrap().iter().cloned().fold(f32::MAX, f32::min);
            let d = a
                .last()
                .unwrap()
                .iter()
                .zip(b.last().unwrap())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max);
            assert!(d / spread < 0.05, "relative difference {}", d / spread);
            assert!(
                loaded.experts.as_ref().unwrap().resident_bytes() * 2
                    < set
                        .model(None, 1)
                        .experts
                        .as_ref()
                        .unwrap()
                        .resident_bytes(),
                "experts stay quantized in memory"
            );
        } else {
            assert_eq!(a, b);
        }
    }
}

fn big_set() -> (Config, TensorSet) {
    let c = cfg(MoeLayout::Qwen, 24, None);
    let set = random_tensors(&c, 7, Scheme::Hf);
    (c, set)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streamed_experts_read_only_what_the_router_picks_and_never_change_the_answer() {
    let (c, set) = big_set();
    let (_h, p) = store_with(set.safetensors("F32"), "model.safetensors");
    let opts = LoadOptions {
        prepack: false,
        quantize: None,
        threads: 1,
        adapter: None,
    };
    let resident = Arc::new(load_model(&p, &c, &opts).await.unwrap());
    let expert_bytes = resident.experts.as_ref().unwrap().resident_bytes() / (3 * 6); // 3 MoE layers × 6 experts
    let total_experts = 3 * 6;

    // one token: at most top_k demand loads per MoE layer (plus the small read-ahead), far fewer than all 18
    let (m1, _l1, e1) = load_streamed_moe(&p, &c, &opts, 1 << 30, 1, 1 << 30)
        .await
        .unwrap();
    let e1 = e1.expect("a MoE model has an expert store");
    let (m1, r) = (Arc::new(m1), resident.clone());
    let t = toks(1);
    let (a, b) = tokio::task::spawn_blocking({
        let (m1, r, t) = (m1.clone(), r.clone(), t.clone());
        move || (logits(&m1, &t), logits(&r, &t))
    })
    .await
    .unwrap();
    assert_eq!(a, b);
    assert!(
        e1.loads() <= 3 * 2 + 3 * 2 && e1.loads() < total_experts,
        "one token loaded {} of {total_experts} experts",
        e1.loads()
    );

    // a long token-by-token run with room for everything: each expert is read at most once and the cache serves the rest
    let (m2, _l2, e2) = load_streamed_moe(&p, &c, &opts, 1 << 30, 1, 1 << 30)
        .await
        .unwrap();
    let e2 = e2.unwrap();
    let m2 = Arc::new(m2);
    let long = toks(40);
    let step = |m: &ws_runtime::Model, t: &[u32]| {
        let mut cache = KvCache::new(&m.cfg, KvFormat::F32);
        t.iter()
            .map(|x| m.forward(&[*x], &mut cache, Want::Last).unwrap().remove(0))
            .collect::<Vec<_>>()
    };
    let (a, b) = tokio::task::spawn_blocking({
        let (m2, r, long) = (m2.clone(), r.clone(), long.clone());
        move || (step(&m2, &long), step(&r, &long))
    })
    .await
    .unwrap();
    assert_eq!(
        a, b,
        "streaming changes where experts live, not what they compute"
    );
    assert!(
        e2.loads() <= total_experts,
        "each expert read at most once with an ample cache: {}",
        e2.loads()
    );
    assert!(
        e2.cache_stats().hit_rate() > 0.5,
        "the cache absorbs repeated routes: {:?}",
        e2.cache_stats()
    );

    // a cache that holds only two experts: answers identical, memory bounded, many more reads
    let (m3, _l3, e3) = load_streamed_moe(&p, &c, &opts, 1 << 30, 1, 2 * expert_bytes)
        .await
        .unwrap();
    let e3 = e3.unwrap();
    let m3 = Arc::new(m3);
    let a = tokio::task::spawn_blocking({
        let (m3, long) = (m3.clone(), long.clone());
        move || step(&m3, &long)
    })
    .await
    .unwrap();
    assert_eq!(a, b);
    assert!(
        e3.loads() > e2.loads(),
        "a tiny cache re-reads experts: {} vs {}",
        e3.loads(),
        e2.loads()
    );
    assert!(
        m3.experts.as_ref().unwrap().resident_bytes() <= 2 * expert_bytes + expert_bytes,
        "expert memory stays near its budget"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_ahead_fetches_the_next_layers_likely_experts() {
    let (c, set) = big_set();
    let (_h, p) = store_with(set.safetensors("F32"), "model.safetensors");
    let opts = LoadOptions {
        prepack: false,
        quantize: None,
        threads: 1,
        adapter: None,
    };
    let (m, _l, e) = load_streamed_moe(&p, &c, &opts, 1 << 30, 1, 1 << 30)
        .await
        .unwrap();
    let (m, e) = (Arc::new(m), e.unwrap());
    let long = toks(30);
    tokio::task::spawn_blocking({
        let m = m.clone();
        move || logits(&m, &long)
    })
    .await
    .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(
        e.prefetched() > 0,
        "once routes are learned, experts are fetched before they are needed ({} prefetched, {} loads)",
        e.prefetched(),
        e.loads()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn low_precision_experts_take_less_room_and_the_influential_ones_stay_exact() {
    use ws_runtime::loader::{LowExperts, load_streamed_approx};
    use ws_runtime::model::ExpertSource;
    let c = cfg(MoeLayout::Qwen, 32, None); // a width the 4-bit blocks divide
    let set = random_tensors(&c, 7, Scheme::Hf);
    let (_h, p) = store_with(set.safetensors("F32"), "model.safetensors");
    let opts = LoadOptions::default();
    let exact = Arc::new(load_model(&p, &c, &opts).await.unwrap());
    let all = exact.experts.as_ref().unwrap().resident_bytes() as u64;
    let t = toks(200);
    let run = |full_bytes: u64| {
        let (p, c, opts, t) = (p.clone(), c.clone(), opts.clone(), t.clone());
        async move {
            let low = LowExperts {
                format: ws_quant::Format::Q4_0,
                full_bytes,
            };
            let (m, _l, e) = load_streamed_approx(&p, &c, &opts, 1 << 30, 1, 1 << 30, Some(low))
                .await
                .unwrap();
            let e = e.unwrap();
            let out = tokio::task::spawn_blocking(move || {
                // twice: the first pass decides, the second uses the decision
                logits(&m, &t);
                logits(&m, &t)
            })
            .await
            .unwrap();
            (out, e.resident_bytes() as u64, e.at_full_precision())
        }
    };
    let want = tokio::task::spawn_blocking({
        let (m, t) = (exact.clone(), t.clone());
        move || logits(&m, &t)
    })
    .await
    .unwrap();
    let err = |a: &Vec<Vec<f32>>| -> f64 {
        a.iter()
            .flatten()
            .zip(want.iter().flatten())
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let (none, small, n0) = run(0).await;
    let (some, mid, n1) = run(all / 3).await;
    let (every, _, n2) = run(all * 2).await;
    assert_eq!(n0, 0);
    assert!(n1 > 0 && n1 < 18 && n2 > n1, "{n0} {n1} {n2}");
    assert!(small * 5 < all, "4-bit experts take {small} of {all} bytes");
    assert!(mid > small && mid < all, "{small} {mid} {all}");
    assert!(err(&none) > 0.0);
    assert!(err(&some) < err(&none), "{} vs {}", err(&some), err(&none));
    assert!(
        err(&every) < err(&none) * 1e-3,
        "with room for all, all are exact: {}",
        err(&every)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_session_starts_with_the_first_ones_knowledge() {
    use ws_runtime::model::ExpertSource;
    let (c, set) = big_set();
    let (_h, p) = store_with(set.safetensors("F32"), "model.safetensors");
    let opts = LoadOptions::default();
    let (m, _l, e) = load_streamed_moe(&p, &c, &opts, 1 << 30, 1, 1 << 30)
        .await
        .unwrap();
    let t = toks(60);
    tokio::task::spawn_blocking(move || logits(&m, &t))
        .await
        .unwrap();
    let learned = e.unwrap().learned().unwrap();
    let (_m, _l, e) = load_streamed_moe(&p, &c, &opts, 1 << 30, 1, 1 << 30)
        .await
        .unwrap();
    let e = e.unwrap();
    assert!(e.start_from(&learned));
    let again = e.learned().unwrap();
    for (a, b) in learned.usage.iter().zip(&again.usage) {
        let top = |u: &Vec<f64>| {
            let mut i: Vec<usize> = (0..u.len()).collect();
            i.sort_by(|x, y| u[*y].total_cmp(&u[*x]));
            i[0]
        };
        assert_eq!(top(a), top(b));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nested_experts_run_from_the_base_and_fetch_refinements_for_the_influential_ones() {
    use ws_quant::Format;
    use ws_runtime::model::ExpertSource;
    let c = cfg(MoeLayout::Qwen, 32, None);
    let set = random_tensors(&c, 7, Scheme::Hf);
    let (_h, p) = store_with(set.safetensors("F32"), "model.safetensors");
    let exact = Arc::new(load_model(&p, &c, &LoadOptions::default()).await.unwrap());
    // the artifact `quantize --format q4_0 --refine q4_0` writes: the other tensors as they are, experts in two parts
    let mut outs = Vec::new();
    for t in &p.manifest().tensors {
        let v = p.read_tensor(&t.name, Default::default()).await.unwrap();
        let raw = v.data.to_bytes().to_vec();
        let mut push = |name: String, format, data: Vec<u8>| {
            outs.push(ws_quant::gguf::OutTensor {
                name,
                shape: t.shape.clone(),
                format,
                data,
            })
        };
        if t.name.contains(".experts.") {
            let x: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let n = ws_moe::precision::NestedExpert::build(
                &x,
                t.shape[1] as usize,
                Format::Q4_0,
                Format::Q4_0,
            );
            push(t.name.clone(), Format::Q4_0, n.base.data.to_vec());
            push(
                t.name.clone() + ws_runtime::loader::REFINE,
                Format::Q4_0,
                n.refinement.data.to_vec(),
            );
        } else {
            push(t.name.clone(), Format::F32, raw);
        }
    }
    let mut file = Vec::new();
    let layout = (
        ws_core::format::LAYOUT.to_string(),
        ws_quant::gguf::Meta::Str("row-major".into()),
    );
    ws_quant::gguf::write(&mut file, &[layout], &outs).unwrap();
    let (_h2, nested) = store_with(file, "model.gguf");
    assert!(ws_runtime::loader::is_nested(&nested, &c) && !ws_runtime::loader::is_nested(&p, &c));

    let t = toks(200);
    let twice = |m: Arc<ws_runtime::Model>| {
        let t = t.clone();
        tokio::task::spawn_blocking(move || {
            logits(&m, &t);
            logits(&m, &t)
        })
    };
    let want = twice(exact).await.unwrap();
    let err = |a: &[Vec<f32>]| -> f64 {
        a.iter()
            .flatten()
            .zip(want.iter().flatten())
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let run = |budget: usize| {
        let (nested, c, twice) = (nested.clone(), c.clone(), &twice);
        async move {
            let (m, _l, e) =
                load_streamed_moe(&nested, &c, &LoadOptions::default(), 1 << 30, 1, budget)
                    .await
                    .unwrap();
            let e = e.unwrap();
            (
                twice(Arc::new(m)).await.unwrap(),
                e.at_full_precision(),
                e.resident_bytes(),
            )
        }
    };
    let base: usize = outs
        .iter()
        .filter(|t| t.name.ends_with(ws_runtime::loader::REFINE))
        .map(|t| t.data.len())
        .sum();
    let (few, n_few, _) = run(base).await;
    let (all, n_all, held) = run(base * 4).await;
    assert!(n_few > 0 && n_few < n_all, "{n_few} {n_all}");
    assert!(
        err(&all) * 3.0 < err(&few),
        "{} against {}",
        err(&all),
        err(&few)
    );
    assert!(held > base && held <= 2 * base, "{held} of {base} twice");
    // loaded whole, it uses every refinement
    let whole = Arc::new(
        load_model(&nested, &c, &LoadOptions::default())
            .await
            .unwrap(),
    );
    let whole = twice(whole).await.unwrap();
    assert!(
        err(&whole) <= err(&all) * 1.01,
        "{} against {}",
        err(&whole),
        err(&all)
    );
}

#[tokio::test]
async fn left_out_experts_are_answered_by_their_stand_ins_in_memory_and_streamed() {
    let mut c = cfg(MoeLayout::Mixtral, 24, None);
    let mut set = random_tensors(&c, 8, Scheme::Hf);
    // 4 stands in for 1 and 5: the model that holds copies of it says what is right
    for gone in [1, 5] {
        for i in 0..set.tensors.len() {
            let name = set.tensors[i].0.clone();
            let twin = name.replace(&format!(".experts.{gone}."), ".experts.4.");
            if twin != name {
                set.tensors[i].2 = set.get(&twin).to_vec();
            }
        }
    }
    let t = toks(24);
    let want = logits(&set.model(None, 1), &t);
    set.tensors
        .retain(|(n, _, _)| !n.contains(".experts.1.") && !n.contains(".experts.5."));
    let moe = c.arch.moe.as_mut().unwrap();
    moe.alias = vec![vec![0, 4, 2, 3, 4, 4]; 4];
    moe.alias[1].clear(); // the dense layer
    let (_h, p) = store_with(set.safetensors("F32"), "model.safetensors");
    let opts = LoadOptions {
        prepack: false,
        quantize: None,
        threads: 1,
        adapter: None,
    };
    let near = |got: &[Vec<f32>]| {
        for (a, b) in want.iter().flatten().zip(got.iter().flatten()) {
            assert!((a - b).abs() < 1e-4 * a.abs().max(1.0), "{a} {b}");
        }
    };
    let resident = logits(&load_model(&p, &c, &opts).await.unwrap(), &t);
    near(&resident);
    let (m, _l, _e) = load_streamed_moe(&p, &c, &opts, 1 << 30, 1, 1 << 30)
        .await
        .unwrap();
    let streamed = tokio::task::spawn_blocking(move || logits(&m, &toks(24)))
        .await
        .unwrap();
    assert_eq!(resident, streamed);
}
