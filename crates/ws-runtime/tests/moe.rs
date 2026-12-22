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
        experts: 6,
        top_k: 2,
        norm_topk: true,
        expert_ff: ff,
        shared_ff: shared,
        shared_gated: shared.is_some(),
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
