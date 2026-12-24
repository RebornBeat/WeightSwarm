//! LoRA adapters stored as their own models and applied alongside a base.

use std::sync::Arc;
use ws_core::builder::{ImportOptions, import_path};
use ws_core::format::testing::{StTensor, safetensors};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_quant::formats::Format;
use ws_runtime::loader::{LoadOptions, Scheme, load_adapter, load_model, load_streamed};
use ws_runtime::lora::Lora;
use ws_runtime::testing::{TensorSet, random_tensors, tiny_config};
use ws_runtime::{KvCache, KvFormat, Want};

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

/// An adapter over q, v and down projections of every layer, as PEFT would write it.
struct Fixture {
    base: TensorSet,
    adapter_dir: std::path::PathBuf,
    merged: TensorSet,
    home: tempfile::TempDir,
}

const RANK: usize = 4;

fn fixture(extra: impl FnOnce(&mut Vec<(String, Vec<u64>, Vec<f32>)>)) -> Fixture {
    let cfg = tiny_config();
    let base = random_tensors(&cfg, 41, Scheme::Hf);
    let home = tempfile::tempdir().unwrap();
    let mut rng = Lcg(7);
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut merged = TensorSet {
        cfg: base.cfg.clone(),
        scheme: base.scheme,
        tensors: base.tensors.clone(),
    };
    let scale = 8.0 / RANK as f32; // lora_alpha 8, r 4
    for layer in 0..cfg.layers {
        for (module, rows, cols) in [
            ("self_attn.q_proj", cfg.q_dim(), cfg.dim),
            ("self_attn.v_proj", cfg.kv_dim(), cfg.dim),
            ("mlp.down_proj", cfg.dim, cfg.ffn),
        ] {
            let a: Vec<f32> = (0..RANK * cols).map(|_| rng.next() * 0.3).collect();
            let b: Vec<f32> = (0..rows * RANK).map(|_| rng.next() * 0.3).collect();
            let key = format!("model.layers.{layer}.{module}.weight");
            let dense = Lora::new(a.clone(), b.clone(), RANK, rows, cols, scale)
                .unwrap()
                .dense();
            let w = &mut merged.tensors.iter_mut().find(|t| t.0 == key).unwrap().2;
            w.iter_mut().zip(&dense).for_each(|(x, d)| *x += d);
            tensors.push((
                format!("base_model.model.model.layers.{layer}.{module}.lora_A.weight"),
                vec![RANK as u64, cols as u64],
                a,
            ));
            tensors.push((
                format!("base_model.model.model.layers.{layer}.{module}.lora_B.weight"),
                vec![rows as u64, RANK as u64],
                b,
            ));
        }
    }
    extra(&mut tensors);
    let adapter_dir = home.path().join("adapter");
    std::fs::create_dir_all(&adapter_dir).unwrap();
    let st: Vec<StTensor<'_>> = tensors
        .iter()
        .map(|(n, s, v)| StTensor {
            name: n,
            dtype: "F32",
            shape: s.clone(),
            data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        })
        .collect();
    std::fs::write(
        adapter_dir.join("adapter_model.safetensors"),
        safetensors(&st, &[]),
    )
    .unwrap();
    std::fs::write(
        adapter_dir.join("adapter_config.json"),
        r#"{"r":4,"lora_alpha":8,"peft_type":"LORA"}"#,
    )
    .unwrap();
    Fixture {
        base,
        adapter_dir,
        merged,
        home,
    }
}

fn logits(m: &ws_runtime::Model, toks: &[u32]) -> Vec<f32> {
    m.forward(toks, &mut KvCache::new(&m.cfg, KvFormat::F32), Want::Last)
        .unwrap()
        .remove(0)
}

fn diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

async fn base_provider(f: &Fixture, store: &ws_store::ObjectStore) -> WeightProvider {
    let dir = f.home.path().join("base");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), f.base.safetensors("F32")).unwrap();
    provider_for(store, &dir, "base")
}

#[tokio::test]
async fn an_adapter_changes_the_model_exactly_as_merging_its_update_would() {
    let f = fixture(|_| {});
    let store = ws_store::ObjectStore::open(f.home.path().join("store")).unwrap();
    let base = base_provider(&f, &store).await;
    let adapter = load_adapter(&provider_for(&store, &f.adapter_dir, "adapter"))
        .await
        .unwrap();
    assert_eq!(
        (adapter.rank, adapter.scale, adapter.updates.len()),
        (RANK, 2.0, 3 * tiny_config().layers)
    );
    let cfg = tiny_config();
    let plain = load_model(
        &base,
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
    let adapted = load_model(
        &base,
        &cfg,
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 2,
            adapter: Some(Arc::new(adapter)),
        },
    )
    .await
    .unwrap();
    let merged = f.merged.model(None, 1);
    let toks = [3u32, 14, 15, 9, 26];
    let (lp, la, lm) = (
        logits(&plain, &toks),
        logits(&adapted, &toks),
        logits(&merged, &toks),
    );
    assert!(
        diff(&lp, &la) > 1e-2,
        "the adapter must change the output ({})",
        diff(&lp, &la)
    );
    assert!(
        diff(&la, &lm) < 2e-3 * lm.iter().fold(1.0f32, |m, v| m.max(v.abs())),
        "side-path and merged weights agree: {}",
        diff(&la, &lm)
    );
    assert!(
        adapted.bytes() > plain.bytes(),
        "the adapter's factors are held"
    );
}

#[tokio::test]
async fn adapters_work_over_quantized_and_streamed_bases() {
    let f = fixture(|_| {});
    let store = ws_store::ObjectStore::open(f.home.path().join("store")).unwrap();
    let base = base_provider(&f, &store).await;
    let adapter = Arc::new(
        load_adapter(&provider_for(&store, &f.adapter_dir, "adapter"))
            .await
            .unwrap(),
    );
    let cfg = tiny_config();
    let toks = [5u32, 6, 7, 8];
    // quantized base: still close to the unquantized adapted model
    let opts = |q| LoadOptions {
        prepack: false,
        quantize: q,
        threads: 1,
        adapter: Some(adapter.clone()),
    };
    let exact = load_model(&base, &cfg, &opts(None)).await.unwrap();
    let q8 = load_model(&base, &cfg, &opts(Some(Format::Q8_0)))
        .await
        .unwrap();
    let spread = {
        let l = logits(&exact, &toks);
        l.iter().cloned().fold(f32::MIN, f32::max) - l.iter().cloned().fold(f32::MAX, f32::min)
    };
    assert!(diff(&logits(&exact, &toks), &logits(&q8, &toks)) / spread < 0.05);
    // streamed layers carry the adapter too, bit for bit
    let one_layer = exact.layer(0).unwrap().bytes();
    let (streamed, _) = load_streamed(&base, &cfg, &opts(None), 2 * one_layer, 1)
        .await
        .unwrap();
    let (a, b) =
        tokio::task::spawn_blocking(move || (logits(&exact, &toks), logits(&streamed, &toks)))
            .await
            .unwrap();
    assert_eq!(a, b);
}

#[tokio::test]
async fn a_mismatched_or_malformed_adapter_is_refused_with_a_reason() {
    let cfg = tiny_config();
    // an update for a layer the base does not have
    let wrong_layer = fixture(|t| {
        t.push((
            "base_model.model.model.layers.99.self_attn.q_proj.lora_A.weight".into(),
            vec![RANK as u64, cfg.dim as u64],
            vec![0.0; RANK * cfg.dim],
        ));
        t.push((
            "base_model.model.model.layers.99.self_attn.q_proj.lora_B.weight".into(),
            vec![cfg.q_dim() as u64, RANK as u64],
            vec![0.0; cfg.q_dim() * RANK],
        ));
    });
    let store = ws_store::ObjectStore::open(wrong_layer.home.path().join("store")).unwrap();
    let base = base_provider(&wrong_layer, &store).await;
    let ad = Arc::new(
        load_adapter(&provider_for(&store, &wrong_layer.adapter_dir, "ad1"))
            .await
            .unwrap(),
    );
    let err = load_model(
        &base,
        &cfg,
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: Some(ad),
        },
    )
    .await
    .err()
    .expect("refused");
    assert!(
        err.to_string().contains("layers.99") && err.to_string().contains("not a layer matrix"),
        "{err}"
    );

    // wrong dimensions
    let wrong_dims = fixture(|t| {
        let i = t
            .iter()
            .position(|x| x.0.ends_with("layers.0.self_attn.q_proj.lora_A.weight"))
            .unwrap();
        t[i].1 = vec![RANK as u64, 7];
        t[i].2 = vec![0.0; RANK * 7];
    });
    let store = ws_store::ObjectStore::open(wrong_dims.home.path().join("store")).unwrap();
    let base = base_provider(&wrong_dims, &store).await;
    let ad = Arc::new(
        load_adapter(&provider_for(&store, &wrong_dims.adapter_dir, "ad2"))
            .await
            .unwrap(),
    );
    let err = load_model(
        &base,
        &cfg,
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: Some(ad),
        },
    )
    .await
    .err()
    .expect("refused");
    assert!(
        err.to_string().contains("q_proj") && err.to_string().contains("base tensor"),
        "{err}"
    );

    // only half of a pair
    let half = fixture(|t| t.retain(|x| !x.0.ends_with("layers.1.mlp.down_proj.lora_B.weight")));
    let store = ws_store::ObjectStore::open(half.home.path().join("store")).unwrap();
    let err = load_adapter(&provider_for(&store, &half.adapter_dir, "ad3"))
        .await
        .expect_err("refused");
    assert!(
        err.to_string().contains("only one of lora_A / lora_B"),
        "{err}"
    );

    // no config
    let nocfg = fixture(|_| {});
    std::fs::remove_file(nocfg.adapter_dir.join("adapter_config.json")).unwrap();
    let store = ws_store::ObjectStore::open(nocfg.home.path().join("store")).unwrap();
    let err = load_adapter(&provider_for(&store, &nocfg.adapter_dir, "ad4"))
        .await
        .expect_err("refused");
    assert!(err.to_string().contains("adapter_config.json"), "{err}");
}

#[tokio::test]
async fn merging_on_load_gives_the_same_model_without_the_per_token_cost() {
    let f = fixture(|_| {});
    let store = ws_store::ObjectStore::open(f.home.path().join("store")).unwrap();
    let base = base_provider(&f, &store).await;
    let adapter = load_adapter(&provider_for(&store, &f.adapter_dir, "adapter"))
        .await
        .unwrap();
    let cfg = tiny_config();
    let toks = [3u32, 14, 15, 9, 26];
    let side = load_model(
        &base,
        &cfg,
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: Some(Arc::new(adapter.clone())),
        },
    )
    .await
    .unwrap();
    let folded = load_model(
        &base,
        &cfg,
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: Some(Arc::new(adapter.clone().merged())),
        },
    )
    .await
    .unwrap();
    let plain = load_model(
        &base,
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
    let (ls, lf, lp) = (
        logits(&side, &toks),
        logits(&folded, &toks),
        logits(&plain, &toks),
    );
    let scale = ls.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    assert!(
        diff(&ls, &lf) < 1e-4 * scale,
        "merged ≈ side path: {}",
        diff(&ls, &lf)
    );
    assert!(diff(&lp, &lf) > 1e-2, "and it differs from the base");
    assert!(
        folded.bytes() <= side.bytes() + 4 * cfg.layers * cfg.dim * cfg.dim * 3,
        "no adapter factors stay resident beyond the widened matrices"
    );
    // merging into a quantized load re-quantizes the merged layer
    let q = load_model(
        &base,
        &cfg,
        &LoadOptions {
            prepack: false,
            quantize: Some(Format::Q8_0),
            threads: 1,
            adapter: Some(Arc::new(adapter.merged())),
        },
    )
    .await
    .unwrap();
    assert!(diff(&logits(&q, &toks), &lf) < 0.05 * scale);
}
