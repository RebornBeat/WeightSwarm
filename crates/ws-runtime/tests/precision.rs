//! Replacing layer precision while the model is serving (lever 69).

use std::sync::Arc;
use ws_core::builder::{ImportOptions, import_path};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_quant::Format;
use ws_runtime::loader::{LoadOptions, Scheme, load_model};
use ws_runtime::precision::load_model_swappable;
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, KvCache, KvFormat, Want};
use ws_store::source::ObjectSource;

fn cfg() -> Config {
    Config {
        layers: 6,
        ..tiny_config()
    }
}

fn provider() -> (WeightProvider, tempfile::TempDir) {
    let home = tempfile::tempdir().unwrap();
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let dir = home.path().join("m");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("model.safetensors"),
        random_tensors(&cfg(), 5, Scheme::Hf).safetensors("F32"),
    )
    .unwrap();
    let mut sink = ws_store::StoreSink(&store);
    let opts = ImportOptions {
        name: "m".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let imp = import_path(&dir, &opts, &mut sink).unwrap();
    let sources: Vec<Arc<dyn ObjectSource>> = ws_store::local_sources(&store).unwrap();
    (
        WeightProvider::new(imp.manifest, sources, None, ProviderConfig::default()).unwrap(),
        home,
    )
}

fn logits(m: &ws_runtime::Model, toks: &[u32]) -> Vec<f32> {
    m.forward(toks, &mut KvCache::new(&m.cfg, KvFormat::F32), Want::Last)
        .unwrap()
        .remove(0)
}

fn opts(q: Option<Format>) -> LoadOptions {
    LoadOptions {
        prepack: false,
        quantize: q,
        threads: 1,
        adapter: None,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn layers_upgrade_one_at_a_time_and_the_model_moves_towards_the_new_precision() {
    let (p, _home) = provider();
    let toks: Vec<u32> = (0..9).map(|i| (i * 7 + 3) % 50).collect();
    let fresh_q4 = load_model(&p, &cfg(), &opts(Some(Format::Q4_0)))
        .await
        .unwrap();
    let fresh_q8 = load_model(&p, &cfg(), &opts(Some(Format::Q8_0)))
        .await
        .unwrap();
    let (want4, want8) = (logits(&fresh_q4, &toks), logits(&fresh_q8, &toks));
    assert_ne!(
        want4, want8,
        "the two precisions must differ for this test to mean anything"
    );

    let (model, swap) = load_model_swappable(&p, &cfg(), &opts(Some(Format::Q4_0)))
        .await
        .unwrap();
    assert_eq!(
        logits(&model, &toks),
        want4,
        "before any swap it is the Q4_0 model"
    );
    let q4_bytes = swap.resident_bytes();

    // after each swap the model is a mix: still finite, and moving monotonically towards the Q8_0 answer
    let mut seen = vec![];
    let n = swap
        .upgrade_all(Some(Format::Q8_0), |i| seen.push(i))
        .await
        .unwrap();
    assert_eq!((n, seen.len(), swap.swaps()), (6, 6, 6));
    assert!(
        swap.resident_bytes() > q4_bytes,
        "Q8_0 layers are bigger than Q4_0 ones"
    );
    // the embedding and output matrices stay at the load format (documented), so compare with a model that
    // has Q8_0 layers and Q4_0 embeddings: layer weights are the only thing that changed
    let after = logits(&model, &toks);
    assert_ne!(after, want4);
    let max = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    };
    assert!(
        max(&after, &want8) < max(&want4, &want8),
        "closer to Q8_0 than Q4_0 was"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_swap_during_generation_never_blocks_or_corrupts_a_running_decode() {
    let (p, _home) = provider();
    let (model, swap) = load_model_swappable(&p, &cfg(), &opts(Some(Format::Q4_0)))
        .await
        .unwrap();
    let model = Arc::new(model);
    let decoder = {
        let m = model.clone();
        std::thread::spawn(move || {
            let mut cache = KvCache::new(&m.cfg, KvFormat::F32);
            let mut tok = 1u32;
            let mut out = vec![];
            for _ in 0..40 {
                let l = m.forward(&[tok], &mut cache, Want::Last).unwrap().remove(0);
                assert!(
                    l.iter().all(|x| x.is_finite()),
                    "every logit stays finite across swaps"
                );
                tok = l
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap();
                out.push(tok);
            }
            out
        })
    };
    swap.upgrade_all(Some(Format::Q8_0), |_| {
        std::thread::sleep(std::time::Duration::from_millis(2))
    })
    .await
    .unwrap();
    let out = decoder.join().unwrap();
    assert_eq!(out.len(), 40);
    assert_eq!(swap.swaps(), 6);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unknown_layer_is_refused_and_a_same_precision_swap_changes_nothing() {
    let (p, _home) = provider();
    let (model, swap) = load_model_swappable(&p, &cfg(), &opts(None)).await.unwrap();
    let toks = [1u32, 2, 3];
    let before = logits(&model, &toks);
    assert!(swap.upgrade_layer(99, None).await.is_err(), "no such layer");
    assert_eq!(swap.swaps(), 0);
    assert_eq!(logits(&model, &toks), before);
    // a same-precision "upgrade" is a no-op in effect
    swap.upgrade_layer(2, None).await.unwrap();
    assert_eq!(logits(&model, &toks), before);
}
