//! DFlash drafter against an independent PyTorch re-implementation (`scripts/verify_dflash.py`).
//! Skipped unless `WEIGHTSWARM_DFLASH_REF` names the directory that script wrote.

use std::sync::Arc;
use ws_core::builder::{ImportOptions, import_path};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_runtime::loader::{LoadOptions, Scheme, detect_scheme, has_dflash, load_dflash, load_model};
use ws_runtime::{Config, KvCache, KvFormat};

fn provider(dir: &std::path::Path, store: &ws_store::ObjectStore, name: &str) -> WeightProvider {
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

#[tokio::test]
async fn drafted_logits_match_the_reference_over_several_rounds() {
    let Ok(dir) = std::env::var("WEIGHTSWARM_DFLASH_REF") else {
        eprintln!("WEIGHTSWARM_DFLASH_REF not set: skipped");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let home = tempfile::tempdir().unwrap();
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let tp = provider(&dir.join("target"), &store, "t");
    let dp = provider(&dir.join("draft"), &store, "d");
    assert!(detect_scheme(tp.manifest()) == Some(Scheme::Hf));
    assert!(has_dflash(&dp));
    let text = std::fs::read_to_string(dir.join("target/config.json")).unwrap();
    let mut cfg = Config::from_hf_json(&text).unwrap();
    cfg.tie_embeddings = false;
    let opts = LoadOptions {
        prepack: false,
        quantize: None,
        threads: 1,
        adapter: None,
    };
    let model = Arc::new(load_model(&tp, &cfg, &opts).await.unwrap());
    let draft = load_dflash(&dp, &cfg, &opts).await.unwrap();
    let exp: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = exp["prompt"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let argmax = |l: &[f32]| {
        l.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .unwrap()
            .0 as u32
    };

    let mut cache = KvCache::new(&cfg, KvFormat::F32);
    let ids = draft.target_layer_ids.clone();
    let (mut feats, logits) = model.forward_features(&prompt, &mut cache, &ids).unwrap();
    let mut pending = argmax(logits.last().unwrap());
    assert_eq!(
        pending as u64,
        exp["first"].as_u64().unwrap(),
        "the target's first token"
    );
    let mut st = draft.new_state();
    let mut start = prompt.len();
    let mut worst = 0f32;
    for (r, round) in exp["rounds"].as_array().unwrap().iter().enumerate() {
        assert_eq!(
            feats.len() as u64,
            round["feats_rows"].as_u64().unwrap(),
            "round {r}: context rows"
        );
        assert_eq!(
            pending as u64,
            round["pending"].as_u64().unwrap(),
            "round {r}: pending token"
        );
        let got = draft
            .draft_logits(&model, &mut st, &std::mem::take(&mut feats), pending)
            .unwrap();
        let want = round["logits"].as_array().unwrap();
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let w: Vec<f32> = w
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let spread = w.iter().cloned().fold(f32::MIN, f32::max)
                - w.iter().cloned().fold(f32::MAX, f32::min);
            let d = g
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            worst = worst.max(d / spread.max(1e-6));
            assert!(
                d <= 1e-3 * spread.max(1.0),
                "round {r} position {i}: max logit difference {d} (spread {spread})"
            );
        }
        let block: Vec<u32> = std::iter::once(pending)
            .chain(got.iter().map(|l| argmax(l)))
            .collect();
        let (f, _l) = model.forward_features(&block, &mut cache, &ids).unwrap();
        let acc = round["accepted"].as_u64().unwrap() as usize;
        feats = f.into_iter().take(acc + 1).collect();
        start += acc + 1;
        cache.truncate(start);
        pending = round["bonus"].as_u64().unwrap() as u32;
        assert_eq!(st.len(), start - acc - 1, "context positions held");
    }
    eprintln!("worst logit difference / spread over all rounds: {worst:.2e}");
}
