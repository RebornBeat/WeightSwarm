//! The W8A8 path (`ws_quant::int8`) through the real loader and model.
//!
//! `set_enabled` is process-wide, so everything lives in one test in this binary.

use std::path::Path;
use std::sync::Arc;
use ws_core::builder::{ImportOptions, NullSink, import_path};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_quant::Format;
use ws_runtime::loader::{LoadOptions, Scheme, load_model};
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, KvCache, KvFormat, Want};
use ws_store::{LinkFile, LinkIndex, LinkRecord, LinkSource, ObjectSource};

fn config() -> Config {
    Config {
        vocab: 600,
        dim: 128,
        layers: 3,
        heads: 8,
        kv_heads: 4,
        head_dim: 16,
        ffn: 384,
        ..tiny_config()
    }
}

fn linked(dir: &Path) -> WeightProvider {
    let opts = ImportOptions {
        name: "m".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let imp = import_path(dir, &opts, &mut NullSink).unwrap();
    let rec = LinkRecord {
        manifest: imp.manifest.root_id().unwrap(),
        base: dir.to_path_buf(),
        files: imp
            .files
            .iter()
            .map(|f| LinkFile {
                path: f.rel.clone(),
                size: f.size,
                mtime_ns: f.mtime_ns,
            })
            .collect(),
    };
    let index = Arc::new(LinkIndex::new());
    index.add(&imp.manifest, &rec);
    let sources: Vec<Arc<dyn ObjectSource>> = vec![Arc::new(LinkSource::new(index))];
    WeightProvider::new(imp.manifest, sources, None, ProviderConfig::default()).unwrap()
}

fn logits(model: &ws_runtime::Model, toks: &[u32], single: bool) -> Vec<Vec<f32>> {
    let mut cache = KvCache::new(&config(), KvFormat::F32);
    if single {
        // one token at a time: every product is a matvec
        toks.iter()
            .flat_map(|t| model.forward(&[*t], &mut cache, Want::All).unwrap())
            .collect()
    } else {
        model.forward(toks, &mut cache, Want::All).unwrap()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn int8_activations_stay_close_to_the_float_path_and_keep_batched_equal_to_single() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("model.safetensors"),
        random_tensors(&config(), 17, Scheme::Hf).safetensors("F32"),
    )
    .unwrap();
    let p = linked(dir.path());
    let toks: Vec<u32> = (0..24)
        .map(|i| (i * 37 + 5) % config().vocab as u32)
        .collect();
    for fmt in [Format::Q8_0, Format::Q4_0] {
        let model = load_model(
            &p,
            &config(),
            &LoadOptions {
                quantize: Some(fmt),
                threads: 2,
                ..LoadOptions::default()
            },
        )
        .await
        .unwrap();
        ws_quant::int8::set_enabled(false);
        let float = logits(&model, &toks, false);
        ws_quant::int8::set_enabled(true);
        let (int8_batched, int8_single) =
            (logits(&model, &toks, false), logits(&model, &toks, true));
        ws_quant::int8::set_enabled(false);
        let scale = float
            .iter()
            .flatten()
            .fold(0f32, |m, v| m.max(v.abs()))
            .max(1e-6);
        let worst = float
            .iter()
            .flatten()
            .zip(int8_batched.iter().flatten())
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let n = (float.len() * float[0].len()) as f32;
        let rms_err = (float
            .iter()
            .flatten()
            .zip(int8_batched.iter().flatten())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / n)
            .sqrt();
        let rms = (float.iter().flatten().map(|a| a * a).sum::<f32>() / n).sqrt();
        let per_pos: Vec<String> = (0..float.len())
            .step_by(4)
            .map(|i| {
                format!(
                    "{:.3}",
                    float[i]
                        .iter()
                        .zip(&int8_batched[i])
                        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
                )
            })
            .collect();
        eprintln!(
            "{fmt:?}: worst logit difference {worst:.5} against scale {scale:.3}; rms error {rms_err:.5} of rms {rms:.4}; worst per position {per_pos:?}"
        );
        assert!(
            worst > 0.0,
            "{fmt:?}: the int8 path must actually have been used"
        );
        // Random weights have no structure to damp rounding noise, so this network amplifies it far more than a trained
        // one: Gemma-3-270m Q8_0 moves its top logits (≈18) by at most 0.21, about 1 %. The bounds here catch a broken
        // kernel (which is off by 100 %), not the exact quality of the path.
        assert!(
            rms_err <= rms * 0.12,
            "{fmt:?}: rms error {rms_err} of rms {rms}"
        );
        assert!(
            worst <= scale * 0.2,
            "{fmt:?}: worst logit difference {worst} against scale {scale}"
        );
        let same = int8_batched
            .iter()
            .flatten()
            .zip(int8_single.iter().flatten())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(
            same,
            "{fmt:?}: a batched pass and one-token passes agree bit for bit on the int8 path"
        );
    }
}
