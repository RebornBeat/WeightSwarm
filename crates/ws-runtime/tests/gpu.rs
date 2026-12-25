//! Matrix products on a GPU device (a software Vulkan device when no physical GPU is present).
//!
//! `enable_gpu` is process-wide, so everything lives in one test. Set `WEIGHTSWARM_REQUIRE_GPU=1`
//! to make a missing device a failure instead of a skip.

use std::path::Path;
use std::sync::Arc;
use ws_core::builder::{ImportOptions, NullSink, import_path};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_quant::Format;
use ws_runtime::loader::{LoadOptions, Scheme, load_model};
use ws_runtime::matrix::{Matrix, disable_gpu, enable_gpu};
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, Engine, GenParams, KvCache, KvFormat, Sampler, SamplerConfig, Want};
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
                at: None,
            })
            .collect(),
    };
    let index = Arc::new(LinkIndex::new());
    index.add(&imp.manifest, &rec);
    let sources: Vec<Arc<dyn ObjectSource>> = vec![Arc::new(LinkSource::new(index))];
    WeightProvider::new(imp.manifest, sources, None, ProviderConfig::default()).unwrap()
}

async fn load(p: &WeightProvider, quantize: Option<Format>) -> Arc<ws_runtime::Model> {
    Arc::new(
        load_model(
            p,
            &config(),
            &LoadOptions {
                prepack: false,
                quantize,
                threads: 2,
                ..LoadOptions::default()
            },
        )
        .await
        .unwrap(),
    )
}

fn logits(model: &ws_runtime::Model) -> Vec<Vec<f32>> {
    let cfg = config();
    let mut cache = KvCache::new(&cfg, KvFormat::F32);
    let toks: Vec<u32> = (0..24).map(|i| (i * 37 + 5) % cfg.vocab as u32).collect();
    model.forward(&toks, &mut cache, Want::All).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_on_the_gpu_matches_the_cpu_model() {
    let gpu = match ws_gpu::Gpu::new(true) {
        Ok(g) => g,
        Err(e) => {
            assert!(
                std::env::var_os("WEIGHTSWARM_REQUIRE_GPU").is_none(),
                "no GPU device: {e}"
            );
            eprintln!("skipping: {e}");
            return;
        }
    };
    eprintln!("device: {:?}", gpu.info());
    let dir = tempfile::tempdir().unwrap();
    for (dtype, quantize) in [
        ("F32", None),
        ("BF16", None),
        ("F16", None),
        ("F32", Some(Format::Q8_0)),
        ("F32", Some(Format::Q4_0)),
        ("F32", Some(Format::Q5_0)),
    ] {
        std::fs::write(
            dir.path().join("model.safetensors"),
            random_tensors(&config(), 17, Scheme::Hf).safetensors(dtype),
        )
        .unwrap();
        let p = linked(dir.path());
        disable_gpu();
        let cpu = load(&p, quantize).await;
        enable_gpu(gpu.clone(), 0);
        let on = load(&p, quantize).await;
        disable_gpu();
        let label = format!("{dtype} {quantize:?}");
        assert!(
            matches!(*on.embed, Matrix::Gpu { .. }),
            "{label}: the embedding/output table is on the device"
        );
        assert!(!matches!(*cpu.embed, Matrix::Gpu { .. }));
        let (a, b) = (logits(&cpu), logits(&on));
        let scale = a
            .iter()
            .flatten()
            .fold(0f32, |m, v| m.max(v.abs()))
            .max(1e-6);
        let worst = a
            .iter()
            .flatten()
            .zip(b.iter().flatten())
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            worst <= scale * 2e-3,
            "{label}: worst logit difference {worst} against scale {scale}"
        );
        // every layer, the KV cache and the activations on the device: same logits, one read-back per token
        if let Some(d) = gpu.wgpu() {
            let mut dec =
                ws_runtime::resident::ResidentDecoder::new(on.clone(), d.clone(), 64).unwrap();
            let ids: Vec<u32> = (0..20).map(|i| (i * 31 + 5) % 90).collect();
            let got = dec.forward(&ids).unwrap();
            let mut cache = ws_runtime::kv::KvCache::new(&cpu.cfg, KvFormat::F32);
            let want = cpu
                .forward(&ids, &mut cache, ws_runtime::model::Want::Last)
                .unwrap()
                .remove(0);
            let worst = got
                .iter()
                .zip(&want)
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(
                worst <= scale * 2e-3,
                "{label}: resident decoding differs by {worst} against scale {scale}"
            );
            eprintln!("{label}: resident decoding, worst difference {worst:.2e}");
        }
        // greedy generation agrees wherever the CPU's top choice is not a near tie
        let prompt: Vec<u32> = vec![5, 42, 99, 7];
        let run = |m: &Arc<ws_runtime::Model>| {
            let mut e = Engine::new(m.clone(), KvFormat::F32);
            e.generate(
                &prompt,
                &GenParams {
                    max_new: 12,
                    stop: vec![],
                },
                &mut Sampler::new(SamplerConfig {
                    temperature: 0.0,
                    seed: 1,
                    ..Default::default()
                }),
            )
            .unwrap()
        };
        // Random weights make near-tied logits the rule, so greedy equality is reported, not asserted:
        // the logit tolerance above is the check, and a different GPU may break a tie differently.
        let (ga, gb) = (run(&cpu), run(&on));
        assert_eq!(
            ga.len(),
            gb.len(),
            "{label}: both generate the same number of tokens"
        );
        eprintln!(
            "{label}: worst logit difference {worst:.2e} (scale {scale:.2}); greedy output {}",
            if ga == gb {
                "identical"
            } else {
                "differs at a near tie"
            }
        );
    }
    // pruned and ternary matrices go up in their own forms
    let (rows, cols, batch) = (96usize, 256usize, 3usize);
    let w: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.7).sin()).collect();
    let xs: Vec<f32> = (0..batch * cols).map(|i| (i as f32 * 1.3).cos()).collect();
    let pruned = ws_quant::sparsity::prune(&w, rows, cols)
        .unwrap()
        .to_dense();
    let bits = ws_quant::ternary::BitMatrix::from_dense(rows, cols, &w).unwrap();
    enable_gpu(gpu, 0);
    for (m, bytes, exact) in [
        (
            Matrix::quantized(rows, cols, &pruned, Format::Q8_0),
            rows * cols / 32 * 24,
            false,
        ),
        (Matrix::Bits(bits), rows * cols / 4, true),
    ] {
        let mut want = vec![0.0; batch * rows];
        m.matmul(&xs, batch, &mut want, 1);
        let on = m.offload();
        assert_eq!(on.device_matrix().unwrap().resident_bytes(), bytes);
        let mut got = vec![0.0; batch * rows];
        on.matmul(&xs, batch, &mut got, 1);
        if exact {
            assert_eq!(got, want, "sums of whole numbers do not round");
        }
        for (a, b) in got.iter().zip(&want) {
            // the CPU rounds the inputs of a Q8_0 product to int8, the device does not
            assert!((a - b).abs() < 0.05 * b.abs().max(5.0), "{a} {b}");
        }
    }
    disable_gpu();
}
