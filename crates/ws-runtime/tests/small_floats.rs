//! Checkpoints in 8- and 4-bit floats, in every layout their publishers use, kept as they are and computed without another rounding.

use ws_core::builder::{ImportOptions, import_path};
use ws_core::format::testing::{StTensor, safetensors};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_quant::Format;
use ws_quant::fp8::Fp8;
use ws_runtime::loader::{LoadOptions, Scheme, load_model};
use ws_runtime::testing::{TensorSet, random_tensors, tiny_config};
use ws_runtime::{Config, KvCache, KvFormat, Want};

type Parts = Vec<(String, &'static str, Vec<u64>, Vec<u8>)>;

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Rounds a matrix to 8-bit floats with one scale for each `tall × wide` block, and says what the values are now.
fn eight(v: &mut [f32], cols: usize, tall: usize, wide: usize) -> (Vec<u8>, [usize; 2], Vec<f32>) {
    let rows = v.len() / cols;
    let grid = [rows.div_ceil(tall), cols.div_ceil(wide)];
    let block = |i: usize| i / cols / tall * grid[1] + i % cols / wide;
    let mut top = vec![0f32; grid[0] * grid[1]];
    v.iter()
        .enumerate()
        .for_each(|(i, x)| top[block(i)] = top[block(i)].max(x.abs()));
    let scales: Vec<f32> = top.iter().map(|t| t / 448.0).collect();
    let mut codes = Vec::new();
    for (i, x) in v.iter_mut().enumerate() {
        let s = scales[block(i)];
        codes.push(Fp8::E4M3.encode(*x / s));
        *x = Fp8::E4M3.decode(codes[i]) * s;
    }
    (codes, grid, scales)
}

/// The same for 4-bit floats: a scale for sixteen values, itself an 8-bit float, and one for all.
fn four(v: &mut [f32], cols: usize) -> (Vec<u8>, Vec<u8>, f32) {
    const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let most = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let whole = most / (6.0 * 448.0);
    let (mut codes, mut scales) = (Vec::new(), Vec::new());
    for row in v.chunks_mut(cols) {
        for group in row.chunks_mut(16) {
            let top = group.iter().fold(0f32, |m, x| m.max(x.abs()));
            let code = Fp8::E4M3.encode(top / 6.0 / whole);
            let s = Fp8::E4M3.decode(code) * whole;
            scales.push(code);
            for x in group {
                let near = (0..8).min_by(|a, b| {
                    let d = |i: usize| (VALUES[i] * s - x.abs()).abs();
                    d(*a).total_cmp(&d(*b))
                });
                let c = near.unwrap() as u8;
                codes.push(if *x < 0.0 { c | 8 } else { c });
                *x = VALUES[usize::from(c)] * s * x.signum();
            }
        }
    }
    let packed = codes.chunks(2).map(|c| c[0] | c[1] << 4).collect();
    (packed, scales, whole)
}

/// The projections of `set` in `layout`, everything else as it is. `set` takes the rounded values.
fn publish(set: &mut TensorSet, layout: &str) -> Vec<u8> {
    let mut parts: Parts = Vec::new();
    for (name, shape, v) in &mut set.tensors {
        if !name.ends_with("_proj.weight") {
            parts.push((name.clone(), "F32", shape.clone(), f32s(v)));
            continue;
        }
        let (rows, cols) = (shape[0] as usize, shape[1] as usize);
        let packed = vec![rows as u64, cols as u64 / 2];
        let mut eights = |tall, wide, suffix: &str, scalar: bool| {
            let (codes, grid, scales) = eight(v, cols, tall, wide);
            let grid = if scalar {
                vec![]
            } else {
                grid.map(|n| n as u64).to_vec()
            };
            parts.push((name.clone(), "F8_E4M3", shape.clone(), codes));
            parts.push((format!("{name}{suffix}"), "F32", grid, f32s(&scales)));
        };
        match layout {
            "blocks" => eights(16, 16, "_scale_inv", false),
            "rows" => eights(1, cols, "_scale", false),
            "tensor" => eights(rows, cols, "_scale", true),
            "nvfp4" | "nvfp4-modelopt" => {
                let (codes, scales, whole) = four(v, cols);
                let grid = vec![rows as u64, cols as u64 / 16];
                parts.push((format!("{name}_scale"), "F8_E4M3", grid, scales));
                if layout == "nvfp4" {
                    parts.push((format!("{name}_packed"), "U8", packed, codes));
                    parts.push((
                        format!("{name}_global_scale"),
                        "F32",
                        vec![1],
                        f32s(&[1.0 / whole]),
                    ));
                } else {
                    parts.push((name.clone(), "U8", packed, codes));
                    parts.push((format!("{name}_scale_2"), "F32", vec![], f32s(&[whole])));
                }
            }
            _ => unreachable!(),
        }
    }
    let t: Vec<StTensor> = parts
        .iter()
        .map(|(name, dtype, shape, data)| StTensor {
            name,
            dtype,
            shape: shape.clone(),
            data: data.clone(),
        })
        .collect();
    safetensors(&t, &[])
}

fn provider(file: &[u8]) -> (tempfile::TempDir, WeightProvider) {
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("model.safetensors"), file).unwrap();
    let store = ws_store::ObjectStore::open(d.path().join("store")).unwrap();
    let opts = ImportOptions {
        name: "m".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let mut sink = ws_store::StoreSink(&store);
    let m = import_path(&d.path().join("model.safetensors"), &opts, &mut sink)
        .unwrap()
        .manifest;
    let root = store
        .save_envelope(&ws_core::Envelope::unsigned(m))
        .unwrap();
    let p = WeightProvider::open_local(&store, &root, ProviderConfig::default()).unwrap();
    (d, p)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn small_float_checkpoints_compute_exactly_what_their_values_say() {
    let cfg = Config {
        dim: 64,
        heads: 4,
        kv_heads: 2,
        head_dim: 16,
        ffn: 128,
        ..tiny_config()
    };
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % cfg.vocab as u32).collect();
    let opts = |quantize| LoadOptions {
        prepack: false,
        quantize,
        threads: 2,
        adapter: None,
    };
    let run = |m: &ws_runtime::Model| {
        let mut kv = KvCache::new(&cfg, KvFormat::F32);
        let mut all = m.forward(&toks[..30], &mut kv, Want::All).unwrap();
        all.extend(
            toks[30..]
                .iter()
                .flat_map(|t| m.forward(&[*t], &mut kv, Want::All).unwrap()),
        );
        all
    };
    for layout in ["blocks", "rows", "tensor", "nvfp4", "nvfp4-modelopt"] {
        let mut set = random_tensors(&cfg, 5, Scheme::Hf);
        let (_d, p) = provider(&publish(&mut set, layout));
        let m = load_model(&p, &cfg, &opts(None)).await.unwrap();
        // NVFP4 rounds a scale and a product once more than the reference here, in the last bit
        let (got, want) = (run(&m), run(&set.model(None, 2)));
        for (a, b) in got.iter().flatten().zip(want.iter().flatten()) {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "{layout}: {a} {b}"
            );
        }
        // and they can be made into another format, as any other checkpoint
        let q = load_model(&p, &cfg, &opts(Some(Format::Q8_0)))
            .await
            .unwrap();
        let (got, want) = (run(&q), run(&set.model(Some(Format::Q8_0), 2)));
        for (a, b) in got.iter().flatten().zip(want.iter().flatten()) {
            assert!(
                (a - b).abs() <= 1e-2 * b.abs().max(1.0),
                "{layout}: {a} {b}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_small_float_matrix_without_its_scales_is_refused_by_name() {
    let cfg = tiny_config();
    let set = random_tensors(&cfg, 5, Scheme::Hf);
    let parts: Parts = set
        .tensors
        .iter()
        .map(|(n, s, v)| {
            if n.ends_with("layers.0.mlp.up_proj.weight") {
                (n.clone(), "F8_E4M3", s.clone(), vec![0x38; v.len()])
            } else {
                (n.clone(), "F32", s.clone(), f32s(v))
            }
        })
        .collect();
    let t: Vec<StTensor> = parts
        .iter()
        .map(|(name, dtype, shape, data)| StTensor {
            name,
            dtype,
            shape: shape.clone(),
            data: data.clone(),
        })
        .collect();
    let (_d, p) = provider(&safetensors(&t, &[]));
    let e = load_model(&p, &cfg, &LoadOptions::default())
        .await
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("up_proj") && e.contains("without scales"), "{e}");
}
