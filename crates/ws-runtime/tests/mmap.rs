//! Weights served in place from the user's own model files through a read-only file mapping.

use std::path::Path;
use std::sync::Arc;
use ws_core::builder::{ImportOptions, NullSink, import_path};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_runtime::loader::{LoadOptions, Scheme, load_model};
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, KvCache, KvFormat, Want};
use ws_store::{LinkFile, LinkIndex, LinkRecord, LinkSource, ObjectSource};

fn config() -> Config {
    // big enough that tensors straddle several content-defined chunks
    Config {
        vocab: 600,
        dim: 128,
        layers: 4,
        heads: 8,
        kv_heads: 4,
        head_dim: 16,
        ffn: 384,
        ..tiny_config()
    }
}

/// A provider whose only source is the linked files themselves (nothing was copied into a store).
fn linked(dir: &Path, mmap: bool) -> WeightProvider {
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
    WeightProvider::new(
        imp.manifest,
        sources,
        None,
        ProviderConfig {
            mmap,
            ..Default::default()
        },
    )
    .unwrap()
}

fn model_dir(dtype: &str) -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    std::fs::write(
        d.path().join("model.safetensors"),
        random_tensors(&config(), 17, Scheme::Hf).safetensors(dtype),
    )
    .unwrap();
    d
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_mapped_tensor_equals_the_checked_read_of_the_same_tensor() {
    let d = model_dir("F32");
    let p = linked(d.path(), true);
    let names: Vec<String> = p
        .manifest()
        .tensors
        .iter()
        .map(|t| t.name.clone())
        .collect();
    assert!(names.len() > 20);
    let mut multi_chunk = 0;
    for name in &names {
        let mapped = p
            .map_tensor(name)
            .await
            .unwrap()
            .unwrap_or_else(|| panic!("{name} should map"));
        let read = p
            .read_tensor(name, ws_provider::ReadOptions::default())
            .await
            .unwrap()
            .data
            .to_bytes();
        assert_eq!(mapped.bytes(), &read[..], "{name}");
        if p.residency(name).unwrap().total_chunks > 1 {
            multi_chunk += 1;
        }
    }
    assert!(
        multi_chunk > 0,
        "the test must cover tensors that span chunks"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mapping_is_off_when_asked_and_when_the_source_is_not_a_linked_file() {
    let d = model_dir("F32");
    let off = linked(d.path(), false);
    let name = off.manifest().tensors.first().unwrap().name.clone();
    assert!(
        off.map_tensor(&name).await.unwrap().is_none(),
        "mmap = false never maps"
    );

    // chunks copied into an object store are not mappable in place
    let home = tempfile::tempdir().unwrap();
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let opts = ImportOptions {
        name: "m".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let imp = import_path(d.path(), &opts, &mut ws_store::StoreSink(&store)).unwrap();
    let p = WeightProvider::new(
        imp.manifest,
        ws_store::local_sources(&store).unwrap(),
        Some(store),
        ProviderConfig::default(),
    )
    .unwrap();
    assert!(p.map_tensor(&name).await.unwrap().is_none());
    assert!(
        p.read_tensor(&name, ws_provider::ReadOptions::default())
            .await
            .is_ok(),
        "the normal path still works"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_rewritten_in_place_is_never_mapped_and_never_trusted() {
    let d = model_dir("F32");
    let path = d.path().join("model.safetensors");
    let p = linked(d.path(), true);
    let name = p
        .manifest()
        .tensors
        .iter()
        .find(|t| t.len > 200_000)
        .unwrap()
        .name
        .clone();
    assert!(p.map_tensor(&name).await.unwrap().is_some());

    // flip a byte inside the tensor and put the old modification time back: size and mtime match the
    // import, so only the content hash can tell
    let (file_idx, off) = {
        let t = p.manifest().tensor(&name).unwrap();
        (t.file as usize, t.offset)
    };
    assert_eq!(file_idx, 0);
    let before = std::fs::metadata(&path).unwrap().modified().unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[off as usize + 1000] ^= 0x40;
    std::fs::write(&path, &bytes).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(before)
        .unwrap();

    let p2 = linked_with_manifest_of(&p, d.path());
    assert!(
        p2.map_tensor(&name).await.unwrap().is_none(),
        "a tampered tensor must not be handed out as verified"
    );
}

/// A provider over the same manifest but a fresh link index, so the file is re-examined from scratch.
fn linked_with_manifest_of(p: &WeightProvider, dir: &Path) -> WeightProvider {
    let manifest = p.manifest().clone();
    let meta = std::fs::metadata(dir.join("model.safetensors")).unwrap();
    let rec = LinkRecord {
        manifest: manifest.root_id().unwrap(),
        base: dir.to_path_buf(),
        files: vec![LinkFile {
            path: "model.safetensors".into(),
            size: meta.len(),
            mtime_ns: ws_core::builder::mtime_ns(&meta),
            at: None,
        }],
    };
    let index = Arc::new(LinkIndex::new());
    index.add(&manifest, &rec);
    let sources: Vec<Arc<dyn ObjectSource>> = vec![Arc::new(LinkSource::new(index))];
    WeightProvider::new(manifest, sources, None, ProviderConfig::default()).unwrap()
}

async fn logits(p: &WeightProvider) -> Vec<Vec<f32>> {
    let cfg = config();
    let model = load_model(
        p,
        &cfg,
        &LoadOptions {
            prepack: false,
            threads: 2,
            ..LoadOptions::default()
        },
    )
    .await
    .unwrap();
    let mut cache = KvCache::new(&cfg, KvFormat::F32);
    let toks: Vec<u32> = (0..40).map(|i| (i * 37 + 5) % cfg.vocab as u32).collect();
    model.forward(&toks, &mut cache, Want::All).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_loaded_from_mapped_weights_is_bit_identical_and_reads_no_chunks() {
    for dtype in ["F32", "BF16", "F16"] {
        let d = model_dir(dtype);
        let (on, off) = (linked(d.path(), true), linked(d.path(), false));
        let (a, b) = (logits(&on).await, logits(&off).await);
        assert_eq!(
            a, b,
            "{dtype}: mapped and read weights give the same logits, bit for bit"
        );
        assert_eq!(
            on.stats().fetched_chunks,
            0,
            "{dtype}: with mapping nothing is read into the provider's cache"
        );
        assert!(off.stats().fetched_chunks > 0, "{dtype}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn half_precision_weights_are_viewed_in_place_not_copied() {
    use ws_runtime::matrix::Matrix;
    let d = model_dir("BF16");
    let p = linked(d.path(), true);
    let model = load_model(
        &p,
        &config(),
        &LoadOptions {
            prepack: false,
            threads: 2,
            ..LoadOptions::default()
        },
    )
    .await
    .unwrap();
    match &*model.embed {
        Matrix::Half {
            data: ws_quant::blob::Halves::Viewed(b),
            ..
        } => assert!(b.is_window(), "the words live inside the file mapping"),
        Matrix::Half {
            data: ws_quant::blob::Halves::Owned(_),
            ..
        } => {
            // the embedding may start at an odd file offset; then the loader copies rather than misreads
            let t = p.manifest().tensor("model.embed_tokens.weight").unwrap();
            assert!(
                t.offset % 2 == 1 || cfg!(target_endian = "big"),
                "an aligned tensor must be viewed"
            );
        }
        other => panic!("expected half storage, got {other:?}"),
    }
}
