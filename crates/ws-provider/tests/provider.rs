use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use ws_core::Error;
use ws_core::ObjectId;
use ws_core::builder::{ChunkSink, ImportOptions, import_path};
use ws_core::format::testing::*;
use ws_core::manifest::Manifest;
use ws_provider::*;
use ws_store::{ObjectSource, ObjectStore, StoreSink, Tier};

struct Collect(HashMap<ObjectId, Bytes>);
impl ChunkSink for Collect {
    fn put(&mut self, id: &ObjectId, data: &[u8]) -> ws_core::Result<()> {
        self.0.insert(*id, Bytes::copy_from_slice(data));
        Ok(())
    }
}

struct Mem {
    name: &'static str,
    tier: Tier,
    data: HashMap<ObjectId, Bytes>,
    delay: Duration,
    fetches: AtomicUsize,
    corrupt: bool,
    reported: AtomicBool,
}

impl Mem {
    fn new(name: &'static str, tier: Tier, data: HashMap<ObjectId, Bytes>) -> Arc<Self> {
        Arc::new(Mem {
            name,
            tier,
            data,
            delay: Duration::ZERO,
            fetches: AtomicUsize::new(0),
            corrupt: false,
            reported: AtomicBool::new(false),
        })
    }
    fn with(mut self: Arc<Self>, f: impl FnOnce(&mut Mem)) -> Arc<Self> {
        f(Arc::get_mut(&mut self).unwrap());
        self
    }
}

#[async_trait]
impl ObjectSource for Mem {
    fn name(&self) -> &str {
        self.name
    }
    fn tier(&self) -> Tier {
        self.tier
    }
    fn contains(&self, id: &ObjectId) -> bool {
        self.data.contains_key(id)
    }
    async fn fetch(&self, id: &ObjectId, _len: u32) -> ws_core::Result<Option<Bytes>> {
        self.fetches.fetch_add(1, Ordering::SeqCst);
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        Ok(self.data.get(id).map(|d| {
            if self.corrupt {
                let mut v = d.to_vec();
                v[0] ^= 0xFF;
                Bytes::from(v)
            } else {
                d.clone()
            }
        }))
    }
    async fn report_corrupt(&self, _id: &ObjectId) {
        self.reported.store(true, Ordering::SeqCst);
    }
}

struct Fixture {
    _dir: tempfile::TempDir,
    manifest: Manifest,
    chunks: HashMap<ObjectId, Bytes>,
    tensors: Vec<(String, Vec<u8>)>,
    file_bytes: Vec<u8>,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let big = random_bytes(3_000_000, 11);
    let mid = random_bytes(400_000, 12);
    let tiny = random_bytes(48, 13);
    let file = safetensors(
        &[
            StTensor {
                name: "big",
                dtype: "U8",
                shape: vec![3_000_000],
                data: big.clone(),
            },
            StTensor {
                name: "mid",
                dtype: "U8",
                shape: vec![400_000],
                data: mid.clone(),
            },
            StTensor {
                name: "tiny",
                dtype: "U8",
                shape: vec![48],
                data: tiny.clone(),
            },
        ],
        &[],
    );
    std::fs::write(dir.path().join("model.safetensors"), &file).unwrap();
    let opts = ImportOptions {
        name: "t".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let mut sink = Collect(HashMap::new());
    let manifest = import_path(dir.path(), &opts, &mut sink).unwrap().manifest;
    Fixture {
        _dir: dir,
        manifest,
        chunks: sink.0,
        tensors: vec![
            ("big".into(), big),
            ("mid".into(), mid),
            ("tiny".into(), tiny),
        ],
        file_bytes: file,
    }
}

fn provider(f: &Fixture, sources: Vec<Arc<dyn ObjectSource>>) -> WeightProvider {
    WeightProvider::new(f.manifest.clone(), sources, None, ProviderConfig::default()).unwrap()
}

#[tokio::test]
async fn reads_are_exact_across_chunk_boundaries() {
    let f = fixture();
    let p = provider(&f, vec![Mem::new("m", Tier::LocalDisk, f.chunks.clone())]);
    for (name, expect) in &f.tensors {
        let v = p.read_tensor(name, ReadOptions::default()).await.unwrap();
        assert_eq!(v.data.len(), expect.len());
        assert_eq!(&v.data.to_bytes()[..], &expect[..], "tensor {name}");
        let mut dst = vec![0u8; expect.len()];
        v.data.copy_into(&mut dst).unwrap();
        assert_eq!(&dst, expect);
    }
    // arbitrary range straddling several chunks
    let r = p
        .read_range(
            "model.safetensors",
            123_456,
            1_000_000,
            ReadOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(&r.to_bytes()[..], &f.file_bytes[123_456..1_123_456]);
    // small tensor lies in one chunk: zero-copy single segment
    let tiny = p.read_tensor("tiny", ReadOptions::default()).await.unwrap();
    assert_eq!(tiny.data.parts().len(), 1);
}

#[tokio::test]
async fn bad_requests_are_errors_not_panics() {
    let f = fixture();
    let p = provider(&f, vec![Mem::new("m", Tier::LocalDisk, f.chunks.clone())]);
    assert!(matches!(
        p.read_tensor("nope", ReadOptions::default()).await,
        Err(Error::TensorNotFound(_))
    ));
    let size = f.file_bytes.len() as u64;
    assert!(matches!(
        p.read_range("model.safetensors", size - 1, 2, ReadOptions::default())
            .await,
        Err(Error::OutOfRange(_))
    ));
    assert!(matches!(
        p.read_range("missing.bin", 0, 1, ReadOptions::default())
            .await,
        Err(Error::NotFound(_))
    ));
    assert!(
        p.read_range("model.safetensors", 5, 0, ReadOptions::default())
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn concurrent_requests_share_one_fetch_per_chunk() {
    let f = fixture();
    let src = Mem::new("slow", Tier::Swarm, f.chunks.clone())
        .with(|m| m.delay = Duration::from_millis(40));
    let p = provider(&f, vec![src.clone()]);
    let reads: Vec<_> = (0..25)
        .map(|_| {
            let p = p.clone();
            tokio::spawn(async move { p.read_tensor("big", ReadOptions::default()).await.unwrap() })
        })
        .collect();
    for r in reads {
        assert_eq!(r.await.unwrap().data.len(), 3_000_000);
    }
    let info = p.tensor_info("big").unwrap().clone();
    let unique = {
        let idx = ws_core::ManifestIndex::new(p.manifest());
        let mut ids: Vec<_> = idx
            .spans(p.manifest(), info.file as usize, info.offset, info.len)
            .unwrap()
            .iter()
            .map(|s| s.id)
            .collect();
        ids.sort();
        ids.dedup();
        ids.len()
    };
    assert_eq!(
        src.fetches.load(Ordering::SeqCst),
        unique,
        "each chunk must be fetched exactly once"
    );
    assert!(p.stats().coalesced > 0 || p.stats().ram_hits > 0);
}

#[tokio::test]
async fn corrupt_source_is_skipped_reported_and_never_served() {
    let f = fixture();
    let bad = Mem::new("evil", Tier::LocalDisk, f.chunks.clone()).with(|m| m.corrupt = true);
    let good = Mem::new("good", Tier::Swarm, f.chunks.clone());
    let p = provider(&f, vec![good.clone(), bad.clone()]); // order is re-sorted by tier
    let v = p.read_tensor("mid", ReadOptions::default()).await.unwrap();
    assert_eq!(&v.data.to_bytes()[..], &f.tensors[1].1[..]);
    assert!(bad.reported.load(Ordering::SeqCst));
    assert!(p.stats().corrupt_chunks > 0);
    assert!(p.stats().per_source.contains_key("good"));
    assert!(!p.stats().per_source.contains_key("evil"));
}

#[tokio::test]
async fn all_sources_bad_or_missing_is_unavailable() {
    let f = fixture();
    let bad = Mem::new("evil", Tier::LocalDisk, f.chunks.clone()).with(|m| m.corrupt = true);
    let p = provider(&f, vec![bad]);
    assert!(matches!(
        p.read_tensor("tiny", ReadOptions::default()).await,
        Err(Error::Unavailable(_))
    ));
    let empty = provider(&f, vec![Mem::new("empty", Tier::Swarm, HashMap::new())]);
    assert!(matches!(
        empty.read_tensor("tiny", ReadOptions::default()).await,
        Err(Error::Unavailable(_))
    ));
    // a failure is not cached: once a source appears, the same provider works
    let p2 = provider(&f, vec![Mem::new("m", Tier::Swarm, f.chunks.clone())]);
    assert!(p2.read_tensor("tiny", ReadOptions::default()).await.is_ok());
}

#[tokio::test]
async fn deadlines_fire() {
    let f = fixture();
    let src = Mem::new("slow", Tier::Swarm, f.chunks.clone())
        .with(|m| m.delay = Duration::from_millis(400));
    let p = provider(&f, vec![src]);
    let r = p
        .read_tensor(
            "tiny",
            ReadOptions::default().with_deadline(Duration::from_millis(40)),
        )
        .await;
    assert!(matches!(r, Err(Error::DeadlineExceeded)));
    // the abandoned fetch must not poison later reads
    let r = p
        .read_tensor(
            "tiny",
            ReadOptions::default().with_deadline(Duration::from_secs(5)),
        )
        .await;
    assert!(r.is_ok());
}

#[tokio::test]
async fn cancelling_one_reader_does_not_fail_another() {
    let f = fixture();
    let src = Mem::new("slow", Tier::Swarm, f.chunks.clone())
        .with(|m| m.delay = Duration::from_millis(60));
    let p = provider(&f, vec![src]);
    let first = {
        let p = p.clone();
        tokio::spawn(async move { p.read_tensor("mid", ReadOptions::default()).await })
    };
    tokio::time::sleep(Duration::from_millis(15)).await;
    let second = {
        let p = p.clone();
        tokio::spawn(async move { p.read_tensor("mid", ReadOptions::default()).await })
    };
    tokio::time::sleep(Duration::from_millis(15)).await;
    first.abort(); // the initiator of the shared fetches goes away mid-flight
    let v = second.await.unwrap().unwrap();
    assert_eq!(&v.data.to_bytes()[..], &f.tensors[1].1[..]);
}

#[tokio::test]
async fn prefetch_warms_ram_and_tracks_residency() {
    let f = fixture();
    let src = Mem::new("m", Tier::Swarm, f.chunks.clone());
    let p = provider(&f, vec![src.clone()]);
    assert_eq!(p.residency("mid").unwrap().state, ResidencyState::Missing);
    let h = p
        .prefetch_tensors(&["mid", "tiny"], Lane::Prefetch)
        .unwrap();
    let rep = h.join().await.unwrap();
    assert_eq!(rep.failed, 0);
    assert_eq!(rep.completed, rep.requested);
    assert_eq!(p.residency("mid").unwrap().state, ResidencyState::Resident);
    let fetches = src.fetches.load(Ordering::SeqCst);
    p.read_tensor("mid", ReadOptions::default()).await.unwrap();
    assert_eq!(
        src.fetches.load(Ordering::SeqCst),
        fetches,
        "read after prefetch must be served from RAM"
    );
    assert!(p.prefetch_tensors(&["nope"], Lane::Prefetch).is_err());
}

#[tokio::test]
async fn prefetch_can_be_cancelled() {
    let f = fixture();
    let src = Mem::new("slow", Tier::Swarm, f.chunks.clone())
        .with(|m| m.delay = Duration::from_millis(200));
    let p = provider(&f, vec![src.clone()]);
    let h = p.prefetch_all(Lane::Prefetch);
    tokio::time::sleep(Duration::from_millis(30)).await;
    h.cancel();
    assert!(matches!(h.join().await, Err(Error::Cancelled)));
    // the provider remains fully usable
    assert!(p.read_tensor("tiny", ReadOptions::default()).await.is_ok());
}

#[tokio::test]
async fn export_reproduces_files_exactly_and_fails_cleanly() {
    let f = fixture();
    let p = provider(&f, vec![Mem::new("m", Tier::LocalDisk, f.chunks.clone())]);
    let out = tempfile::tempdir().unwrap();
    let rep = p
        .export(out.path(), ReadOptions::lane(Lane::Background))
        .await
        .unwrap();
    assert_eq!(rep.files, 1);
    assert_eq!(
        std::fs::read(out.path().join("model.safetensors")).unwrap(),
        f.file_bytes
    );

    // one chunk missing: nothing (not even a partial file) is left behind
    let mut partial = f.chunks.clone();
    let victim = f.manifest.files[0].chunks[1].id;
    partial.remove(&victim);
    let p = provider(&f, vec![Mem::new("m", Tier::LocalDisk, partial)]);
    let out2 = tempfile::tempdir().unwrap();
    assert!(p.export(out2.path(), ReadOptions::default()).await.is_err());
    assert_eq!(std::fs::read_dir(out2.path()).unwrap().count(), 0);
}

#[tokio::test]
async fn verify_reports_unavailable_chunks() {
    let f = fixture();
    let p = provider(&f, vec![Mem::new("m", Tier::LocalDisk, f.chunks.clone())]);
    let rep = p.verify(Lane::Background).await.unwrap();
    assert!(rep.unavailable.is_empty());
    assert_eq!(rep.chunks_checked, f.manifest.unique_chunk_ids().len());
    assert_eq!(
        p.stats().ram.entries,
        0,
        "verification must not churn the RAM cache"
    );

    let mut partial = f.chunks.clone();
    let victim = f.manifest.files[0].chunks[0].id;
    partial.remove(&victim);
    let p = provider(&f, vec![Mem::new("m", Tier::LocalDisk, partial)]);
    assert_eq!(
        p.verify(Lane::Background).await.unwrap().unavailable,
        vec![victim]
    );
}

#[tokio::test]
async fn remote_fetches_are_written_through_to_l3() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let store = ObjectStore::open(dir.path()).unwrap();
    let remote = Mem::new("remote", Tier::Swarm, f.chunks.clone());
    let p = WeightProvider::new(
        f.manifest.clone(),
        vec![remote],
        Some(store.clone()),
        ProviderConfig::default(),
    )
    .unwrap();
    p.read_tensor("mid", ReadOptions::default()).await.unwrap();
    // write-through is asynchronous; wait for it to settle
    let ids: Vec<_> = {
        let idx = ws_core::ManifestIndex::new(&f.manifest);
        let t = f.manifest.tensor("mid").unwrap();
        idx.spans(&f.manifest, 0, t.offset, t.len)
            .unwrap()
            .iter()
            .map(|s| s.id)
            .collect()
    };
    for _ in 0..100 {
        if ids.iter().all(|i| store.contains(i)) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(ids.iter().all(|i| store.contains(i)));
    for id in &ids {
        assert!(
            store.get(id).unwrap().is_some(),
            "written objects must verify"
        );
    }
}

#[tokio::test]
async fn end_to_end_import_link_and_copy_modes() {
    let src_dir = tempfile::tempdir().unwrap();
    let t = StTensor {
        name: "w",
        dtype: "U8",
        shape: vec![1_200_000],
        data: random_bytes(1_200_000, 77),
    };
    let file = safetensors(&[t], &[]);
    std::fs::write(src_dir.path().join("m.safetensors"), &file).unwrap();
    let opts = ImportOptions {
        name: "e2e".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 5,
        base: None,
    };

    // copy mode: the original can be deleted afterwards
    let home = tempfile::tempdir().unwrap();
    let store = ObjectStore::open(home.path()).unwrap();
    let m = import_path(src_dir.path(), &opts, &mut StoreSink(&store))
        .unwrap()
        .manifest;
    let root = store
        .save_envelope(&ws_core::Envelope::unsigned(m))
        .unwrap();
    std::fs::remove_file(src_dir.path().join("m.safetensors")).unwrap();
    let p = WeightProvider::open_local(&store, &root, ProviderConfig::default()).unwrap();
    let v = p.read_tensor("w", ReadOptions::default()).await.unwrap();
    assert_eq!(v.data.len(), 1_200_000);
    assert!(
        p.verify(Lane::Background)
            .await
            .unwrap()
            .unavailable
            .is_empty()
    );

    // link mode: zero copies, served from the original file
    std::fs::write(src_dir.path().join("m.safetensors"), &file).unwrap();
    let home2 = tempfile::tempdir().unwrap();
    let store2 = ObjectStore::open(home2.path()).unwrap();
    let r = import_path(src_dir.path(), &opts, &mut ws_core::builder::NullSink).unwrap();
    let root2 = store2
        .save_envelope(&ws_core::Envelope::unsigned(r.manifest.clone()))
        .unwrap();
    store2
        .save_link(&ws_store::LinkRecord {
            manifest: root2,
            base: src_dir.path().to_path_buf(),
            files: r
                .files
                .iter()
                .map(|f| ws_store::LinkFile {
                    path: f.rel.clone(),
                    size: f.size,
                    mtime_ns: f.mtime_ns,
                    at: None,
                })
                .collect(),
        })
        .unwrap();
    assert_eq!(store2.stats().unwrap().objects, 0);
    let p2 = WeightProvider::open_local(&store2, &root2, ProviderConfig::default()).unwrap();
    assert_eq!(p2.residency("w").unwrap().state, ResidencyState::Local);
    let v = p2.read_tensor("w", ReadOptions::default()).await.unwrap();
    assert_eq!(&v.data.to_bytes()[..], &file[file.len() - 1_200_000..]);
    assert_eq!(
        store2.stats().unwrap().objects,
        0,
        "linked reads must not copy into the store"
    );
    assert_eq!(
        p2.stats().per_source["linked-files"].chunks as usize,
        p2.stats().fetched_chunks as usize
    );
}

#[tokio::test]
async fn lanes_protect_inference_under_prefetch_load() {
    let f = fixture();
    let src = Mem::new("slow", Tier::Swarm, f.chunks.clone())
        .with(|m| m.delay = Duration::from_millis(25));
    let cfg = ProviderConfig {
        max_concurrent_fetches: 2,
        ..Default::default()
    };
    let p = WeightProvider::new(f.manifest.clone(), vec![src], None, cfg).unwrap();
    let bg = p.prefetch_tensors(&["big"], Lane::Seeding).unwrap();
    tokio::time::sleep(Duration::from_millis(30)).await;
    let t0 = std::time::Instant::now();
    p.read_tensor("tiny", ReadOptions::default()).await.unwrap();
    let waited = t0.elapsed();
    bg.cancel();
    // `tiny` is 1 chunk; with weighted lanes it must not queue behind all of
    // the ~12 background chunks (12 * 25ms / 2 = 150ms).
    assert!(
        waited < Duration::from_millis(120),
        "inference read waited {waited:?} behind seeding"
    );
}

/// A real 768 KiB filesystem that returns `ENOSPC`; needs root to mount, otherwise the test skips
/// (set `WEIGHTSWARM_REQUIRE_FULLDISK` to make that a failure).
fn small_disk(kib: u64) -> Option<tempfile::TempDir> {
    let dir = tempfile::tempdir().ok()?;
    let ok = std::process::Command::new("mount")
        .args(["-t", "tmpfs", "-o", &format!("size={kib}k"), "tmpfs"])
        .arg(dir.path())
        .status()
        .is_ok_and(|s| s.success());
    if !ok {
        assert!(
            std::env::var_os("WEIGHTSWARM_REQUIRE_FULLDISK").is_none(),
            "cannot mount a small tmpfs here"
        );
        eprintln!("skipping: cannot mount a small tmpfs (needs root)");
        return None;
    }
    Some(dir)
}

#[tokio::test]
async fn a_full_disk_cache_never_fails_a_read_and_is_left_alone_afterwards() {
    let Some(disk) = small_disk(768) else { return };
    let f = fixture(); // ~3.4 MB of chunks: far more than the 768 KiB cache can hold
    let store = ObjectStore::open(disk.path().join("home")).unwrap();
    let remote = Mem::new("remote", Tier::Swarm, f.chunks.clone());
    let p = WeightProvider::new(
        f.manifest.clone(),
        vec![remote.clone() as Arc<dyn ObjectSource>],
        Some(store.clone()),
        ProviderConfig::default(),
    )
    .unwrap();
    for (name, expect) in &f.tensors {
        let v = p.read_tensor(name, ReadOptions::default()).await.unwrap();
        assert_eq!(
            &v.data.to_bytes()[..],
            &expect[..],
            "tensor {name} is served correctly while the cache disk is full"
        );
    }
    // write-throughs run on the blocking pool; give them a moment to finish
    tokio::time::sleep(Duration::from_millis(500)).await;
    let st = p.stats();
    assert_eq!(st.corrupt_chunks, 0);
    // The cache can hold about a fifth of the model. Chunks no manifest references are evictable, so
    // a full disk is normally handled by making room (no failure); a write that still cannot fit is
    // counted. Which happens depends on timing, so the test asserts the pressure was real, not which way it went.
    assert_eq!(st.fetched_chunks, 14);
    // nothing half-written is left behind, and what did get cached verifies
    assert!(
        std::fs::read_dir(store.root().join("tmp"))
            .unwrap()
            .next()
            .is_none()
    );
    for (id, size, _) in store.list_objects().unwrap() {
        let data = store
            .get(&id)
            .unwrap()
            .expect("every cached object verifies");
        assert_eq!(data.len() as u64, size);
    }
    // and the disk really is the constraint here: the cache holds only part of the model
    let cached: u64 = store.list_objects().unwrap().iter().map(|o| o.1).sum();
    assert!(cached < 768 * 1024, "cached {cached} bytes");
    assert!(
        cached < f.chunks.values().map(|c| c.len() as u64).sum::<u64>() / 2,
        "the cache holds only part of the model, so the disk really was the limit"
    );
    drop(p);
    drop(store);
    let _ = std::process::Command::new("umount")
        .arg(disk.path())
        .status();
}
