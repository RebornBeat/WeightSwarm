//! The weight provider: the single interface through which a runtime obtains
//! verified model bytes, whatever tier they come from.
//!
//! Guarantees:
//! * every byte handed out has been hashed against its content address;
//! * concurrent requests for one chunk share a single fetch (single-flight),
//!   and cancelling one requester never cancels the others;
//! * sources are tried fastest-tier-first, and a source that returns bad
//!   bytes is reported and skipped rather than trusted;
//! * work is admitted through priority lanes so prefetch and background
//!   traffic cannot starve inference-critical reads.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use futures::stream::{self, StreamExt, TryStreamExt};
use serde::Serialize;
use tokio::io::AsyncWriteExt;
use tokio::sync::OnceCell;
use ws_core::manifest::{ChunkSpan, Manifest, ManifestIndex, TensorEntry};
use ws_core::{Error, ObjectId, Result};
use ws_store::{ObjectSource, ObjectStore, RamCache, RamStats, Tier};

use crate::scheduler::{DEFAULT_WEIGHTS, Lane, Scheduler, SchedulerStats};

#[derive(Clone, Debug)]
pub struct ProviderConfig {
    /// Maximum chunk fetches in flight across all lanes.
    pub max_concurrent_fetches: usize,
    /// L2 RAM cache budget in bytes.
    pub ram_budget: u64,
    /// A second budget where chunks evicted from RAM are kept compressed (0: none). Worth it when the store is slower to
    /// read than the CPU is to unpack: a network, a hard disk.
    pub compressed_ram: u64,
    /// Lane weights: inference, prefetch, background, seeding.
    pub lane_weights: [u32; 4],
    /// Chunks requested concurrently by a single read.
    pub read_parallelism: usize,
    /// Serve tensors of linked model files in place from a read-only file mapping (see
    /// [`WeightProvider::map_tensor`]). Off, every tensor is read into memory.
    pub mmap: bool,
}

static COMPRESSED_RAM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The `compressed_ram` that [`ProviderConfig::default`] gives from now on.
pub fn set_default_compressed_ram(bytes: u64) {
    COMPRESSED_RAM.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

impl Default for ProviderConfig {
    fn default() -> Self {
        ProviderConfig {
            max_concurrent_fetches: 32,
            ram_budget: 512 * 1024 * 1024,
            compressed_ram: COMPRESSED_RAM.load(std::sync::atomic::Ordering::Relaxed),
            lane_weights: DEFAULT_WEIGHTS,
            read_parallelism: 8,
            // on unless WEIGHTSWARM_NO_MMAP is set (to anything), as WEIGHTSWARM_NO_SIMD turns SIMD off
            mmap: std::env::var_os("WEIGHTSWARM_NO_MMAP").is_none(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ReadOptions {
    pub lane: Lane,
    /// Fail with [`Error::DeadlineExceeded`] if the read takes longer.
    pub deadline: Option<Duration>,
}

impl Default for ReadOptions {
    fn default() -> Self {
        ReadOptions {
            lane: Lane::Inference,
            deadline: None,
        }
    }
}

impl ReadOptions {
    pub fn lane(lane: Lane) -> Self {
        ReadOptions {
            lane,
            deadline: None,
        }
    }
    pub fn with_deadline(mut self, d: Duration) -> Self {
        self.deadline = Some(d);
        self
    }
}

/// Verified bytes as an ordered list of shared segments, so a runtime that
/// can scatter-read gets zero-copy access.
#[derive(Clone, Debug, Default)]
pub struct Segments {
    parts: Vec<Bytes>,
    len: usize,
}

impl Segments {
    fn from_parts(parts: Vec<Bytes>) -> Self {
        let len = parts.iter().map(Bytes::len).sum();
        Segments { parts, len }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn parts(&self) -> &[Bytes] {
        &self.parts
    }
    /// One contiguous buffer; zero-copy when the data lies in one chunk.
    pub fn to_bytes(&self) -> Bytes {
        match self.parts.len() {
            0 => Bytes::new(),
            1 => self.parts[0].clone(),
            _ => {
                let mut b = BytesMut::with_capacity(self.len);
                for p in &self.parts {
                    b.extend_from_slice(p);
                }
                b.freeze()
            }
        }
    }
    /// Copies into `dst` (e.g. a pinned staging buffer). `dst.len()` must
    /// equal `self.len()`.
    pub fn copy_into(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() != self.len {
            return Err(Error::OutOfRange(format!(
                "destination is {} bytes, data is {}",
                dst.len(),
                self.len
            )));
        }
        let mut off = 0;
        for p in &self.parts {
            dst[off..off + p.len()].copy_from_slice(p);
            off += p.len();
        }
        Ok(())
    }
}

/// A verified tensor lying in place inside a shared file mapping.
#[derive(Clone)]
pub struct MappedTensor {
    pub info: TensorEntry,
    pub map: Arc<dyn AsRef<[u8]> + Send + Sync>,
    pub offset: usize,
    pub len: usize,
}

impl MappedTensor {
    pub fn bytes(&self) -> &[u8] {
        &(*self.map).as_ref()[self.offset..self.offset + self.len]
    }
}

#[derive(Clone, Debug)]
pub struct TensorView {
    pub info: TensorEntry,
    pub data: Segments,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyState {
    /// Nothing available without a remote fetch.
    Missing,
    /// A fetch for part of it is in flight.
    Fetching,
    /// Fully available on local disk.
    Local,
    /// Fully resident in the RAM tier.
    Resident,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Residency {
    pub state: ResidencyState,
    pub total_chunks: usize,
    pub in_ram: usize,
    pub on_local_disk: usize,
    pub in_flight: usize,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SourceStats {
    pub chunks: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ProviderStats {
    pub ram: RamStats,
    pub scheduler: SchedulerStats,
    pub chunk_requests: u64,
    pub ram_hits: u64,
    pub coalesced: u64,
    pub fetched_chunks: u64,
    pub fetched_bytes: u64,
    pub corrupt_chunks: u64,
    pub source_errors: u64,
    /// Chunks served but not cached because the disk cache could not take them (for example it was full).
    pub l3_write_failures: u64,
    pub per_source: std::collections::BTreeMap<String, SourceStats>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PrefetchReport {
    pub requested: usize,
    pub completed: usize,
    pub failed: usize,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct VerifyReport {
    pub chunks_checked: usize,
    pub bytes_checked: u64,
    pub unavailable: Vec<ObjectId>,
    pub corrupt_replaced: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ExportReport {
    pub files: usize,
    pub bytes: u64,
}

#[derive(Default)]
struct Counters {
    chunk_requests: AtomicU64,
    ram_hits: AtomicU64,
    coalesced: AtomicU64,
    fetched_chunks: AtomicU64,
    fetched_bytes: AtomicU64,
    corrupt: AtomicU64,
    source_errors: AtomicU64,
    /// Chunks that could not be written through to the disk cache (the read itself still succeeded).
    l3_write_failures: AtomicU64,
    /// Until this many milliseconds after start, a full disk is not retried on every chunk.
    l3_full_until_ms: AtomicU64,
}

type SharedResult = std::result::Result<Bytes, Arc<Error>>;

/// How long a full disk is left alone after making room did not help.
const FULL_DISK_COOLDOWN_MS: u64 = 30_000;

fn now_ms(inner: &Inner) -> u64 {
    inner.started.elapsed().as_millis() as u64
}

/// Caches a verified chunk on disk. A failure never fails the read that fetched it: a full disk first
/// evicts what the store is allowed to evict (unreferenced and unpinned objects) and retries once,
/// and if that does not help the disk is left alone for a while instead of failing every chunk.
fn write_through(inner: &Inner, l3: &ws_store::ObjectStore, id: &ObjectId, data: &[u8]) {
    let c = &inner.counters;
    if now_ms(inner) < c.l3_full_until_ms.load(Ordering::Relaxed) {
        c.l3_write_failures.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let mut result = l3.put_trusted(id, data);
    if let Err(e) = &result
        && e.is_storage_full()
    {
        let freed = l3.make_room(data.len() as u64 * 4).unwrap_or(0);
        tracing::warn!(object = %id, freed, "the disk cache is full; evicted what could be and retrying");
        result = l3.put_trusted(id, data);
    }
    if let Err(e) = result {
        c.l3_write_failures.fetch_add(1, Ordering::Relaxed);
        if e.is_storage_full() {
            c.l3_full_until_ms
                .store(now_ms(inner) + FULL_DISK_COOLDOWN_MS, Ordering::Relaxed);
            tracing::warn!(error = %e, "the disk cache is still full; serving without caching for {}s", FULL_DISK_COOLDOWN_MS / 1000);
        } else {
            tracing::warn!(object = %id, error = %e, "could not write through to L3");
        }
    }
}

struct Flight {
    cell: OnceCell<SharedResult>,
}

struct Inner {
    manifest: Arc<Manifest>,
    index: ManifestIndex,
    sources: Vec<Arc<dyn ObjectSource>>,
    l3: Option<ObjectStore>,
    ram: RamCache,
    sched: Scheduler,
    inflight: Mutex<HashMap<ObjectId, Weak<Flight>>>,
    counters: Counters,
    per_source: Mutex<std::collections::BTreeMap<String, SourceStats>>,
    cfg: ProviderConfig,
    started: std::time::Instant,
}

#[derive(Clone)]
pub struct WeightProvider {
    inner: Arc<Inner>,
}

fn tier_rank(t: Tier) -> u8 {
    match t {
        Tier::Ram => 0,
        Tier::LocalDisk => 1,
        Tier::Lan => 2,
        Tier::Swarm => 3,
    }
}

/// Rebuilds an owned error from a shared one (errors hold non-Clone I/O).
fn own(e: &Arc<Error>) -> Error {
    match &**e {
        Error::Unavailable(id) => Error::Unavailable(*id),
        Error::Integrity { id, reason } => Error::Integrity {
            id: *id,
            reason: reason.clone(),
        },
        Error::Io(io) => Error::Io(std::io::Error::new(io.kind(), io.to_string())),
        Error::Cancelled => Error::Cancelled,
        other => Error::Store(other.to_string()),
    }
}

async fn verify_bytes(data: &Bytes, id: &ObjectId, expected_len: u32) -> bool {
    if data.len() != expected_len as usize {
        return false;
    }
    if data.len() < 16 * 1024 {
        return ObjectId::of(data) == *id;
    }
    let d = data.clone();
    let id = *id;
    tokio::task::spawn_blocking(move || ObjectId::of(&d) == id)
        .await
        .unwrap_or(false)
}

impl WeightProvider {
    pub fn new(
        manifest: Manifest,
        mut sources: Vec<Arc<dyn ObjectSource>>,
        l3: Option<ObjectStore>,
        cfg: ProviderConfig,
    ) -> Result<Self> {
        manifest.validate()?;
        sources.sort_by_key(|s| tier_rank(s.tier()));
        let index = ManifestIndex::new(&manifest);
        Ok(WeightProvider {
            inner: Arc::new(Inner {
                manifest: Arc::new(manifest),
                index,
                sources,
                l3,
                ram: RamCache::with_compressed(cfg.ram_budget, cfg.compressed_ram),
                sched: Scheduler::new(cfg.max_concurrent_fetches, cfg.lane_weights),
                inflight: Mutex::new(HashMap::new()),
                counters: Counters::default(),
                per_source: Mutex::new(Default::default()),
                cfg,
                started: std::time::Instant::now(),
            }),
        })
    }

    /// A provider over the local store: copied objects and zero-copy links.
    pub fn open_local(store: &ObjectStore, root: &ObjectId, cfg: ProviderConfig) -> Result<Self> {
        let env = store.load_envelope(root)?;
        let mut sources = ws_store::local_sources(store)?;
        // a model imported from a URL keeps a web seed: its chunks can be fetched from the origin on demand
        sources.extend(ws_store::web::web_sources(store, root, &env.manifest)?);
        Self::new(env.manifest, sources, Some(store.clone()), cfg)
    }

    /// One chunk of the package, from wherever it can be had.
    pub async fn chunk(&self, c: &ws_core::ChunkRef, lane: Lane) -> Result<Bytes> {
        self.fetch_chunk(c.id, c.len, lane, false).await
    }

    pub fn manifest(&self) -> &Manifest {
        &self.inner.manifest
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorEntry> {
        self.inner
            .manifest
            .tensor(name)
            .ok_or_else(|| Error::TensorNotFound(name.to_string()))
    }

    // ─────────────────────────── chunk layer ───────────────────────────

    async fn fetch_chunk(
        &self,
        id: ObjectId,
        len: u32,
        lane: Lane,
        admit_ram: bool,
    ) -> Result<Bytes> {
        let inner = &self.inner;
        inner
            .counters
            .chunk_requests
            .fetch_add(1, Ordering::Relaxed);
        if let Some(b) = inner.ram.get(&id) {
            inner.counters.ram_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(b);
        }
        let flight = {
            let mut map = inner.inflight.lock().unwrap_or_else(|p| p.into_inner());
            match map.get(&id).and_then(Weak::upgrade) {
                Some(f) => {
                    inner.counters.coalesced.fetch_add(1, Ordering::Relaxed);
                    f
                }
                None => {
                    let f = Arc::new(Flight {
                        cell: OnceCell::new(),
                    });
                    map.insert(id, Arc::downgrade(&f));
                    f
                }
            }
        };
        let this = self.clone();
        let res = flight
            .cell
            .get_or_init(|| async move {
                this.load_chunk(id, len, lane, admit_ram)
                    .await
                    .map_err(Arc::new)
            })
            .await;
        {
            let mut map = inner.inflight.lock().unwrap_or_else(|p| p.into_inner());
            if map
                .get(&id)
                .is_some_and(|w| w.upgrade().is_none_or(|f| Arc::ptr_eq(&f, &flight)))
            {
                map.remove(&id);
            }
        }
        res.clone().map_err(|e| own(&e))
    }

    async fn load_chunk(
        &self,
        id: ObjectId,
        len: u32,
        lane: Lane,
        admit_ram: bool,
    ) -> Result<Bytes> {
        let inner = &self.inner;
        let _permit = inner.sched.acquire(lane).await;
        if let Some(b) = inner.ram.get(&id) {
            return Ok(b);
        }
        // Peers come and go: what nobody delivers now may be had in a moment. What is not on this machine's disk will not be.
        let remote = inner.sources.iter().any(|s| s.tier() != Tier::LocalDisk);
        let waits: &[u64] = if remote { &[0, 500, 2000] } else { &[0] };
        for wait in waits {
            if *wait > 0 {
                tokio::time::sleep(Duration::from_millis(*wait)).await;
            }
            // what a source has in memory already comes before any other
            let at_hand = inner.sources.iter().filter(|s| s.at_hand(&id));
            let others = inner.sources.iter().filter(|s| !s.at_hand(&id));
            for src in at_hand.chain(others).collect::<Vec<_>>() {
                let data = match src.fetch(&id, len).await {
                    Ok(Some(d)) => d,
                    Ok(None) => continue,
                    Err(e) => {
                        inner.counters.source_errors.fetch_add(1, Ordering::Relaxed);
                        tracing::warn!(source = src.name(), object = %id, error = %e, "source failed; trying next");
                        continue;
                    }
                };
                if !verify_bytes(&data, &id, len).await {
                    inner.counters.corrupt.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(source = src.name(), object = %id, "source returned corrupt data; skipping");
                    src.report_corrupt(&id).await;
                    continue;
                }
                inner
                    .counters
                    .fetched_chunks
                    .fetch_add(1, Ordering::Relaxed);
                inner
                    .counters
                    .fetched_bytes
                    .fetch_add(data.len() as u64, Ordering::Relaxed);
                {
                    let mut ps = inner.per_source.lock().unwrap_or_else(|p| p.into_inner());
                    let e = ps.entry(src.name().to_string()).or_default();
                    e.chunks += 1;
                    e.bytes += data.len() as u64;
                }
                if src.admit_to_l3()
                    && let Some(l3) = inner.l3.clone()
                {
                    let d = data.clone();
                    let inner2 = inner.clone();
                    tokio::task::spawn_blocking(move || write_through(&inner2, &l3, &id, &d));
                }
                if admit_ram {
                    inner.ram.insert(id, data.clone());
                }
                return Ok(data);
            }
        }
        Err(Error::Unavailable(id))
    }

    async fn read_spans(
        &self,
        spans: Vec<ChunkSpan>,
        opts: ReadOptions,
        admit_ram: bool,
    ) -> Result<Segments> {
        let this = self.clone();
        let fut = async move {
            let parts: Vec<Bytes> = stream::iter(spans)
                .map(|s| {
                    let this = this.clone();
                    async move {
                        let chunk = this
                            .fetch_chunk(s.id, s.chunk_len, opts.lane, admit_ram)
                            .await?;
                        Ok::<Bytes, Error>(chunk.slice(s.skip as usize..(s.skip + s.take) as usize))
                    }
                })
                .buffered(self.inner.cfg.read_parallelism.max(1))
                .try_collect()
                .await?;
            Ok(Segments::from_parts(parts))
        };
        match opts.deadline {
            Some(d) => tokio::time::timeout(d, fut)
                .await
                .map_err(|_| Error::DeadlineExceeded)?,
            None => fut.await,
        }
    }

    // ─────────────────────────── public reads ───────────────────────────

    pub async fn read_tensor(&self, name: &str, opts: ReadOptions) -> Result<TensorView> {
        let info = self.tensor_info(name)?.clone();
        let spans = self.inner.index.spans(
            &self.inner.manifest,
            info.file as usize,
            info.offset,
            info.len,
        )?;
        let data = self.read_spans(spans, opts, true).await?;
        Ok(TensorView { info, data })
    }

    /// A tensor's bytes in place inside a read-only mapping of the user's original model file,
    /// with no copy of the weights in this process: the operating system pages them in on use and
    /// can drop them again under memory pressure.
    ///
    /// Every chunk the tensor covers is hashed against its content id before the window is
    /// returned, so mapped weights are verified exactly like read ones. `Ok(None)` means mapping is
    /// not possible and the caller should use [`WeightProvider::read_tensor`]: mapping is switched
    /// off, a chunk is not served by a linked local file, the chunks are not one contiguous run of a
    /// single file, the file changed since import, or a chunk failed verification (the ordinary read
    /// path then reports and routes around it). The usual `mmap` caveat applies: truncating or
    /// rewriting the model file while it is mapped can fault the process.
    pub async fn map_tensor(&self, name: &str) -> Result<Option<MappedTensor>> {
        if !self.inner.cfg.mmap {
            return Ok(None);
        }
        let info = self.tensor_info(name)?.clone();
        let spans = self.inner.index.spans(
            &self.inner.manifest,
            info.file as usize,
            info.offset,
            info.len,
        )?;
        let Some(first) = spans.first() else {
            return Ok(None);
        };
        let mut chunks: Vec<(ChunkSpan, ws_store::MappedChunk)> = Vec::with_capacity(spans.len());
        for s in &spans {
            let hit = self
                .inner
                .sources
                .iter()
                .filter(|x| x.tier() == Tier::LocalDisk)
                .find_map(|x| x.map_chunk(&s.id));
            match hit {
                Some(m) if m.len == s.chunk_len as usize => chunks.push((*s, m)),
                _ => return Ok(None),
            }
        }
        // one file, one unbroken run
        let map = chunks[0].1.map.clone();
        let start = chunks[0].1.offset + first.skip as usize;
        for w in chunks.windows(2) {
            let (a, b) = (&w[0].1, &w[1].1);
            if !std::ptr::addr_eq(Arc::as_ptr(&a.map), Arc::as_ptr(&b.map))
                || b.offset != a.offset + a.len
                || w[1].0.skip != 0
            {
                return Ok(None);
            }
        }
        let checked = tokio::task::spawn_blocking(move || {
            chunks.iter().all(|(s, m)| ObjectId::of(m.bytes()) == s.id)
        })
        .await
        .map_err(|e| Error::Store(format!("blocking task failed: {e}")))?;
        if !checked {
            self.inner.counters.corrupt.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                tensor = name,
                "mapped model file does not match its manifest; falling back to a checked read"
            );
            return Ok(None);
        }
        let len = info.len as usize;
        Ok(Some(MappedTensor {
            info,
            map,
            offset: start,
            len,
        }))
    }

    /// Reads an arbitrary byte range of a manifest file.
    pub async fn read_range(
        &self,
        file: &str,
        offset: u64,
        len: u64,
        opts: ReadOptions,
    ) -> Result<Segments> {
        let idx = self
            .inner
            .manifest
            .file_index(file)
            .ok_or_else(|| Error::NotFound(format!("file '{file}' in manifest")))?;
        let spans = self
            .inner
            .index
            .spans(&self.inner.manifest, idx, offset, len)?;
        self.read_spans(spans, opts, true).await
    }

    // ───────────────────────────── residency ────────────────────────────

    pub fn residency(&self, tensor: &str) -> Result<Residency> {
        let info = self.tensor_info(tensor)?;
        let spans = self.inner.index.spans(
            &self.inner.manifest,
            info.file as usize,
            info.offset,
            info.len,
        )?;
        let mut ids: Vec<ObjectId> = spans.iter().map(|s| s.id).collect();
        ids.sort();
        ids.dedup();
        let inner = &self.inner;
        let flight = inner.inflight.lock().unwrap_or_else(|p| p.into_inner());
        let (mut in_ram, mut disk, mut fly) = (0, 0, 0);
        for id in &ids {
            if inner.ram.contains(id) {
                in_ram += 1;
            } else if inner
                .sources
                .iter()
                .any(|s| s.tier() == Tier::LocalDisk && s.contains(id))
            {
                disk += 1;
            } else if flight.get(id).and_then(Weak::upgrade).is_some() {
                fly += 1;
            }
        }
        let total = ids.len();
        let state = if total == 0 || in_ram == total {
            ResidencyState::Resident
        } else if in_ram + disk == total {
            ResidencyState::Local
        } else if fly > 0 {
            ResidencyState::Fetching
        } else {
            ResidencyState::Missing
        };
        Ok(Residency {
            state,
            total_chunks: total,
            in_ram,
            on_local_disk: disk,
            in_flight: fly,
        })
    }

    // ───────────────────────────── prefetch ─────────────────────────────

    /// Starts fetching `tensors` in the given order on `lane`. The returned
    /// handle can cancel the work; chunks already fetched stay cached.
    pub fn prefetch_tensors(&self, tensors: &[&str], lane: Lane) -> Result<PrefetchHandle> {
        let mut seen = std::collections::HashSet::new();
        let mut spans = Vec::new();
        for name in tensors {
            let info = self.tensor_info(name)?;
            for s in self.inner.index.spans(
                &self.inner.manifest,
                info.file as usize,
                info.offset,
                info.len,
            )? {
                if seen.insert(s.id) {
                    spans.push(s);
                }
            }
        }
        Ok(self.spawn_prefetch(spans, lane))
    }

    /// Prefetches every chunk of the model in file order.
    pub fn prefetch_all(&self, lane: Lane) -> PrefetchHandle {
        let mut seen = std::collections::HashSet::new();
        let mut spans = Vec::new();
        for (fi, f) in self.inner.manifest.files.iter().enumerate() {
            if let Ok(s) = self.inner.index.spans(&self.inner.manifest, fi, 0, f.size) {
                spans.extend(s.into_iter().filter(|s| seen.insert(s.id)));
            }
        }
        self.spawn_prefetch(spans, lane)
    }

    fn spawn_prefetch(&self, spans: Vec<ChunkSpan>, lane: Lane) -> PrefetchHandle {
        let progress = Arc::new(PrefetchProgress {
            requested: spans.len(),
            completed: AtomicU64::new(0),
            failed: AtomicU64::new(0),
        });
        let this = self.clone();
        let p = progress.clone();
        let par = self.inner.cfg.max_concurrent_fetches.max(1);
        let task = tokio::spawn(async move {
            stream::iter(spans)
                .map(|s| {
                    let this = this.clone();
                    let p = p.clone();
                    async move {
                        match this.fetch_chunk(s.id, s.chunk_len, lane, true).await {
                            Ok(_) => p.completed.fetch_add(1, Ordering::Relaxed),
                            Err(_) => p.failed.fetch_add(1, Ordering::Relaxed),
                        };
                    }
                })
                .buffer_unordered(par)
                .for_each(|_| async {})
                .await;
        });
        PrefetchHandle { task, progress }
    }

    // ───────────────────────── verify / export ──────────────────────────

    /// Verifies that every chunk of the model can be obtained and hashes
    /// correctly, without disturbing the RAM cache.
    pub async fn verify(&self, lane: Lane) -> Result<VerifyReport> {
        let corrupt_before = self.inner.counters.corrupt.load(Ordering::Relaxed);
        let mut seen = std::collections::HashSet::new();
        let chunks: Vec<_> = self
            .inner
            .manifest
            .chunk_ids()
            .filter(|c| seen.insert(c.id))
            .copied()
            .collect();
        let par = self.inner.cfg.read_parallelism.max(1) * 2;
        let results: Vec<(ObjectId, u32, bool)> = stream::iter(chunks)
            .map(|c| {
                let this = self.clone();
                async move {
                    (
                        c.id,
                        c.len,
                        this.fetch_chunk(c.id, c.len, lane, false).await.is_ok(),
                    )
                }
            })
            .buffer_unordered(par)
            .collect()
            .await;
        let mut rep = VerifyReport {
            chunks_checked: results.len(),
            ..Default::default()
        };
        for (id, len, ok) in results {
            if ok {
                rep.bytes_checked += len as u64;
            } else {
                rep.unavailable.push(id);
            }
        }
        rep.unavailable.sort();
        rep.corrupt_replaced = self.inner.counters.corrupt.load(Ordering::Relaxed) - corrupt_before;
        Ok(rep)
    }

    /// Fetches everything that is not here yet, in stretches of neighbouring chunks. Nodes that fill at the same time share the
    /// work: `me` takes the stretches that fall to it first, and those of the `others` afterwards, when most of them can be had from
    /// these. So a model's origin is asked for each part about once between them. `arrived` is told of every few chunks, to tell
    /// others. `only` limits it to these chunks.
    pub async fn fill<F, Fut>(
        &self,
        me: &[u8],
        others: &[Vec<u8>],
        only: Option<&std::collections::BTreeSet<ObjectId>>,
        mut arrived: F,
    ) -> Result<VerifyReport>
    where
        F: FnMut(Vec<ObjectId>) -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        const TELL: usize = 16;
        const ROUNDS: u32 = 4;
        let here = |id: &ObjectId| {
            let disk = |s: &&Arc<dyn ObjectSource>| s.tier() == Tier::LocalDisk;
            self.inner
                .sources
                .iter()
                .filter(disk)
                .any(|s| s.contains(id))
        };
        let mut seen = std::collections::HashSet::new();
        let mut stretches: std::collections::BTreeMap<(usize, u64), Vec<ws_core::ChunkRef>> =
            Default::default();
        for (i, f) in self.inner.manifest.files.iter().enumerate() {
            let mut at = 0u64;
            for c in &f.chunks {
                if seen.insert(c.id) && !here(&c.id) && only.is_none_or(|o| o.contains(&c.id)) {
                    stretches
                        .entry((i, at / ws_store::web::STRETCH))
                        .or_default()
                        .push(*c);
                }
                at += u64::from(c.len);
            }
        }
        let mut order: Vec<_> = stretches.into_iter().collect();
        let weight = |who: &[u8], (f, s): &(usize, u64)| {
            let mut h = blake3::Hasher::new();
            h.update(who)
                .update(&(*f as u64).to_le_bytes())
                .update(&s.to_le_bytes());
            *h.finalize().as_bytes()
        };
        order.sort_by_cached_key(|(at, _)| {
            let mine = weight(me, at);
            match others.iter().map(|o| weight(o, at)).min() {
                // another's: begin with what it will come to last, and meet it in the middle
                Some(o) if o < mine => (true, o.map(|b| !b)),
                _ => (false, mine),
            }
        });
        let one = |c: ws_core::ChunkRef| async move {
            let ok = self
                .fetch_chunk(c.id, c.len, Lane::Background, false)
                .await
                .is_ok();
            // written behind the reader's back: it counts, and others are told, once it is on disk
            if ok && let Some(l3) = &self.inner.l3 {
                for _ in 0..250 {
                    if l3.contains(&c.id) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
            (c, ok)
        };
        let par = self.inner.cfg.read_parallelism.max(1) * 2;
        let mut rep = VerifyReport::default();
        let mut todo: Vec<ws_core::ChunkRef> = order.into_iter().flat_map(|s| s.1).collect();
        rep.chunks_checked = todo.len();
        for round in 0..ROUNDS {
            if round > 0 {
                // a peer that was overloaded or restarting may do now, and so may one that has the chunk only by now
                tokio::time::sleep(Duration::from_secs(1 << round)).await;
            }
            let mut failed = Vec::new();
            let mut batch = Vec::new();
            let mut results = stream::iter(std::mem::take(&mut todo))
                .map(one)
                .buffer_unordered(par);
            // telling others goes on beside the fetching, which must not stand still meanwhile
            let mut telling = stream::FuturesUnordered::new();
            loop {
                tokio::select! {
                    r = results.next() => match r {
                        Some((c, true)) => {
                            rep.bytes_checked += u64::from(c.len);
                            batch.push(c.id);
                            if batch.len() >= TELL {
                                telling.push(arrived(std::mem::take(&mut batch)));
                            }
                        }
                        Some((c, false)) => failed.push(c),
                        None => break,
                    },
                    Some(()) = telling.next(), if !telling.is_empty() => {}
                }
            }
            if !batch.is_empty() {
                telling.push(arrived(batch));
            }
            while telling.next().await.is_some() {}
            todo = failed;
            if todo.is_empty() {
                break;
            }
        }
        rep.unavailable = todo.iter().map(|c| c.id).collect();
        Ok(rep)
    }

    /// Reconstructs the model's files under `dest`, verifying each file's
    /// end-to-end hash before it becomes visible.
    pub async fn export(&self, dest: &Path, opts: ReadOptions) -> Result<ExportReport> {
        let mut report = ExportReport::default();
        for f in &self.inner.manifest.files {
            let target: PathBuf = f.path.split('/').fold(dest.to_path_buf(), |p, c| p.join(c));
            if let Some(parent) = target.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            let tmp = target.with_file_name(format!(
                ".{}.partial",
                target
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("file")
            ));
            let result: Result<()> = async {
                let mut out = tokio::fs::File::create(&tmp).await?;
                let mut hasher = blake3::Hasher::new();
                let mut stream = stream::iter(f.chunks.iter().copied())
                    .map(|c| {
                        let this = self.clone();
                        async move { this.fetch_chunk(c.id, c.len, opts.lane, false).await }
                    })
                    .buffered(self.inner.cfg.read_parallelism.max(1));
                let mut written = 0u64;
                while let Some(chunk) = stream.next().await {
                    let chunk = chunk?;
                    hasher.update(&chunk);
                    out.write_all(&chunk).await?;
                    written += chunk.len() as u64;
                }
                drop(stream);
                out.flush().await?;
                out.sync_all().await?;
                let got: ObjectId = hasher.finalize().into();
                if written != f.size || got != f.blake3 {
                    return Err(Error::Integrity {
                        id: f.blake3,
                        reason: format!(
                            "reconstructed '{}' does not match its manifest hash",
                            f.path
                        ),
                    });
                }
                tokio::fs::rename(&tmp, &target).await?;
                Ok(())
            }
            .await;
            if let Err(e) = result {
                let _ = tokio::fs::remove_file(&tmp).await;
                return Err(e);
            }
            report.files += 1;
            report.bytes += f.size;
        }
        Ok(report)
    }

    pub fn stats(&self) -> ProviderStats {
        let c = &self.inner.counters;
        ProviderStats {
            ram: self.inner.ram.stats(),
            scheduler: self.inner.sched.stats(),
            chunk_requests: c.chunk_requests.load(Ordering::Relaxed),
            ram_hits: c.ram_hits.load(Ordering::Relaxed),
            coalesced: c.coalesced.load(Ordering::Relaxed),
            fetched_chunks: c.fetched_chunks.load(Ordering::Relaxed),
            fetched_bytes: c.fetched_bytes.load(Ordering::Relaxed),
            corrupt_chunks: c.corrupt.load(Ordering::Relaxed),
            source_errors: c.source_errors.load(Ordering::Relaxed),
            l3_write_failures: c.l3_write_failures.load(Ordering::Relaxed),
            per_source: self
                .inner
                .per_source
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone(),
        }
    }
}

struct PrefetchProgress {
    requested: usize,
    completed: AtomicU64,
    failed: AtomicU64,
}

/// Handle to a running prefetch. Dropping it lets the work finish; call
/// [`cancel`](Self::cancel) to stop it.
pub struct PrefetchHandle {
    task: tokio::task::JoinHandle<()>,
    progress: Arc<PrefetchProgress>,
}

impl PrefetchHandle {
    pub fn progress(&self) -> PrefetchReport {
        PrefetchReport {
            requested: self.progress.requested,
            completed: self.progress.completed.load(Ordering::Relaxed) as usize,
            failed: self.progress.failed.load(Ordering::Relaxed) as usize,
        }
    }

    pub fn is_finished(&self) -> bool {
        self.task.is_finished()
    }

    /// Stops issuing new fetches and abandons in-flight ones (single-flight
    /// fetches that other readers wait on continue for those readers).
    pub fn cancel(&self) {
        self.task.abort();
    }

    /// Waits for completion; `Err(Cancelled)` if it was cancelled.
    pub async fn join(self) -> Result<PrefetchReport> {
        let p = self.progress.clone();
        match self.task.await {
            Ok(()) => Ok(PrefetchReport {
                requested: p.requested,
                completed: p.completed.load(Ordering::Relaxed) as usize,
                failed: p.failed.load(Ordering::Relaxed) as usize,
            }),
            Err(e) if e.is_cancelled() => Err(Error::Cancelled),
            Err(e) => Err(Error::Store(format!("prefetch task failed: {e}"))),
        }
    }
}
