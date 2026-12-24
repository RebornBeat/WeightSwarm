//! The L3 tier: a crash-safe, content-addressed object store on local disk.
//!
//! Layout:
//! ```text
//! <root>/objects/ab/abcdef…     chunk bytes (name = BLAKE3 hex)
//! <root>/manifests/<root>.json  signed manifest envelopes
//! <root>/links/<root>.json      zero-copy import records
//! <root>/pins/<root>            pinned manifests (protected from eviction)
//! <root>/tmp/                   in-flight writes
//! ```
//! Objects become visible only through an atomic rename, and every read is
//! verified against the object's own name, so torn or bit-rotted files are
//! detected and discarded rather than served.

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};
use ws_core::builder::ChunkSink;
use ws_core::signing::Envelope;
use ws_core::{Error, ObjectId, Result};

use crate::fsutil;

#[derive(Clone, Debug)]
pub struct ObjectStore {
    root: Arc<PathBuf>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct StoreStats {
    pub objects: u64,
    pub bytes: u64,
}

/// What is remembered of a removed manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct Tombstone {
    pub root: ObjectId,
    pub name: String,
    pub revision: String,
    pub removed_unix: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct GcReport {
    pub orphans_removed: u64,
    pub orphan_bytes: u64,
    pub evicted: u64,
    pub evicted_bytes: u64,
    pub remaining_bytes: u64,
}

/// Record of a zero-copy import: chunks are served from the original files.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinkRecord {
    pub manifest: ObjectId,
    pub base: PathBuf,
    pub files: Vec<LinkFile>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinkFile {
    pub path: String,
    pub size: u64,
    pub mtime_ns: Option<u128>,
}

/// The on-disk layout this build reads and writes. Raise it when the layout changes and add the
/// step that converts the previous layout to [`migrate`].
pub const STORE_FORMAT: u32 = 1;

const FORMAT_FILE: &str = "FORMAT";

fn check_format(root: &Path) -> Result<()> {
    let path = root.join(FORMAT_FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()), // a new store, or one from before the marker (format 1)
        Err(e) => return Err(e.into()),
    };
    let found: u32 = text.trim().parse().map_err(|_| {
        Error::Store(format!(
            "{} is not a valid store format marker",
            path.display()
        ))
    })?;
    if found > STORE_FORMAT {
        return Err(Error::Store(format!(
            "the store at {} has format {found}, but this WeightSwarm understands up to {STORE_FORMAT}; it was written by a newer release and is left untouched. Upgrade WeightSwarm or use another --home",
            root.display()
        )));
    }
    migrate(root, found)
}

/// Brings a store of an older format up to [`STORE_FORMAT`], one version at a time. Format 1 is the
/// first and only one so far, so there is nothing to convert yet; the loop is where each future step
/// goes (and must be crash-safe: the marker is rewritten only after a step completes).
fn migrate(root: &Path, from: u32) -> Result<()> {
    let mut at = from;
    while at < STORE_FORMAT {
        match at {
            0 => {} // before the marker existed the layout was already format 1's
            n => return Err(Error::Store(format!("no migration from store format {n}"))),
        }
        at += 1;
        fsutil::write_atomic(
            &root.join("tmp"),
            &root.join(FORMAT_FILE),
            at.to_string().as_bytes(),
            true,
        )?;
    }
    Ok(())
}

fn write_format(root: &Path) -> Result<()> {
    let path = root.join(FORMAT_FILE);
    if !path.exists() {
        fsutil::write_atomic(
            &root.join("tmp"),
            &path,
            STORE_FORMAT.to_string().as_bytes(),
            true,
        )?;
    }
    Ok(())
}

impl ObjectStore {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root: PathBuf = root.into();
        // The format marker is checked before anything is created or changed, so a store written by a
        // newer release is refused untouched rather than half-converted.
        check_format(&root)?;
        for d in ["objects", "manifests", "links", "pins", "tmp"] {
            std::fs::create_dir_all(root.join(d))?;
        }
        write_format(&root)?;
        // Writes interrupted by a crash leave only tmp files; reclaim them.
        if let Ok(rd) = std::fs::read_dir(root.join("tmp")) {
            let cutoff = SystemTime::now() - Duration::from_secs(3600);
            for e in rd.flatten() {
                if e.metadata()
                    .and_then(|m| m.modified())
                    .is_ok_and(|t| t < cutoff)
                {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
        Ok(ObjectStore {
            root: Arc::new(root),
        })
    }

    /// Frees at least `need` bytes (when that much can be freed) by removing objects no manifest
    /// references and then the least recently used objects of unpinned manifests; pinned models are
    /// never touched. Returns the bytes actually freed. Used when a write hit a full disk.
    pub fn make_room(&self, need: u64) -> Result<u64> {
        let before = self.stats()?.bytes;
        let report = self.gc(Some(before.saturating_sub(need)))?;
        Ok(before.saturating_sub(report.remaining_bytes))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn tmp(&self) -> PathBuf {
        self.root.join("tmp")
    }

    pub fn object_path(&self, id: &ObjectId) -> PathBuf {
        let hex = id.to_hex();
        self.root.join("objects").join(&hex[..2]).join(hex)
    }

    // ───────────── objects ─────────────

    /// Stores `data` after verifying it hashes to `id`. Returns true when the
    /// object was newly written.
    pub fn put(&self, id: &ObjectId, data: &[u8]) -> Result<bool> {
        if ObjectId::of(data) != *id {
            return Err(Error::Integrity {
                id: *id,
                reason: "data does not hash to the claimed id".into(),
            });
        }
        self.put_trusted(id, data)
    }

    /// Like [`put`](Self::put) for callers that have already hashed `data`.
    pub fn put_trusted(&self, id: &ObjectId, data: &[u8]) -> Result<bool> {
        let path = self.object_path(id);
        if path.is_file() {
            return Ok(false);
        }
        fsutil::write_atomic(&self.tmp(), &path, data, false)?;
        Ok(true)
    }

    pub fn contains(&self, id: &ObjectId) -> bool {
        self.object_path(id).is_file()
    }

    /// Raw read without verification (the caller verifies).
    pub fn get_unverified(&self, id: &ObjectId) -> std::io::Result<Option<Vec<u8>>> {
        match std::fs::read(self.object_path(id)) {
            Ok(d) => Ok(Some(d)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Verified read. A corrupt object is deleted and reported as absent.
    pub fn get(&self, id: &ObjectId) -> Result<Option<Vec<u8>>> {
        let Some(data) = self.get_unverified(id)? else {
            return Ok(None);
        };
        if ObjectId::of(&data) != *id {
            tracing::warn!(object = %id, "corrupt object in store; discarding");
            self.remove(id)?;
            return Ok(None);
        }
        self.touch(id);
        Ok(Some(data))
    }

    /// Refreshes the access time used for eviction ordering (rate-limited).
    pub fn touch(&self, id: &ObjectId) {
        let path = self.object_path(id);
        let stale = std::fs::metadata(&path)
            .and_then(|m| m.modified())
            .is_ok_and(|t| t.elapsed().unwrap_or_default() > Duration::from_secs(3600));
        if stale && let Ok(f) = std::fs::OpenOptions::new().write(true).open(&path) {
            let _ = f.set_modified(SystemTime::now());
        }
    }

    pub fn remove(&self, id: &ObjectId) -> Result<u64> {
        let path = self.object_path(id);
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        match std::fs::remove_file(&path) {
            Ok(()) => Ok(size),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(0),
            Err(e) => Err(e.into()),
        }
    }

    /// Every object with its size and last-access time.
    pub fn list_objects(&self) -> Result<Vec<(ObjectId, u64, SystemTime)>> {
        let mut out = Vec::new();
        for shard in std::fs::read_dir(self.root.join("objects"))? {
            let shard = shard?;
            if !shard.file_type()?.is_dir() {
                continue;
            }
            for e in std::fs::read_dir(shard.path())? {
                let e = e?;
                let Some(id) = e
                    .file_name()
                    .to_str()
                    .and_then(|n| ObjectId::from_hex(n).ok())
                else {
                    continue;
                };
                let m = e.metadata()?;
                out.push((id, m.len(), m.modified().unwrap_or(SystemTime::UNIX_EPOCH)));
            }
        }
        Ok(out)
    }

    pub fn stats(&self) -> Result<StoreStats> {
        let list = self.list_objects()?;
        Ok(StoreStats {
            objects: list.len() as u64,
            bytes: list.iter().map(|o| o.1).sum(),
        })
    }

    // ───────────── manifests ─────────────

    fn manifest_path(&self, root: &ObjectId) -> PathBuf {
        self.root.join("manifests").join(format!("{root}.json"))
    }

    /// Saves an envelope, merging signatures with any existing copy.
    pub fn save_envelope(&self, env: &Envelope) -> Result<ObjectId> {
        env.manifest.validate()?;
        let root = env.root_id()?;
        let mut merged = env.clone();
        if let Ok(existing) = self.load_envelope(&root) {
            for s in existing.signatures {
                if !merged.signatures.iter().any(|m| m.key == s.key) {
                    merged.signatures.push(s);
                }
            }
        }
        fsutil::write_atomic(
            &self.tmp(),
            &self.manifest_path(&root),
            &merged.to_json()?,
            true,
        )?;
        // storing it again is a decision to have it
        self.clear_tombstone(&root)?;
        Ok(root)
    }

    pub fn load_envelope(&self, root: &ObjectId) -> Result<Envelope> {
        let bytes = match std::fs::read(self.manifest_path(root)) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(Error::NotFound(format!("manifest {root}")));
            }
            Err(e) => return Err(e.into()),
        };
        let env = Envelope::from_json(&bytes)?;
        if env.root_id()? != *root {
            return Err(Error::InvalidManifest(format!(
                "stored manifest {root} does not match its content hash"
            )));
        }
        Ok(env)
    }

    pub fn list_manifests(&self) -> Result<Vec<(ObjectId, Envelope)>> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(self.root.join("manifests"))? {
            let e = e?;
            let name = e.file_name();
            let Some(stem) = name.to_str().and_then(|n| n.strip_suffix(".json")) else {
                continue;
            };
            let Ok(id) = ObjectId::from_hex(stem) else {
                continue;
            };
            match self.load_envelope(&id) {
                Ok(env) => out.push((id, env)),
                Err(err) => {
                    tracing::warn!(manifest = %id, error = %err, "skipping unreadable manifest")
                }
            }
        }
        out.sort_by(|a, b| {
            (&a.1.manifest.name, &a.1.manifest.revision)
                .cmp(&(&b.1.manifest.name, &b.1.manifest.revision))
        });
        Ok(out)
    }

    fn tombstone_path(&self, root: &ObjectId) -> PathBuf {
        self.root.join("tombstones").join(format!("{root}.json"))
    }

    /// The record left by a removed manifest, so that its id is recognised instead of silently coming back.
    pub fn tombstone(&self, root: &ObjectId) -> Option<Tombstone> {
        let bytes = std::fs::read(self.tombstone_path(root)).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    /// Every removed manifest still on record, newest first.
    pub fn tombstones(&self) -> Result<Vec<Tombstone>> {
        let mut out: Vec<Tombstone> = match std::fs::read_dir(self.root.join("tombstones")) {
            Ok(rd) => rd
                .flatten()
                .filter_map(|e| serde_json::from_slice(&std::fs::read(e.path()).ok()?).ok())
                .collect(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        out.sort_by(|a, b| {
            b.removed_unix
                .cmp(&a.removed_unix)
                .then(a.root.cmp(&b.root))
        });
        Ok(out)
    }

    /// Forgets that `root` was removed.
    pub fn clear_tombstone(&self, root: &ObjectId) -> Result<()> {
        match std::fs::remove_file(self.tombstone_path(root)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }

    /// Removes a manifest, leaving a tombstone.
    pub fn remove_manifest(&self, root: &ObjectId) -> Result<()> {
        if let Ok(env) = self.load_envelope(root) {
            let t = Tombstone {
                root: *root,
                name: env.manifest.name.clone(),
                revision: env.manifest.revision.clone(),
                removed_unix: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs()),
            };
            fsutil::write_atomic(
                &self.tmp(),
                &self.tombstone_path(root),
                &serde_json::to_vec_pretty(&t)?,
                true,
            )?;
        }
        for p in [
            self.manifest_path(root),
            self.root.join("links").join(format!("{root}.json")),
            self.root.join("pins").join(root.to_hex()),
        ] {
            match std::fs::remove_file(p) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    /// Resolves a user reference: full or prefix hex id (≥4 chars), `name`
    /// (latest revision) or `name@revision`.
    pub fn resolve(&self, reference: &str) -> Result<ObjectId> {
        let all = self.list_manifests()?;
        if reference.len() >= 4
            && reference.len() <= 64
            && reference.chars().all(|c| c.is_ascii_hexdigit())
        {
            let lower = reference.to_ascii_lowercase();
            let hits: Vec<_> = all
                .iter()
                .filter(|(id, _)| id.to_hex().starts_with(&lower))
                .collect();
            match hits.len() {
                1 => return Ok(hits[0].0),
                n if n > 1 => return Err(Error::Ambiguous(reference.into())),
                _ => {}
            }
        }
        let (name, rev) = match reference.split_once('@') {
            Some((n, r)) => (n, Some(r)),
            None => (reference, None),
        };
        let mut hits: Vec<_> = all
            .iter()
            .filter(|(_, e)| {
                e.manifest.name == name && rev.is_none_or(|r| e.manifest.revision == r)
            })
            .collect();
        hits.sort_by_key(|(_, e)| e.manifest.provenance.created_unix);
        match hits.as_slice() {
            [] => Err(Error::NotFound(format!(
                "no stored manifest matches '{reference}'"
            ))),
            [one] => Ok(one.0),
            many => {
                let newest = many.last().unwrap();
                let tied = many
                    .iter()
                    .filter(|h| {
                        h.1.manifest.provenance.created_unix
                            == newest.1.manifest.provenance.created_unix
                    })
                    .count();
                if tied > 1 {
                    Err(Error::Ambiguous(reference.into()))
                } else {
                    Ok(newest.0)
                }
            }
        }
    }

    // ───────────── pins ─────────────

    pub fn pin(&self, root: &ObjectId) -> Result<()> {
        if !self.manifest_path(root).is_file() {
            return Err(Error::NotFound(format!("manifest {root}")));
        }
        std::fs::write(self.root.join("pins").join(root.to_hex()), b"")?;
        Ok(())
    }

    pub fn unpin(&self, root: &ObjectId) -> Result<()> {
        match std::fs::remove_file(self.root.join("pins").join(root.to_hex())) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    pub fn is_pinned(&self, root: &ObjectId) -> bool {
        self.root.join("pins").join(root.to_hex()).is_file()
    }

    // ───────────── links ─────────────

    pub fn save_link(&self, rec: &LinkRecord) -> Result<()> {
        let path = self
            .root
            .join("links")
            .join(format!("{}.json", rec.manifest));
        fsutil::write_atomic(&self.tmp(), &path, &serde_json::to_vec_pretty(rec)?, true)?;
        Ok(())
    }

    pub fn load_links(&self) -> Result<Vec<LinkRecord>> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(self.root.join("links"))? {
            let e = e?;
            if e.path().extension().and_then(|x| x.to_str()) != Some("json") {
                continue;
            }
            match std::fs::read(e.path())
                .map_err(Error::from)
                .and_then(|b| Ok(serde_json::from_slice::<LinkRecord>(&b)?))
            {
                Ok(r) => out.push(r),
                Err(err) => {
                    tracing::warn!(path = %e.path().display(), error = %err, "skipping unreadable link record")
                }
            }
        }
        Ok(out)
    }

    // ───────────── garbage collection ─────────────

    /// Removes objects no stored manifest references. With `budget`, also
    /// evicts least-recently-used objects of *unpinned* manifests until the
    /// store fits.
    pub fn gc(&self, budget: Option<u64>) -> Result<GcReport> {
        let manifests = self.list_manifests()?;
        let mut referenced: HashSet<ObjectId> = HashSet::new();
        let mut pinned: HashSet<ObjectId> = HashSet::new();
        for (root, env) in &manifests {
            let ids = env.manifest.unique_chunk_ids();
            if self.is_pinned(root) {
                pinned.extend(ids.iter().copied());
            }
            referenced.extend(ids);
        }

        let mut report = GcReport::default();
        let mut live = Vec::new();
        for (id, size, atime) in self.list_objects()? {
            if referenced.contains(&id) {
                live.push((id, size, atime));
            } else {
                report.orphans_removed += 1;
                self.remove(&id)?;
                report.orphan_bytes += size;
            }
        }
        let mut total: u64 = live.iter().map(|o| o.1).sum();
        if let Some(budget) = budget {
            let mut candidates: Vec<_> = live.iter().filter(|o| !pinned.contains(&o.0)).collect();
            candidates.sort_by_key(|o| o.2);
            for (id, size, _) in candidates {
                if total <= budget {
                    break;
                }
                self.remove(id)?;
                total -= size;
                report.evicted += 1;
                report.evicted_bytes += size;
            }
        }
        report.remaining_bytes = total;
        Ok(report)
    }

    pub fn missing_from(&self, ids: impl IntoIterator<Item = ObjectId>) -> BTreeSet<ObjectId> {
        ids.into_iter().filter(|id| !self.contains(id)).collect()
    }
}

/// Lets the importer write chunks straight into the store (copy mode).
pub struct StoreSink<'a>(pub &'a ObjectStore);

impl ChunkSink for StoreSink<'_> {
    fn put(&mut self, id: &ObjectId, data: &[u8]) -> Result<()> {
        // The importer has just hashed `data`, so skip the second hash.
        self.0.put_trusted(id, data).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_core::builder::{ImportOptions, import_path};
    use ws_core::format::testing::*;

    fn store() -> (tempfile::TempDir, ObjectStore) {
        let d = tempfile::tempdir().unwrap();
        let s = ObjectStore::open(d.path().join("home")).unwrap();
        (d, s)
    }

    #[test]
    fn put_get_roundtrip_and_dedup() {
        let (_d, s) = store();
        let data = random_bytes(1000, 1);
        let id = ObjectId::of(&data);
        assert!(s.put(&id, &data).unwrap());
        assert!(!s.put(&id, &data).unwrap());
        assert_eq!(s.get(&id).unwrap().unwrap(), data);
        assert!(s.contains(&id));
        assert_eq!(s.stats().unwrap().objects, 1);
    }

    #[test]
    fn put_rejects_wrong_hash() {
        let (_d, s) = store();
        let id = ObjectId::of(b"a");
        assert!(matches!(s.put(&id, b"b"), Err(Error::Integrity { .. })));
        assert!(!s.contains(&id));
    }

    #[test]
    fn corrupt_object_is_detected_and_discarded() {
        let (_d, s) = store();
        let data = random_bytes(500, 2);
        let id = ObjectId::of(&data);
        s.put(&id, &data).unwrap();
        let mut bad = data.clone();
        bad[10] ^= 0xFF;
        std::fs::write(s.object_path(&id), bad).unwrap();
        assert!(s.get(&id).unwrap().is_none());
        assert!(!s.contains(&id), "corrupt file must be removed");
    }

    #[test]
    fn manifests_save_resolve_pin_remove() {
        let (d, s) = store();
        let src = d.path().join("src");
        std::fs::create_dir(&src).unwrap();
        let t = StTensor {
            name: "t",
            dtype: "U8",
            shape: vec![100],
            data: random_bytes(100, 1),
        };
        std::fs::write(src.join("m.safetensors"), safetensors(&[t], &[])).unwrap();
        let opts = |rev: &str, ts| ImportOptions {
            name: "demo".into(),
            revision: rev.into(),
            license: None,
            source: None,
            created_unix: ts,
            base: None,
        };
        let m1 = import_path(&src, &opts("a", 1), &mut StoreSink(&s))
            .unwrap()
            .manifest;
        let m2 = import_path(&src, &opts("b", 2), &mut StoreSink(&s))
            .unwrap()
            .manifest;
        let r1 = s.save_envelope(&Envelope::unsigned(m1)).unwrap();
        let r2 = s.save_envelope(&Envelope::unsigned(m2)).unwrap();
        assert_eq!(s.resolve(&r1.to_hex()).unwrap(), r1);
        assert_eq!(s.resolve(&r2.to_hex()[..8]).unwrap(), r2);
        assert_eq!(s.resolve("demo@a").unwrap(), r1);
        assert_eq!(s.resolve("demo").unwrap(), r2, "latest revision wins");
        assert!(matches!(s.resolve("nothing"), Err(Error::NotFound(_))));
        s.pin(&r1).unwrap();
        assert!(s.is_pinned(&r1));
        s.remove_manifest(&r1).unwrap();
        assert!(!s.is_pinned(&r1));
        assert!(s.load_envelope(&r1).is_err());
    }

    #[test]
    fn save_merges_signatures() {
        let (d, s) = store();
        let f = d.path().join("f.bin");
        std::fs::write(&f, b"hello").unwrap();
        let opts = ImportOptions {
            name: "n".into(),
            revision: "1".into(),
            license: None,
            source: None,
            created_unix: 1,
            base: None,
        };
        let m = import_path(&f, &opts, &mut StoreSink(&s)).unwrap().manifest;
        let (a, b) = (ws_core::Keypair::generate(), ws_core::Keypair::generate());
        let mut e1 = Envelope::unsigned(m.clone());
        e1.sign(&a).unwrap();
        let mut e2 = Envelope::unsigned(m);
        e2.sign(&b).unwrap();
        let root = s.save_envelope(&e1).unwrap();
        s.save_envelope(&e2).unwrap();
        assert_eq!(
            s.load_envelope(&root)
                .unwrap()
                .valid_signers()
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn gc_removes_orphans_and_evicts_unpinned_only() {
        let (d, s) = store();
        let mk = |name: &str, seed: u64| {
            let dir = d.path().join(name);
            std::fs::create_dir(&dir).unwrap();
            std::fs::write(dir.join("w.bin"), random_bytes(300_000, seed)).unwrap();
            let opts = ImportOptions {
                name: name.into(),
                revision: "1".into(),
                license: None,
                source: None,
                created_unix: seed,
                base: None,
            };
            let m = import_path(&dir, &opts, &mut StoreSink(&s))
                .unwrap()
                .manifest;
            s.save_envelope(&Envelope::unsigned(m)).unwrap()
        };
        let keep = mk("keep", 1);
        let cache = mk("cache", 2);
        s.pin(&keep).unwrap();
        let orphan = random_bytes(777, 99);
        s.put(&ObjectId::of(&orphan), &orphan).unwrap();

        let r = s.gc(None).unwrap();
        assert_eq!(r.orphans_removed, 1);
        assert_eq!(r.evicted, 0);

        let r = s.gc(Some(0)).unwrap();
        assert!(r.evicted > 0);
        let keep_ids = s.load_envelope(&keep).unwrap().manifest.unique_chunk_ids();
        assert!(
            keep_ids.iter().all(|i| s.contains(i)),
            "pinned objects must survive eviction"
        );
        let cache_ids = s.load_envelope(&cache).unwrap().manifest.unique_chunk_ids();
        assert!(cache_ids.iter().all(|i| !s.contains(i)));
    }

    #[test]
    fn make_room_frees_orphans_then_unpinned_and_never_pinned() {
        let (d, s) = store();
        let mk = |name: &str, seed: u64| {
            let dir = d.path().join(name);
            std::fs::create_dir(&dir).unwrap();
            std::fs::write(dir.join("w.bin"), random_bytes(200_000, seed)).unwrap();
            let opts = ImportOptions {
                name: name.into(),
                revision: "1".into(),
                license: None,
                source: None,
                created_unix: seed,
                base: None,
            };
            let m = import_path(&dir, &opts, &mut StoreSink(&s))
                .unwrap()
                .manifest;
            s.save_envelope(&Envelope::unsigned(m)).unwrap()
        };
        let keep = mk("keep", 1);
        let cache = mk("cache", 2);
        s.pin(&keep).unwrap();
        let orphan = random_bytes(5_000, 99);
        s.put(&ObjectId::of(&orphan), &orphan).unwrap();
        let total = s.stats().unwrap().bytes;
        // asking for less than the orphan weighs removes only the orphan
        let freed = s.make_room(1_000).unwrap();
        assert!((5_000..100_000).contains(&freed), "freed {freed}");
        assert!(!s.contains(&ObjectId::of(&orphan)));
        // asking for more evicts the unpinned model's objects, least recently used first, and stops there
        let freed = s.make_room(150_000).unwrap();
        assert!(freed >= 150_000, "freed {freed}");
        let keep_ids = s.load_envelope(&keep).unwrap().manifest.unique_chunk_ids();
        assert!(
            keep_ids.iter().all(|i| s.contains(i)),
            "pinned objects survive"
        );
        let cache_ids: Vec<_> = s
            .load_envelope(&cache)
            .unwrap()
            .manifest
            .unique_chunk_ids()
            .into_iter()
            .collect();
        assert!(
            cache_ids.iter().any(|i| !s.contains(i)),
            "the unpinned model gave up objects"
        );
        // asking for more than can be freed frees what is allowed and no more
        let freed_all = s.make_room(u64::MAX / 2).unwrap();
        assert!(freed_all < total);
        let keep_bytes: u64 = keep_ids
            .iter()
            .map(|i| s.get(i).unwrap().unwrap().len() as u64)
            .sum();
        assert_eq!(
            s.stats().unwrap().bytes,
            keep_bytes,
            "only the pinned model remains"
        );
    }

    #[test]
    fn the_format_marker_is_written_checked_and_never_downgrades_a_newer_store() {
        let d = tempfile::tempdir().unwrap();
        let home = d.path().join("home");
        // a new store gets the marker
        ObjectStore::open(&home).unwrap();
        assert_eq!(
            std::fs::read_to_string(home.join("FORMAT")).unwrap().trim(),
            STORE_FORMAT.to_string()
        );
        // a store from before the marker (objects, no FORMAT file) is format 1 and is marked on open
        let data = random_bytes(100, 3);
        let id = ObjectId::of(&data);
        let s = ObjectStore::open(&home).unwrap();
        s.put(&id, &data).unwrap();
        std::fs::remove_file(home.join("FORMAT")).unwrap();
        let s = ObjectStore::open(&home).unwrap();
        assert_eq!(s.get(&id).unwrap().unwrap(), data);
        assert!(home.join("FORMAT").exists());
        // marker 0 (hand-made or very old) migrates to the current one
        std::fs::write(home.join("FORMAT"), "0").unwrap();
        ObjectStore::open(&home).unwrap();
        assert_eq!(
            std::fs::read_to_string(home.join("FORMAT")).unwrap().trim(),
            STORE_FORMAT.to_string()
        );
        // a newer store is refused and left exactly as it was
        std::fs::write(home.join("FORMAT"), "99\n").unwrap();
        let before: Vec<_> = std::fs::read_dir(&home)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        let err = ObjectStore::open(&home).unwrap_err().to_string();
        assert!(err.contains("newer release") && err.contains("99"), "{err}");
        assert_eq!(
            std::fs::read_to_string(home.join("FORMAT")).unwrap(),
            "99\n"
        );
        let mut after: Vec<_> = std::fs::read_dir(&home)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        let mut before = before;
        before.sort();
        after.sort();
        assert_eq!(before, after, "a refused store is not modified");
        // a garbled marker is an error, not a guess
        std::fs::write(home.join("FORMAT"), "banana").unwrap();
        assert!(ObjectStore::open(&home).is_err());
    }
}
