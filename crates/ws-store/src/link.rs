//! Zero-copy chunk source backed by the user's original model files.

use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use ws_core::{Manifest, ObjectId};

use crate::fsutil::read_exact_at;
use crate::object_store::LinkRecord;

/// One linked file with a short-lived cache of "is it still unmodified?",
/// so availability checks cost one `stat` per file rather than per chunk.
#[derive(Debug)]
struct LinkedFile {
    path: PathBuf,
    size: u64,
    mtime_ns: Option<u128>,
    checked: Mutex<Option<(Instant, bool)>>,
}

const FRESHNESS_TTL: Duration = Duration::from_secs(2);

impl LinkedFile {
    fn is_fresh(&self) -> bool {
        let mut c = self.checked.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((at, ok)) = *c
            && at.elapsed() < FRESHNESS_TTL
        {
            return ok;
        }
        let ok = std::fs::metadata(&self.path)
            .map(|m| m.len() == self.size && (self.mtime_ns.is_none() || ws_core::builder::mtime_ns(&m) == self.mtime_ns))
            .unwrap_or(false);
        *c = Some((Instant::now(), ok));
        ok
    }
}

#[derive(Clone, Debug)]
struct Extent {
    file: Arc<LinkedFile>,
    offset: u64,
    len: u32,
}

#[derive(Default)]
pub struct LinkIndex {
    map: RwLock<HashMap<ObjectId, Extent>>,
}

impl LinkIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers every chunk of the files recorded in `rec`. The first
    /// extent registered for a given chunk wins.
    pub fn add(&self, manifest: &Manifest, rec: &LinkRecord) {
        let mut map = self.map.write().unwrap_or_else(|p| p.into_inner());
        for lf in &rec.files {
            let Some(entry) = manifest.files.iter().find(|f| f.path == lf.path) else { continue };
            let file = Arc::new(LinkedFile {
                path: rec.base.join(&lf.path),
                size: lf.size,
                mtime_ns: lf.mtime_ns,
                checked: Mutex::new(None),
            });
            let mut offset = 0u64;
            for c in &entry.chunks {
                map.entry(c.id).or_insert_with(|| Extent { file: file.clone(), offset, len: c.len });
                offset += c.len as u64;
            }
        }
    }

    /// True when the chunk is registered *and* its file still looks
    /// unmodified since import.
    pub fn contains(&self, id: &ObjectId) -> bool {
        let file = match self.map.read().unwrap_or_else(|p| p.into_inner()).get(id) {
            Some(e) => e.file.clone(),
            None => return false,
        };
        file.is_fresh()
    }

    pub fn len(&self) -> usize {
        self.map.read().unwrap_or_else(|p| p.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads the chunk from its original file. Returns `Ok(None)` when the
    /// file is gone or has been modified since import; the caller still
    /// hash-verifies whatever is returned.
    pub fn read(&self, id: &ObjectId) -> std::io::Result<Option<Vec<u8>>> {
        let ext = match self.map.read().unwrap_or_else(|p| p.into_inner()).get(id) {
            Some(e) => e.clone(),
            None => return Ok(None),
        };
        let file = match File::open(&ext.file.path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let meta = file.metadata()?;
        let mtime = ws_core::builder::mtime_ns(&meta);
        if meta.len() != ext.file.size || (ext.file.mtime_ns.is_some() && mtime != ext.file.mtime_ns) {
            tracing::warn!(path = %ext.file.path.display(), "linked model file changed since import");
            return Ok(None);
        }
        let mut buf = vec![0u8; ext.len as usize];
        read_exact_at(&file, &mut buf, ext.offset)?;
        Ok(Some(buf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_core::builder::{ImportOptions, NullSink, import_path};
    use ws_core::format::testing::random_bytes;

    fn setup() -> (tempfile::TempDir, Manifest, LinkRecord, PathBuf) {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("w.bin");
        std::fs::write(&f, random_bytes(2_500_000, 3)).unwrap();
        let opts = ImportOptions { name: "n".into(), revision: "1".into(), license: None, source: None, created_unix: 1, base: None };
        let r = import_path(d.path(), &opts, &mut NullSink).unwrap();
        let rec = LinkRecord {
            manifest: r.manifest.root_id().unwrap(),
            base: d.path().to_path_buf(),
            files: r.files.iter().map(|f| crate::object_store::LinkFile { path: f.rel.clone(), size: f.size, mtime_ns: f.mtime_ns }).collect(),
        };
        (d, r.manifest, rec, f)
    }

    #[test]
    fn serves_every_chunk_verbatim() {
        let (_d, m, rec, _f) = setup();
        let idx = LinkIndex::new();
        idx.add(&m, &rec);
        assert!(!idx.is_empty());
        for c in m.chunk_ids() {
            let data = idx.read(&c.id).unwrap().unwrap();
            assert_eq!(ObjectId::of(&data), c.id);
        }
        assert!(idx.read(&ObjectId::of(b"unknown")).unwrap().is_none());
    }

    #[test]
    fn modified_or_missing_file_is_not_served() {
        let (_d, m, rec, f) = setup();
        let idx = LinkIndex::new();
        idx.add(&m, &rec);
        let id = m.files[0].chunks[0].id;
        let mut bytes = std::fs::read(&f).unwrap();
        bytes[0] ^= 1;
        bytes.push(0); // size change is always detected
        std::fs::write(&f, bytes).unwrap();
        assert!(idx.read(&id).unwrap().is_none());
        std::fs::remove_file(&f).unwrap();
        assert!(idx.read(&id).unwrap().is_none());
        assert!(!idx.contains(&id), "availability must reflect the modified/missing file");
    }
}
