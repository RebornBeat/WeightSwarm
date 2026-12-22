//! On-disk store for erasure fragments this node is responsible for.
//! Layout: `fragments/<chunk[0..2]>/<chunk>/<index>` holding a postcard
//! [`Fragment`] (which carries its own Merkle proof).

use std::path::{Path, PathBuf};

use ws_core::{Error, ObjectId, Result};
use ws_erasure::{Commitment, Fragment};
use ws_store::fsutil::write_atomic;

#[derive(Clone, Debug)]
pub struct FragmentStore {
    root: PathBuf,
}

impl FragmentStore {
    pub fn open(home: &Path) -> Result<Self> {
        let root = home.join("fragments");
        std::fs::create_dir_all(&root)?;
        std::fs::create_dir_all(home.join("tmp"))?;
        Ok(FragmentStore { root })
    }

    fn dir(&self, chunk: &ObjectId) -> PathBuf {
        let hex = chunk.to_hex();
        self.root.join(&hex[..2]).join(hex)
    }

    fn path(&self, chunk: &ObjectId, index: u16) -> PathBuf {
        self.dir(chunk).join(index.to_string())
    }

    fn tmp(&self) -> PathBuf {
        self.root.parent().expect("root has a parent").join("tmp")
    }

    /// Stores a fragment, after verifying it against `commitment` when given.
    pub fn put(&self, f: &Fragment, commitment: Option<&Commitment>) -> Result<bool> {
        if let Some(c) = commitment
            && !f.verify(c)
        {
            return Err(Error::Integrity {
                id: f.chunk,
                reason: format!("fragment {} fails its commitment", f.index),
            });
        }
        let path = self.path(&f.chunk, f.index);
        if path.is_file() {
            return Ok(false);
        }
        let bytes = postcard::to_stdvec(f).map_err(|e| Error::Store(e.to_string()))?;
        write_atomic(&self.tmp(), &path, &bytes, false)?;
        Ok(true)
    }

    /// Reads a fragment; a file that fails to parse is deleted and reported
    /// absent (it will be repaired).
    pub fn get(&self, chunk: &ObjectId, index: u16) -> Result<Option<Fragment>> {
        let path = self.path(chunk, index);
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        match postcard::from_bytes::<Fragment>(&bytes) {
            Ok(f) if f.chunk == *chunk && f.index == index => Ok(Some(f)),
            _ => {
                tracing::warn!(chunk = %chunk, index, "unreadable fragment; discarding");
                let _ = std::fs::remove_file(path);
                Ok(None)
            }
        }
    }

    pub fn indexes(&self, chunk: &ObjectId) -> Result<Vec<u16>> {
        let mut out = Vec::new();
        match std::fs::read_dir(self.dir(chunk)) {
            Ok(rd) => {
                for e in rd.flatten() {
                    if let Some(i) = e.file_name().to_str().and_then(|n| n.parse::<u16>().ok()) {
                        out.push(i);
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        out.sort_unstable();
        Ok(out)
    }

    pub fn remove(&self, chunk: &ObjectId, index: u16) -> Result<()> {
        match std::fs::remove_file(self.path(chunk, index)) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    pub fn remove_chunk(&self, chunk: &ObjectId) -> Result<()> {
        match std::fs::remove_dir_all(self.dir(chunk)) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    /// Every chunk that has at least one stored fragment.
    pub fn chunks(&self) -> Result<Vec<ObjectId>> {
        let mut out = Vec::new();
        for shard in std::fs::read_dir(&self.root)? {
            let shard = shard?;
            if !shard.file_type()?.is_dir() {
                continue;
            }
            for e in std::fs::read_dir(shard.path())? {
                if let Some(id) = e?
                    .file_name()
                    .to_str()
                    .and_then(|n| ObjectId::from_hex(n).ok())
                {
                    out.push(id);
                }
            }
        }
        Ok(out)
    }

    pub fn bytes(&self) -> Result<u64> {
        let mut total = 0;
        for chunk in self.chunks()? {
            for e in std::fs::read_dir(self.dir(&chunk))? {
                total += e?.metadata()?.len();
            }
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_core::format::testing::random_bytes;
    use ws_erasure::{Params, encode};

    #[test]
    fn put_get_list_remove() {
        let dir = tempfile::tempdir().unwrap();
        let s = FragmentStore::open(dir.path()).unwrap();
        let data = random_bytes(20_000, 1);
        let id = ObjectId::of(&data);
        let (frags, c) = encode(&id, &data, Params::new(3, 6).unwrap()).unwrap();
        for f in &frags[1..5] {
            assert!(s.put(f, Some(&c)).unwrap());
            assert!(!s.put(f, Some(&c)).unwrap());
        }
        assert_eq!(s.indexes(&id).unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(s.get(&id, 2).unwrap().unwrap(), frags[2]);
        assert!(s.get(&id, 0).unwrap().is_none());
        assert_eq!(s.chunks().unwrap(), vec![id]);
        assert!(s.bytes().unwrap() > 0);
        s.remove(&id, 2).unwrap();
        assert_eq!(s.indexes(&id).unwrap(), vec![1, 3, 4]);
        s.remove_chunk(&id).unwrap();
        assert!(s.chunks().unwrap().is_empty() || s.indexes(&id).unwrap().is_empty());
    }

    #[test]
    fn rejects_bad_fragments_and_discards_garbage() {
        let dir = tempfile::tempdir().unwrap();
        let s = FragmentStore::open(dir.path()).unwrap();
        let data = random_bytes(5000, 2);
        let id = ObjectId::of(&data);
        let (mut frags, c) = encode(&id, &data, Params::new(2, 4).unwrap()).unwrap();
        frags[0].data[0] ^= 1;
        assert!(matches!(
            s.put(&frags[0], Some(&c)),
            Err(Error::Integrity { .. })
        ));
        assert!(s.indexes(&id).unwrap().is_empty());
        s.put(&frags[1], Some(&c)).unwrap();
        std::fs::write(s.path(&id, 1), b"garbage").unwrap();
        assert!(s.get(&id, 1).unwrap().is_none());
        assert!(!s.path(&id, 1).exists());
    }
}
