//! Reading a stored package's files at any position, whether its chunks were copied or linked.

use std::sync::{Arc, Mutex};

use ws_core::manifest::Manifest;
use ws_core::{Error, ObjectId, Result};

use crate::link::LinkIndex;
use crate::object_store::ObjectStore;

/// How many of the last read chunks are kept: neighbouring small reads would otherwise load the same megabyte again and again.
const KEPT: usize = 8;

pub struct PackageReader {
    manifest: Manifest,
    /// Start of every chunk, per file.
    starts: Vec<Vec<u64>>,
    store: ObjectStore,
    links: LinkIndex,
    recent: Mutex<Vec<(ObjectId, Arc<Vec<u8>>)>>,
}

impl PackageReader {
    pub fn open(store: &ObjectStore, root: &ObjectId) -> Result<PackageReader> {
        let manifest = store.load_envelope(root)?.manifest;
        let links = LinkIndex::new();
        for rec in store.load_links()? {
            if let Ok(env) = store.load_envelope(&rec.manifest) {
                links.add(&env.manifest, &rec);
            }
        }
        let starts = manifest
            .files
            .iter()
            .map(|f| {
                let mut at = 0;
                f.chunks
                    .iter()
                    .map(|c| {
                        at += u64::from(c.len);
                        at - u64::from(c.len)
                    })
                    .collect()
            })
            .collect();
        Ok(PackageReader {
            manifest,
            starts,
            store: store.clone(),
            links,
            recent: Mutex::default(),
        })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Whether every chunk of file number `file` is here.
    pub fn has_file(&self, file: usize) -> bool {
        self.manifest.files[file]
            .chunks
            .iter()
            .all(|c| self.store.contains(&c.id) || self.links.contains(&c.id))
    }

    fn chunk(&self, id: &ObjectId) -> Result<Arc<Vec<u8>>> {
        let mut recent = self.recent.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(i) = recent.iter().position(|(k, _)| k == id) {
            let hit = recent.remove(i);
            recent.push(hit.clone());
            return Ok(hit.1);
        }
        drop(recent);
        let good = |d: &Vec<u8>| ObjectId::of(d) == *id;
        let data = match self.store.get(id)?.filter(good) {
            Some(d) => d,
            None => self
                .links
                .read(id)?
                .filter(good)
                .ok_or(Error::Unavailable(*id))?,
        };
        let data = Arc::new(data);
        recent = self.recent.lock().unwrap_or_else(|p| p.into_inner());
        if recent.len() >= KEPT {
            recent.remove(0);
        }
        recent.push((*id, data.clone()));
        Ok(data)
    }

    /// Fills `buf` from position `offset` of file number `file`. The bytes are checked against their chunk ids.
    pub fn read_exact_at(&self, file: usize, mut offset: u64, mut buf: &mut [u8]) -> Result<()> {
        let (entry, starts) = match (self.manifest.files.get(file), self.starts.get(file)) {
            (Some(e), Some(s)) => (e, s),
            _ => return Err(Error::NotFound(format!("file {file}"))),
        };
        if offset
            .checked_add(buf.len() as u64)
            .is_none_or(|end| end > entry.size)
        {
            return Err(Error::Store(format!("{}: read past the end", entry.path)));
        }
        while !buf.is_empty() {
            let i = starts.partition_point(|s| *s <= offset) - 1;
            let data = self.chunk(&entry.chunks[i].id)?;
            let from = (offset - starts[i]) as usize;
            let n = buf.len().min(data.len() - from);
            buf[..n].copy_from_slice(&data[from..from + n]);
            buf = &mut buf[n..];
            offset += n as u64;
        }
        Ok(())
    }

    /// Feeds a whole file to `f`, piece by piece in order.
    pub fn for_file(&self, file: usize, mut f: impl FnMut(&[u8])) -> Result<()> {
        for c in &self.manifest.files[file].chunks {
            f(&self.chunk(&c.id)?);
        }
        Ok(())
    }
}
