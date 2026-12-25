//! Context blocks that no longer fit in memory, kept in files (lever 103: a second tier below the prefix bridge).
//!
//! Reading a block back takes about a millisecond on an SSD, computing it again takes a pass over 64 tokens. The files hold
//! what users wrote, in the form of keys and values, so they are private: created with owner-only permissions in a directory of
//! their own, checked when read, and deleted when the block is dropped or the server ends. A directory left behind by a
//! crash is removed by the next server that starts. They are not reused across restarts.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::kv::KvCache;

/// The directory of one running engine.
pub struct SpillDir {
    path: PathBuf,
    next: AtomicU64,
}

impl SpillDir {
    /// Makes a directory under `parent` and removes those of processes that no longer run.
    pub fn new(parent: &Path) -> std::io::Result<SpillDir> {
        std::fs::create_dir_all(parent)?;
        for e in std::fs::read_dir(parent)?.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let pid = name
                .strip_prefix("kv-")
                .and_then(|r| r.split('-').next()?.parse::<u32>().ok());
            if pid.is_some_and(|p| p != std::process::id() && !alive(p)) {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
        static ENGINES: AtomicU64 = AtomicU64::new(0);
        let path = parent.join(format!(
            "kv-{}-{}",
            std::process::id(),
            ENGINES.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut b = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
        b.create(&path)?;
        Ok(SpillDir {
            path,
            next: AtomicU64::new(0),
        })
    }

    fn write(&self, bytes: &[u8]) -> std::io::Result<PathBuf> {
        use std::io::Write;
        let p = self
            .path
            .join(self.next.fetch_add(1, Ordering::Relaxed).to_string());
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let r = o.open(&p).and_then(|mut f| f.write_all(bytes));
        if let Err(e) = r {
            let _ = std::fs::remove_file(&p);
            return Err(e);
        }
        Ok(p)
    }
}

impl Drop for SpillDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Whether a process with this number exists. Where that cannot be told, it is assumed to.
fn alive(pid: u32) -> bool {
    !cfg!(target_os = "linux") || Path::new(&format!("/proc/{pid}")).exists()
}

enum State {
    Ram(KvCache),
    File {
        path: PathBuf,
        check: [u8; 32],
    },
    /// Its file could not be read back.
    Lost,
}

/// One block of context, in memory or in a file.
pub struct Held {
    state: Mutex<State>,
}

impl Held {
    pub fn new(block: KvCache) -> Held {
        Held {
            state: Mutex::new(State::Ram(block)),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Moves the block to a file. If that fails it stays in memory.
    pub fn spill(&self, dir: &SpillDir) {
        let mut s = self.lock();
        let State::Ram(b) = &*s else { return };
        let bytes = b.to_bytes();
        match dir.write(&bytes) {
            Ok(path) => {
                *s = State::File {
                    path,
                    check: *blake3::hash(&bytes).as_bytes(),
                }
            }
            Err(e) => tracing::warn!("a context block stays in memory: {e}"),
        }
    }

    /// The block's bytes for another machine, leaving it where it is.
    pub fn bytes(&self) -> Option<Vec<u8>> {
        match &*self.lock() {
            State::Ram(b) => Some(b.to_bytes()),
            State::File { path, check } => std::fs::read(path)
                .ok()
                .filter(|b| blake3::hash(b).as_bytes() == check),
            State::Lost => None,
        }
    }

    /// The block, read back into memory if need be. `shape` is an empty cache of the same model and format.
    pub fn load(&self, shape: &KvCache) -> Option<KvCache> {
        let mut s = self.lock();
        match &*s {
            State::Ram(b) => return Some(b.clone()),
            State::Lost => return None,
            State::File { path, check } => {
                let block = std::fs::read(path)
                    .ok()
                    .filter(|b| blake3::hash(b).as_bytes() == check)
                    .and_then(|b| shape.block_from_bytes(&b));
                let _ = std::fs::remove_file(path);
                *s = match block {
                    Some(b) => State::Ram(b),
                    None => State::Lost,
                };
            }
        }
        match &*s {
            State::Ram(b) => Some(b.clone()),
            _ => None,
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if let State::File { path, .. } = &*self.lock() {
            let _ = std::fs::remove_file(path);
        }
    }
}
