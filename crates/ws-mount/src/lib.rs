//! File-compatibility mode (README §5.2): a read-only FUSE filesystem whose
//! files are the files of a manifest. A runtime that only knows how to open
//! and `mmap` a model file (llama.cpp, vLLM, transformers, exllama, MLX, ...)
//! runs unmodified; every byte it reads is served by the weight provider, so
//! it is hash-verified before the runtime sees it, fetched from the fastest
//! source (RAM, local disk, LAN, swarm, web seed) and read ahead on the
//! prefetch lane when access looks sequential.
//!
//! The filesystem logic lives in [`Tree`], which has no FUSE dependency and is
//! tested directly; `linux` is the thin adapter to the kernel interface. Other systems have no mount.

use std::collections::{BTreeMap, HashMap};
#[cfg(not(target_os = "linux"))]
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ws_core::error::Error;
use ws_provider::{Lane, ReadOptions, WeightProvider};

pub const ROOT_INO: u64 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Dir,
    File,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub ino: u64,
    pub parent: u64,
    pub name: String,
    pub kind: Kind,
    /// Manifest path (files only).
    pub path: String,
    pub size: u64,
    /// Children by name (directories only).
    pub children: BTreeMap<String, u64>,
}

/// Counters a harness or an operator can read while the mount is live.
#[derive(Default, Debug)]
pub struct MountStats {
    pub reads: AtomicU64,
    pub bytes: AtomicU64,
    pub errors: AtomicU64,
    pub readahead_started: AtomicU64,
}

#[derive(Clone, Copy, Debug)]
pub struct MountOptions {
    /// Bytes to read ahead on the prefetch lane once a file is read sequentially. 0 disables.
    pub readahead: u64,
    /// Largest single read answered at once (the kernel splits larger reads).
    pub max_read: u32,
}

impl Default for MountOptions {
    fn default() -> Self {
        MountOptions {
            readahead: 32 << 20,
            max_read: 1 << 20,
        }
    }
}

/// The directory tree of a manifest and the read path, independent of FUSE.
pub struct Tree {
    nodes: Vec<Node>,
    provider: WeightProvider,
    handle: tokio::runtime::Handle,
    opts: MountOptions,
    /// File ino -> end offset of the previous read (sequential detection) and the end of the area already requested ahead.
    cursors: Mutex<HashMap<u64, (u64, u64)>>,
    pub stats: Arc<MountStats>,
}

impl Tree {
    pub fn new(
        provider: WeightProvider,
        handle: tokio::runtime::Handle,
        opts: MountOptions,
    ) -> Self {
        let mut nodes = vec![
            // index 0 is unused so that ino == index
            Node {
                ino: 0,
                parent: 0,
                name: String::new(),
                kind: Kind::Dir,
                path: String::new(),
                size: 0,
                children: BTreeMap::new(),
            },
            Node {
                ino: ROOT_INO,
                parent: ROOT_INO,
                name: String::new(),
                kind: Kind::Dir,
                path: String::new(),
                size: 0,
                children: BTreeMap::new(),
            },
        ];
        for f in &provider.manifest().files {
            let mut cur = ROOT_INO;
            let parts: Vec<&str> = f.path.split('/').filter(|p| !p.is_empty()).collect();
            for (i, part) in parts.iter().enumerate() {
                let last = i + 1 == parts.len();
                if let Some(&ino) = nodes[cur as usize].children.get(*part) {
                    cur = ino;
                    continue;
                }
                let ino = nodes.len() as u64;
                nodes.push(Node {
                    ino,
                    parent: cur,
                    name: (*part).to_string(),
                    kind: if last { Kind::File } else { Kind::Dir },
                    path: if last { f.path.clone() } else { String::new() },
                    size: if last { f.size } else { 0 },
                    children: BTreeMap::new(),
                });
                nodes[cur as usize]
                    .children
                    .insert((*part).to_string(), ino);
                cur = ino;
            }
        }
        Tree {
            nodes,
            provider,
            handle,
            opts,
            cursors: Mutex::new(HashMap::new()),
            stats: Arc::new(MountStats::default()),
        }
    }

    pub fn node(&self, ino: u64) -> Option<&Node> {
        if ino == 0 {
            None
        } else {
            self.nodes.get(ino as usize)
        }
    }

    pub fn lookup(&self, parent: u64, name: &str) -> Option<&Node> {
        let p = self.node(parent)?;
        if p.kind != Kind::Dir {
            return None;
        }
        p.children.get(name).and_then(|i| self.node(*i))
    }

    /// Entries of a directory including `.` and `..`, in a stable order.
    pub fn list(&self, ino: u64) -> Option<Vec<(u64, Kind, String)>> {
        let n = self.node(ino)?;
        if n.kind != Kind::Dir {
            return None;
        }
        let mut v = vec![
            (n.ino, Kind::Dir, ".".to_string()),
            (n.parent, Kind::Dir, "..".to_string()),
        ];
        for (name, i) in &n.children {
            v.push((*i, self.nodes[*i as usize].kind.clone(), name.clone()));
        }
        Some(v)
    }

    /// Reads `[offset, offset+len)` of a file; short at end of file. The bytes are verified by the provider.
    pub fn read(&self, ino: u64, offset: u64, len: u32) -> Result<Vec<u8>, i32> {
        let Some(n) = self.node(ino) else {
            return Err(libc::ENOENT);
        };
        if n.kind != Kind::File {
            return Err(libc::EISDIR);
        }
        if offset >= n.size {
            return Ok(Vec::new());
        }
        let len = u64::from(len.min(self.opts.max_read)).min(n.size - offset);
        self.stats.reads.fetch_add(1, Ordering::Relaxed);
        let res = self.handle.block_on(self.provider.read_range(
            &n.path,
            offset,
            len,
            ReadOptions::lane(Lane::Inference),
        ));
        match res {
            Ok(seg) => {
                let mut out = vec![0u8; len as usize];
                if let Err(e) = seg.copy_into(&mut out) {
                    tracing::error!(file = %n.path, offset, "mount read failed: {e}");
                    self.stats.errors.fetch_add(1, Ordering::Relaxed);
                    return Err(errno(&e));
                }
                self.stats.bytes.fetch_add(len, Ordering::Relaxed);
                self.readahead(n, offset, len);
                Ok(out)
            }
            Err(e) => {
                tracing::error!(file = %n.path, offset, "mount read failed: {e}");
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                Err(errno(&e))
            }
        }
    }

    /// Starts prefetching the next window when the reader is moving forward through the file.
    fn readahead(&self, n: &Node, offset: u64, len: u64) {
        if self.opts.readahead == 0 {
            return;
        }
        let end = offset + len;
        let (start, count) = {
            let mut c = self.cursors.lock().unwrap_or_else(|p| p.into_inner());
            let e = c.entry(n.ino).or_insert((0, 0));
            // sequential: this read starts where (or near where) the last one ended
            let sequential = offset <= e.0 + (1 << 20) && offset + (1 << 20) >= e.0;
            e.0 = end;
            if !sequential || end >= n.size {
                return;
            }
            let want_end = (end + self.opts.readahead).min(n.size);
            let from = e.1.max(end);
            // top up in half-window steps so each prefetch is worth its task
            if want_end <= from || want_end - from < self.opts.readahead / 2 {
                return;
            }
            e.1 = want_end;
            (from, want_end - from)
        };
        self.stats.readahead_started.fetch_add(1, Ordering::Relaxed);
        let provider = self.provider.clone();
        let path = n.path.clone();
        self.handle.spawn(async move {
            // best effort: failures surface later on the real read
            let _ = provider
                .read_range(&path, start, count, ReadOptions::lane(Lane::Prefetch))
                .await;
        });
    }
}

fn errno(e: &Error) -> i32 {
    match e {
        Error::NotFound(_) => libc::ENOENT,
        Error::Cancelled => libc::EINTR,
        Error::DeadlineExceeded => libc::ETIMEDOUT,
        // integrity and unavailable bytes must never reach a runtime as data
        _ => libc::EIO,
    }
}

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::{MountFs, Mounted, mount};

/// Stands for a live mount, of which there are none on this system.
#[cfg(not(target_os = "linux"))]
pub struct Mounted {
    pub stats: Arc<MountStats>,
}

/// Mounting needs Linux.
#[cfg(not(target_os = "linux"))]
pub fn mount(
    _: WeightProvider,
    _: tokio::runtime::Handle,
    _: &Path,
    _: MountOptions,
) -> std::io::Result<Mounted> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "mounting works on Linux only; `use --in FOLDER`, `export` and `node --gateway` work everywhere",
    ))
}
