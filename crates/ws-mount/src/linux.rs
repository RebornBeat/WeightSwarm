//! The adapter between [`Tree`] and the Linux kernel's FUSE interface.

use std::ffi::OsStr;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use fuser::{
    FileAttr, FileType, Filesystem, KernelConfig, MountOption, ReplyAttr, ReplyData,
    ReplyDirectory, ReplyEntry, ReplyOpen, Request,
};
use ws_provider::WeightProvider;

use crate::*;

/// Attributes never change for an immutable manifest, so the kernel may cache them for a long time.
const TTL: Duration = Duration::from_secs(3600);
const BLOCK: u32 = 4096;

/// The kernel-facing adapter.
pub struct MountFs {
    tree: Arc<Tree>,
    uid: u32,
    gid: u32,
    epoch: SystemTime,
}

impl MountFs {
    pub fn new(tree: Arc<Tree>) -> Self {
        // SAFETY: getuid/getgid have no preconditions and cannot fail.
        let (uid, gid) = unsafe { (libc::getuid(), libc::getgid()) };
        MountFs {
            tree,
            uid,
            gid,
            epoch: SystemTime::now(),
        }
    }

    fn attr(&self, n: &Node) -> FileAttr {
        let (kind, perm, nlink) = match n.kind {
            Kind::Dir => (FileType::Directory, 0o555, 2 + n.children.len() as u32),
            Kind::File => (FileType::RegularFile, 0o444, 1),
        };
        FileAttr {
            ino: n.ino,
            size: n.size,
            blocks: n.size.div_ceil(512),
            atime: self.epoch,
            mtime: self.epoch,
            ctime: self.epoch,
            crtime: self.epoch,
            kind,
            perm,
            nlink,
            uid: self.uid,
            gid: self.gid,
            rdev: 0,
            blksize: BLOCK,
            flags: 0,
        }
    }
}

impl Filesystem for MountFs {
    fn init(&mut self, _req: &Request<'_>, config: &mut KernelConfig) -> Result<(), libc::c_int> {
        // a large readahead lets the kernel batch the page faults of an mmap'd model load
        let _ = config.set_max_readahead(self.tree.opts.max_read.max(1 << 20));
        Ok(())
    }

    fn lookup(&mut self, _req: &Request<'_>, parent: u64, name: &OsStr, reply: ReplyEntry) {
        match name.to_str().and_then(|n| self.tree.lookup(parent, n)) {
            Some(n) => reply.entry(&TTL, &self.attr(n), 0),
            None => reply.error(libc::ENOENT),
        }
    }

    fn getattr(&mut self, _req: &Request<'_>, ino: u64, _fh: Option<u64>, reply: ReplyAttr) {
        match self.tree.node(ino) {
            Some(n) => reply.attr(&TTL, &self.attr(n)),
            None => reply.error(libc::ENOENT),
        }
    }

    fn open(&mut self, _req: &Request<'_>, ino: u64, flags: i32, reply: ReplyOpen) {
        match self.tree.node(ino) {
            None => reply.error(libc::ENOENT),
            Some(n) if n.kind == Kind::Dir => reply.error(libc::EISDIR),
            Some(_) if flags & libc::O_ACCMODE != libc::O_RDONLY => reply.error(libc::EROFS),
            // the content of a manifest never changes: let the page cache keep it across opens
            Some(_) => reply.opened(0, fuser::consts::FOPEN_KEEP_CACHE),
        }
    }

    fn read(
        &mut self,
        _req: &Request<'_>,
        ino: u64,
        _fh: u64,
        offset: i64,
        size: u32,
        _flags: i32,
        _lock: Option<u64>,
        reply: ReplyData,
    ) {
        if offset < 0 {
            return reply.error(libc::EINVAL);
        }
        match self.tree.read(ino, offset as u64, size) {
            Ok(d) => reply.data(&d),
            Err(e) => reply.error(e),
        }
    }

    fn readdir(
        &mut self,
        _req: &Request<'_>,
        ino: u64,
        _fh: u64,
        offset: i64,
        mut reply: ReplyDirectory,
    ) {
        let Some(list) = self.tree.list(ino) else {
            return reply.error(libc::ENOTDIR);
        };
        for (i, (child, kind, name)) in list.into_iter().enumerate().skip(offset.max(0) as usize) {
            let ft = if kind == Kind::Dir {
                FileType::Directory
            } else {
                FileType::RegularFile
            };
            if reply.add(child, (i + 1) as i64, ft, name) {
                break;
            }
        }
        reply.ok();
    }
}

/// A live mount. Dropping it unmounts.
pub struct Mounted {
    _session: fuser::BackgroundSession,
    pub stats: Arc<MountStats>,
}

/// Mounts `provider`'s manifest read-only at `mountpoint` and serves it on background threads.
pub fn mount(
    provider: WeightProvider,
    handle: tokio::runtime::Handle,
    mountpoint: &Path,
    opts: MountOptions,
) -> std::io::Result<Mounted> {
    let tree = Arc::new(Tree::new(provider, handle, opts));
    let stats = tree.stats.clone();
    let options = [
        MountOption::RO,
        MountOption::FSName("weightswarm".into()),
        MountOption::DefaultPermissions,
        MountOption::NoAtime,
    ];
    let session = fuser::spawn_mount2(MountFs::new(tree), mountpoint, &options)?;
    Ok(Mounted {
        _session: session,
        stats,
    })
}
