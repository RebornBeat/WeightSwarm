use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(unix)]
pub fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    if buf.len() >= crate::uring::MIN_LEN
        && crate::uring::enabled()
        && let Some(r) = crate::uring::read_exact_at(file, buf, offset)
    {
        return r;
    }
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
pub fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Bytes this user can still write to the disk that holds `path`; `None` when the system does not say.
pub fn free_space(path: &Path) -> Option<u64> {
    fs4::available_space(path).ok()
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A temp file name unique across processes and threads.
pub fn unique_name(stem: &str) -> String {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{stem}.{}.{n}.{t:x}", std::process::id())
}

/// Writes `data` to `dest` via a temp file in `tmp_dir` and an atomic rename.
/// With `sync`, the data is fsynced before the rename (use for metadata; bulk
/// chunk data is protected by hash verification on read instead).
pub fn write_atomic(tmp_dir: &Path, dest: &Path, data: &[u8], sync: bool) -> io::Result<()> {
    use std::io::Write;
    std::fs::create_dir_all(tmp_dir)?;
    let tmp = tmp_dir.join(unique_name("w"));
    let result = (|| {
        let mut f = File::create(&tmp)?;
        f.write_all(data)?;
        if sync {
            f.sync_all()?;
        }
        drop(f);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::rename(&tmp, dest)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Default store location: `$WEIGHTSWARM_HOME`, else the XDG data dir.
pub fn default_home() -> PathBuf {
    if let Some(p) = std::env::var_os("WEIGHTSWARM_HOME") {
        return PathBuf::from(p);
    }
    if let Some(p) = std::env::var_os("XDG_DATA_HOME") {
        return PathBuf::from(p).join("weightswarm");
    }
    if let Some(h) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(h).join(".local/share/weightswarm");
    }
    PathBuf::from(".weightswarm")
}
