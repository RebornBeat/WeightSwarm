//! Marks that say "an inference is running on this machine", left by the process doing it and read by the seeding daemon,
//! which then leaves the uplink alone. The two are separate processes that share only the store directory.
//!
//! A mark is a file whose modification time is refreshed while the work goes on. A process that dies without cleaning
//! up stops refreshing it, so its mark goes stale by itself.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

const REFRESH: Duration = Duration::from_millis(1000);
const STALE: Duration = Duration::from_secs(5);

fn dir(home: &Path) -> PathBuf {
    home.join("active")
}

/// Keeps a mark while it lives.
pub struct InferenceMark {
    path: PathBuf,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl InferenceMark {
    /// Marks this process as inferring whenever `busy` says so, until dropped. A store that cannot be written to only
    /// means that seeding is not throttled.
    pub fn while_busy(home: &Path, busy: impl Fn() -> bool + Send + 'static) -> InferenceMark {
        let path = dir(home).join(std::process::id().to_string());
        let stop = Arc::new(AtomicBool::new(false));
        let (p, s) = (path.clone(), stop.clone());
        let thread = std::thread::Builder::new()
            .name("ws-activity".into())
            .spawn(move || {
                let mut last: Option<std::time::Instant> = None;
                while !s.load(Ordering::Relaxed) {
                    if busy() {
                        if last.is_none_or(|t| t.elapsed() >= REFRESH) {
                            if let Some(d) = p.parent() {
                                let _ = std::fs::create_dir_all(d);
                            }
                            let _ = std::fs::write(&p, b"");
                            last = Some(std::time::Instant::now());
                        }
                    } else if last.take().is_some() {
                        let _ = std::fs::remove_file(&p);
                    }
                    std::thread::park_timeout(Duration::from_millis(200));
                }
            })
            .ok();
        InferenceMark { path, stop, thread }
    }

    /// Marks this process as inferring until dropped.
    pub fn new(home: &Path) -> InferenceMark {
        Self::while_busy(home, || true)
    }
}

impl Drop for InferenceMark {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Whether any process using this store is inferring now.
pub fn inference_running(home: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(dir(home)) else {
        return false;
    };
    let now = SystemTime::now();
    rd.flatten().any(|e| {
        e.metadata()
            .and_then(|m| m.modified())
            .is_ok_and(|t| now.duration_since(t).is_ok_and(|age| age < STALE) || t > now)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eventually(mut f: impl FnMut() -> bool) -> bool {
        (0..200).any(|_| {
            std::thread::sleep(Duration::from_millis(10));
            f()
        })
    }

    #[test]
    fn a_mark_exists_only_while_busy_and_a_stale_one_is_ignored() {
        let d = tempfile::tempdir().unwrap();
        assert!(!inference_running(d.path()));
        let busy = Arc::new(AtomicBool::new(false));
        let b = busy.clone();
        let m = InferenceMark::while_busy(d.path(), move || b.load(Ordering::Relaxed));
        std::thread::sleep(Duration::from_millis(50));
        assert!(!inference_running(d.path()), "idle is not inferring");
        busy.store(true, Ordering::Relaxed);
        assert!(eventually(|| inference_running(d.path())));
        busy.store(false, Ordering::Relaxed);
        assert!(eventually(|| !inference_running(d.path())));
        busy.store(true, Ordering::Relaxed);
        assert!(eventually(|| inference_running(d.path())));
        drop(m);
        assert!(!inference_running(d.path()));

        // left behind by a process that was killed
        let left = dir(d.path()).join("999999");
        std::fs::write(&left, b"").unwrap();
        assert!(inference_running(d.path()));
        let f = std::fs::File::options().write(true).open(&left).unwrap();
        f.set_modified(SystemTime::now() - Duration::from_secs(60))
            .unwrap();
        assert!(!inference_running(d.path()));
    }
}
