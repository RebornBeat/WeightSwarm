//! Launching an engine as its own process group and watching it: readiness, peak resident memory and CPU
//! time of the whole group (engines such as vLLM run worker processes), and a clean kill.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Default)]
struct Shared {
    peak_rss: AtomicU64,
    cpu_ticks: AtomicU64,
    stop: AtomicBool,
}

impl std::fmt::Debug for Managed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Managed")
            .field("pid", &self.pid)
            .field("log", &self.log)
            .finish()
    }
}

pub struct Managed {
    child: Child,
    pub pid: u32,
    pub log: PathBuf,
    shared: Arc<Shared>,
    sampler: Option<std::thread::JoinHandle<()>>,
    started: Instant,
}

#[derive(Clone, Debug, Default)]
pub struct Usage {
    /// Peak resident set of the process group in bytes (file-backed pages of mapped weights count).
    pub peak_rss_bytes: u64,
    /// CPU seconds consumed by the group.
    pub cpu_s: f64,
}

/// (pgrp, rss_bytes, cpu_ticks) of one process, from /proc.
fn stat_of(pid: &str) -> Option<(i64, u64, u64)> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // the command name may contain spaces and parentheses: fields start after the last ')'
    let rest = &stat[stat.rfind(')')? + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    let pgrp: i64 = f.get(2)?.parse().ok()?;
    let (ut, st): (u64, u64) = (f.get(11)?.parse().ok()?, f.get(12)?.parse().ok()?);
    let rss_pages: u64 = f.get(21)?.parse().ok()?;
    Some((pgrp, rss_pages * 4096, ut + st))
}

fn sample_group(pgid: i64) -> (u64, u64) {
    let (mut rss, mut ticks) = (0u64, 0u64);
    if let Ok(rd) = std::fs::read_dir("/proc") {
        for e in rd.flatten() {
            let name = e.file_name();
            let Some(n) = name
                .to_str()
                .filter(|n| n.bytes().all(|b| b.is_ascii_digit()))
            else {
                continue;
            };
            if let Some((g, r, t)) = stat_of(n)
                && g == pgid
            {
                rss += r;
                ticks += t;
            }
        }
    }
    (rss, ticks)
}

/// Asks a process and all it started to end, or ends them.
fn signal_group(pid: u32, now: bool) {
    #[cfg(unix)]
    let mut c = {
        let mut c = Command::new("kill");
        c.args([
            if now { "-KILL" } else { "-TERM" },
            "--",
            &format!("-{pid}"),
        ]);
        c
    };
    // programs without a window do not hear the polite request, so it is the firm one both times
    #[cfg(windows)]
    let mut c = {
        let _ = now;
        let mut c = Command::new("taskkill");
        c.args(["/T", "/F", "/PID", &pid.to_string()]);
        c
    };
    let _ = c.stdout(Stdio::null()).stderr(Stdio::null()).status();
}

impl Managed {
    pub fn spawn(
        argv: &[String],
        env: &BTreeMap<String, String>,
        log: &Path,
    ) -> std::io::Result<Self> {
        let out = File::create(log)?;
        let err = out.try_clone()?;
        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..])
            .envs(env)
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err);
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
        let child = cmd.spawn()?;
        let pid = child.id();
        let shared = Arc::new(Shared::default());
        let s2 = shared.clone();
        let sampler = std::thread::spawn(move || {
            while !s2.stop.load(Ordering::Relaxed) {
                let (rss, ticks) = sample_group(i64::from(pid));
                s2.peak_rss.fetch_max(rss, Ordering::Relaxed);
                s2.cpu_ticks.fetch_max(ticks, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        Ok(Managed {
            child,
            pid,
            log: log.to_path_buf(),
            shared,
            sampler: Some(sampler),
            started: Instant::now(),
        })
    }

    /// True while the process runs; false (and the exit status) once it ended.
    pub fn exited(&mut self) -> Option<std::process::ExitStatus> {
        self.child.try_wait().ok().flatten()
    }

    /// Polls `probe` until it returns true. Fails early if the process exits, with the log's tail.
    pub fn wait_ready(
        &mut self,
        timeout: Duration,
        mut probe: impl FnMut() -> bool,
    ) -> Result<Duration, String> {
        let t0 = Instant::now();
        loop {
            if let Some(st) = self.exited() {
                return Err(format!(
                    "the process exited ({st}) before it was ready\n{}",
                    self.log_tail(1500)
                ));
            }
            if probe() {
                return Ok(self.started.elapsed());
            }
            if t0.elapsed() > timeout {
                return Err(format!(
                    "not ready after {timeout:?}\n{}",
                    self.log_tail(1500)
                ));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn log_tail(&self, n: usize) -> String {
        let s = std::fs::read_to_string(&self.log).unwrap_or_default();
        let start = s.len().saturating_sub(n);
        s[s.char_indices()
            .map(|c| c.0)
            .find(|i| *i >= start)
            .unwrap_or(s.len())..]
            .to_string()
    }

    pub fn usage(&self) -> Usage {
        // 100 ticks per second is the Linux default (USER_HZ) on every mainstream architecture
        Usage {
            peak_rss_bytes: self.shared.peak_rss.load(Ordering::Relaxed),
            cpu_s: self.shared.cpu_ticks.load(Ordering::Relaxed) as f64 / 100.0,
        }
    }

    /// Stops the whole group: SIGTERM, a grace period, then SIGKILL. Returns the final usage.
    pub fn stop(mut self) -> Usage {
        signal_group(self.pid, false);
        let t0 = Instant::now();
        while self.exited().is_none() && t0.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(50));
        }
        if self.exited().is_none() {
            signal_group(self.pid, true);
        }
        let _ = self.child.wait();
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.sampler.take() {
            let _ = h.join();
        }
        self.usage()
    }
}

impl Drop for Managed {
    fn drop(&mut self) {
        if self.exited().is_none() {
            signal_group(self.pid, true);
            let _ = self.child.wait();
        }
        self.shared.stop.store(true, Ordering::Relaxed);
    }
}

/// A free local TCP port (bound and released; a race is possible but vanishingly rare on a bench machine).
pub fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(18080)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn spawn_watch_and_kill_a_process_group_including_children() {
        let dir = tempfile::tempdir().unwrap();
        // a shell that forks a child holding some memory, then sleeps: both belong to the group
        let argv: Vec<String> = [
            "sh",
            "-c",
            "python3 -c 'import time; x=bytearray(60*1024*1024); time.sleep(30)' & wait",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let m = Managed::spawn(&argv, &BTreeMap::new(), &dir.path().join("log")).unwrap();
        let t0 = Instant::now();
        while m.usage().peak_rss_bytes < 50 << 20 && t0.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            m.usage().peak_rss_bytes >= 50 << 20,
            "the child's memory is counted: {}",
            m.usage().peak_rss_bytes
        );
        let pid = m.pid;
        let u = m.stop();
        assert!(u.peak_rss_bytes >= 50 << 20);
        assert!(!Path::new(&format!("/proc/{pid}")).exists());
        assert_eq!(
            sample_group(i64::from(pid)).0,
            0,
            "no process of the group survives"
        );
    }

    #[test]
    fn readiness_fails_fast_when_the_process_dies_and_reports_its_log() {
        let dir = tempfile::tempdir().unwrap();
        let argv: Vec<String> = ["sh", "-c", "echo model not found >&2; exit 3"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let mut m = Managed::spawn(&argv, &BTreeMap::new(), &dir.path().join("log")).unwrap();
        let e = m.wait_ready(Duration::from_secs(5), || false).unwrap_err();
        assert!(e.contains("exited") && e.contains("model not found"), "{e}");
    }

    #[test]
    fn readiness_times_out_and_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let argv: Vec<String> = ["sleep", "30"].iter().map(|s| s.to_string()).collect();
        let mut m = Managed::spawn(&argv, &BTreeMap::new(), &dir.path().join("log")).unwrap();
        assert!(
            m.wait_ready(Duration::from_millis(300), || false)
                .unwrap_err()
                .contains("not ready")
        );
        let mut n = 0;
        assert!(
            m.wait_ready(Duration::from_secs(5), || {
                n += 1;
                n > 3
            })
            .is_ok()
        );
    }
}
