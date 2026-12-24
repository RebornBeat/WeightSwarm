//! How a model reaches an engine. The Roadmap's three product shapes, measured separately:
//!
//! * **Direct**: the engine opens the user's own file (the standalone baseline).
//! * **Export**: WeightSwarm materialises the verified file, then the engine loads it (the transition path; the
//!   materialisation time is reported, never hidden inside the engine's load time).
//! * **Mount**: WeightSwarm exposes the verified model as a read-only FUSE directory and the engine loads from it
//!   unmodified (file-compatibility mode, README §5.2).
//!
//! The native engine reads the store itself and needs none of these.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::procs::Managed;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provision {
    Direct,
    Export,
    Mount,
}

/// What the engine is given, plus what getting it there cost.
#[derive(Debug)]
pub struct Provisioned {
    /// The GGUF file, or the model directory for Hugging Face style engines.
    pub path: PathBuf,
    /// Seconds spent before the engine could start (export copy, mount start); 0 for direct.
    pub prepare_s: f64,
    pub notes: Vec<String>,
    mount: Option<Managed>,
    scratch: Option<PathBuf>,
}

impl Provisioned {
    pub fn direct(path: PathBuf) -> Self {
        Provisioned {
            path,
            prepare_s: 0.0,
            notes: vec![],
            mount: None,
            scratch: None,
        }
    }

    /// Tears down a mount and removes exported copies.
    pub fn release(mut self) {
        if let Some(m) = self.mount.take() {
            m.stop();
        }
        if let Some(d) = self.scratch.take() {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

pub struct WsCtx<'a> {
    pub bin: &'a str,
    pub home: &'a Path,
    pub reference: &'a str,
    pub work: &'a Path,
    /// Name of the file (or directory) inside the manifest that the engine opens; empty means the manifest root.
    pub entry: &'a str,
    pub tag: &'a str,
}

fn ws_cmd(c: &WsCtx<'_>) -> Command {
    let mut cmd = Command::new(c.bin);
    cmd.arg("--home").arg(c.home);
    cmd
}

/// Best effort: asks the kernel to forget cached file pages so a "cold" run reads from storage. Needs root.
pub fn drop_page_cache() -> bool {
    let _ = Command::new("sync").status();
    std::fs::write("/proc/sys/vm/drop_caches", "3").is_ok()
}

pub fn export(c: &WsCtx<'_>) -> Result<Provisioned, String> {
    let dest = c.work.join(format!("export-{}", c.tag));
    let _ = std::fs::remove_dir_all(&dest);
    let t = Instant::now();
    let out = ws_cmd(c)
        .arg("export")
        .arg(c.reference)
        .arg(&dest)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run {}: {e}", c.bin))?;
    if !out.status.success() {
        return Err(format!(
            "export failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let secs = t.elapsed().as_secs_f64();
    Ok(Provisioned {
        path: if c.entry.is_empty() {
            dest.clone()
        } else {
            dest.join(c.entry)
        },
        prepare_s: secs,
        notes: vec![String::from_utf8_lossy(&out.stdout).trim().to_string()],
        mount: None,
        scratch: Some(dest),
    })
}

pub fn mount(c: &WsCtx<'_>, readahead_mib: u64) -> Result<Provisioned, String> {
    let mp = c.work.join(format!("mnt-{}", c.tag));
    std::fs::create_dir_all(&mp).map_err(|e| e.to_string())?;
    let argv: Vec<String> = [
        c.bin.to_string(),
        "--home".into(),
        c.home.display().to_string(),
        "mount".into(),
        c.reference.into(),
        mp.display().to_string(),
        "--readahead-mib".into(),
        readahead_mib.to_string(),
    ]
    .to_vec();
    let t = Instant::now();
    let mut m = Managed::spawn(
        &argv,
        &Default::default(),
        &c.work.join(format!("mount-{}.log", c.tag)),
    )
    .map_err(|e| format!("cannot start the mount: {e}"))?;
    let target = if c.entry.is_empty() {
        mp.clone()
    } else {
        mp.join(c.entry)
    };
    m.wait_ready(Duration::from_secs(30), || {
        is_fuse_mount(&mp) && target.exists()
    })
    .map_err(|e| format!("mount did not come up (FUSE needs /dev/fuse and fusermount): {e}"))?;
    Ok(Provisioned {
        path: target,
        prepare_s: t.elapsed().as_secs_f64(),
        notes: vec![],
        mount: Some(m),
        scratch: None,
    })
}

/// Whether `dir` is a mount point in /proc/self/mountinfo.
pub fn is_fuse_mount(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string("/proc/self/mountinfo") else {
        return false;
    };
    let want = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    mount_points(&text)
        .iter()
        .any(|(p, fstype)| fstype.starts_with("fuse") && Path::new(p) == want)
}

/// `(mount point, fstype)` of every line of a mountinfo file.
pub fn mount_points(mountinfo: &str) -> Vec<(String, String)> {
    mountinfo
        .lines()
        .filter_map(|l| {
            let (pre, post) = l.split_once(" - ")?;
            let point = pre.split(' ').nth(4)?;
            let fstype = post.split(' ').next()?;
            Some((unescape(point), fstype.to_string()))
        })
        .collect()
}

/// mountinfo escapes space, tab, newline and backslash as octal.
fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\'
            && i + 3 < b.len()
            && b[i + 1..i + 4].iter().all(|c| (b'0'..=b'7').contains(c))
        {
            out.push(u8::from_str_radix(&s[i + 1..i + 4], 8).unwrap_or(b'?'));
            i += 4;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Imports a model file or directory into the store (idempotent) and returns its `name@revision` reference.
pub fn ensure_imported(
    bin: &str,
    home: &Path,
    path: &Path,
    name: &str,
    revision: &str,
) -> Result<String, String> {
    let out = Command::new(bin)
        .arg("--home")
        .arg(home)
        .args(["import"])
        .arg(path)
        .args(["--name", name, "--revision", revision])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run {bin}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "import failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(format!("{name}@{revision}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mountinfo_parsing_handles_escapes_and_filesystem_types() {
        let t = "36 35 0:32 / /mnt/with\\040space rw,nosuid - fuse weightswarm rw,user_id=0\n25 1 8:1 / / rw - ext4 /dev/sda1 rw\n";
        let m = mount_points(t);
        assert_eq!(
            m,
            [
                ("/mnt/with space".to_string(), "fuse".to_string()),
                ("/".to_string(), "ext4".to_string())
            ]
        );
        assert_eq!(unescape("a\\134b"), "a\\b");
        assert_eq!(unescape("plain"), "plain");
    }

    #[test]
    fn a_plain_directory_is_not_a_fuse_mount_and_direct_needs_nothing() {
        let d = tempfile::tempdir().unwrap();
        assert!(!is_fuse_mount(d.path()));
        let p = Provisioned::direct(d.path().join("m.gguf"));
        assert_eq!(p.prepare_s, 0.0);
        p.release();
    }

    #[test]
    fn a_missing_binary_is_reported_not_panicked() {
        let d = tempfile::tempdir().unwrap();
        let c = WsCtx {
            bin: "/no/such/weightswarm",
            home: d.path(),
            reference: "x@y",
            work: d.path(),
            entry: "",
            tag: "t",
        };
        assert!(export(&c).unwrap_err().contains("cannot run"));
        assert!(
            ensure_imported(c.bin, d.path(), d.path(), "n", "r")
                .unwrap_err()
                .contains("cannot run")
        );
        assert!(mount(&c, 0).is_err());
    }
}
