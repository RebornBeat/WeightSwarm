//! What a store does when the disk fills, on a real (tmpfs) filesystem that really returns `ENOSPC`.
//!
//! Mounting needs root. Without it the tests skip, unless `WEIGHTSWARM_REQUIRE_FULLDISK` is set.

use std::path::{Path, PathBuf};
use ws_core::ObjectId;
use ws_store::ObjectStore;

struct SmallDisk {
    dir: tempfile::TempDir,
}

impl SmallDisk {
    fn mount(kib: u64) -> Option<SmallDisk> {
        let dir = tempfile::tempdir().ok()?;
        let ok = std::process::Command::new("mount")
            .args(["-t", "tmpfs", "-o", &format!("size={kib}k"), "tmpfs"])
            .arg(dir.path())
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            assert!(
                std::env::var_os("WEIGHTSWARM_REQUIRE_FULLDISK").is_none(),
                "cannot mount a small tmpfs here"
            );
            eprintln!("skipping: cannot mount a small tmpfs (needs root)");
            return None;
        }
        Some(SmallDisk { dir })
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }
}

impl Drop for SmallDisk {
    fn drop(&mut self) {
        let _ = std::process::Command::new("umount")
            .arg(self.dir.path())
            .status();
    }
}

fn blob(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u8
        })
        .collect()
}

fn files_in(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .map(|rd| rd.flatten().map(|e| e.path()).collect())
        .unwrap_or_default()
}

#[test]
fn a_full_disk_is_a_typed_error_leaves_no_debris_and_loses_nothing() {
    let Some(disk) = SmallDisk::mount(768) else {
        return;
    };
    let store = ObjectStore::open(disk.path().join("home")).unwrap();
    let mut stored: Vec<(ObjectId, Vec<u8>)> = Vec::new();
    let mut failure = None;
    for i in 0..64u64 {
        let data = blob(64 * 1024, i);
        let id = ObjectId::of(&data);
        match store.put(&id, &data) {
            Ok(_) => stored.push((id, data)),
            Err(e) => {
                failure = Some(e);
                break;
            }
        }
    }
    let err = failure.expect("a 768 KiB disk must fill up");
    assert!(
        err.is_storage_full(),
        "the failure is recognisably a full disk, not a generic error: {err}"
    );
    assert!(
        stored.len() >= 4,
        "some objects fit first ({})",
        stored.len()
    );
    // the failed write left no temporary file behind
    assert!(
        files_in(&store.root().join("tmp")).is_empty(),
        "stale temp files: {:?}",
        files_in(&store.root().join("tmp"))
    );
    // everything written before the failure is intact and verifies
    for (id, data) in &stored {
        assert_eq!(&store.get(id).unwrap().unwrap(), data);
    }
}

#[test]
fn making_room_lets_writes_succeed_again() {
    let Some(disk) = SmallDisk::mount(768) else {
        return;
    };
    let store = ObjectStore::open(disk.path().join("home")).unwrap();
    // fill the disk with objects no manifest references (a cache nobody pins)
    let mut n = 0u64;
    loop {
        let data = blob(64 * 1024, n);
        match store.put(&ObjectId::of(&data), &data) {
            Ok(_) => n += 1,
            Err(e) => {
                assert!(e.is_storage_full(), "{e}");
                break;
            }
        }
        assert!(n < 64, "the disk never filled");
    }
    let fresh = blob(64 * 1024, 1_000);
    let fresh_id = ObjectId::of(&fresh);
    assert!(store.put(&fresh_id, &fresh).unwrap_err().is_storage_full());
    let freed = store.make_room(fresh.len() as u64 * 2).unwrap();
    assert!(freed >= fresh.len() as u64 * 2, "freed {freed}");
    store
        .put(&fresh_id, &fresh)
        .expect("with space freed the write succeeds");
    assert_eq!(store.get(&fresh_id).unwrap().unwrap(), fresh);
    assert!(files_in(&store.root().join("tmp")).is_empty());
}
