use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::Ordering;

use ws_core::builder::{ImportOptions, import_path};
use ws_core::format::testing::*;
use ws_mount::{Kind, MountOptions, Tree, mount};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_store::{ObjectStore, StoreSink};

struct Fx {
    _home: tempfile::TempDir,
    provider: WeightProvider,
    rt: tokio::runtime::Runtime,
    data: Vec<u8>,
}

fn fixture() -> Fx {
    let home = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    let data = random_bytes(3_000_000, 9);
    let file = safetensors(
        &[StTensor {
            name: "w",
            dtype: "U8",
            shape: vec![3_000_000],
            data: data.clone(),
        }],
        &[],
    );
    std::fs::create_dir_all(src.path().join("sub")).unwrap();
    std::fs::write(src.path().join("m.safetensors"), file).unwrap();
    std::fs::write(src.path().join("sub/config.json"), b"{\"a\":1}").unwrap();
    let store = ObjectStore::open(home.path()).unwrap();
    let opts = ImportOptions {
        name: "mnt".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let m = import_path(src.path(), &opts, &mut StoreSink(&store))
        .unwrap()
        .manifest;
    let root = m.root_id().unwrap();
    store
        .save_envelope(&ws_core::Envelope::unsigned(m))
        .unwrap();
    let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default()).unwrap();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    Fx {
        _home: home,
        provider,
        rt,
        data,
    }
}

#[test]
fn tree_exposes_the_manifest_and_reads_verified_bytes() {
    let fx = fixture();
    let tree = Tree::new(
        fx.provider.clone(),
        fx.rt.handle().clone(),
        MountOptions {
            readahead: 0,
            max_read: 1 << 20,
        },
    );
    let sub = tree.lookup(1, "sub").unwrap();
    assert_eq!(sub.kind, Kind::Dir);
    let cfg = tree.lookup(sub.ino, "config.json").unwrap();
    assert_eq!(tree.read(cfg.ino, 0, 100).unwrap(), b"{\"a\":1}");
    assert!(tree.lookup(1, "missing").is_none());
    assert!(
        tree.lookup(cfg.ino, "x").is_none(),
        "a file has no children"
    );
    let names: Vec<String> = tree.list(1).unwrap().into_iter().map(|e| e.2).collect();
    assert_eq!(names, [".", "..", "m.safetensors", "sub"]);

    let m = tree.lookup(1, "m.safetensors").unwrap();
    assert!(m.size > 3_000_000);
    // a read that straddles chunk boundaries, one at the very end, one past it, and one larger than max_read
    let all: Vec<u8> = (0..m.size)
        .step_by(1 << 20)
        .flat_map(|o| tree.read(m.ino, o, 1 << 20).unwrap())
        .collect();
    assert_eq!(all.len() as u64, m.size);
    assert!(all.windows(fx.data.len()).next().is_some());
    assert_eq!(
        &all[all.len() - fx.data.len()..],
        &fx.data[..],
        "tensor bytes are at the end of the file"
    );
    assert!(tree.read(m.ino, m.size, 10).unwrap().is_empty());
    assert_eq!(tree.read(m.ino, m.size - 3, 100).unwrap().len(), 3);
    assert_eq!(tree.read(sub.ino, 0, 1), Err(libc::EISDIR));
    assert_eq!(tree.read(999, 0, 1), Err(libc::ENOENT));
}

#[test]
fn sequential_reads_start_readahead_but_random_reads_do_not() {
    let fx = fixture();
    let tree = Tree::new(
        fx.provider.clone(),
        fx.rt.handle().clone(),
        MountOptions {
            readahead: 1 << 20,
            max_read: 1 << 17,
        },
    );
    let m = tree.lookup(1, "m.safetensors").unwrap().ino;
    // jumping around does not look sequential
    for off in [2_500_000u64, 100_000, 1_900_000, 600_000] {
        tree.read(m, off, 4096).unwrap();
    }
    assert_eq!(tree.stats.readahead_started.load(Ordering::Relaxed), 0);
    let mut off = 0u64;
    while off < 1_500_000 {
        off += tree.read(m, off, 1 << 17).unwrap().len() as u64;
    }
    assert!(tree.stats.readahead_started.load(Ordering::Relaxed) > 0);
    assert_eq!(tree.stats.errors.load(Ordering::Relaxed), 0);
}

/// Mounts for real when the machine allows it (needs /dev/fuse and fusermount); skips otherwise unless
/// WEIGHTSWARM_REQUIRE_FUSE is set, in which case it fails.
#[test]
fn a_real_mount_serves_the_files_to_ordinary_readers() {
    let fx = fixture();
    let mp = tempfile::tempdir().unwrap();
    let mounted = match mount(
        fx.provider.clone(),
        fx.rt.handle().clone(),
        mp.path(),
        MountOptions::default(),
    ) {
        Ok(m) => m,
        Err(e) => {
            assert!(
                std::env::var("WEIGHTSWARM_REQUIRE_FUSE").is_err(),
                "FUSE required but unavailable: {e}"
            );
            eprintln!("skipping real mount: {e}");
            return;
        }
    };
    let mut names: Vec<String> = std::fs::read_dir(mp.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["m.safetensors", "sub"]);
    assert_eq!(
        std::fs::read(mp.path().join("sub/config.json")).unwrap(),
        b"{\"a\":1}"
    );

    let path = mp.path().join("m.safetensors");
    let len = std::fs::metadata(&path).unwrap().len();
    let mut f = std::fs::File::open(&path).unwrap();
    f.seek(SeekFrom::Start(len - fx.data.len() as u64 + 12345))
        .unwrap();
    let mut buf = vec![0u8; 200_000];
    f.read_exact(&mut buf).unwrap();
    assert_eq!(buf, &fx.data[12345..12345 + 200_000]);
    // read-only
    assert!(std::fs::OpenOptions::new().write(true).open(&path).is_err());
    assert!(std::fs::write(mp.path().join("new"), b"x").is_err());
    assert!(mounted.stats.bytes.load(Ordering::Relaxed) > 0);
    drop(mounted);
}
