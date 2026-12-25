//! BitTorrent: getting a torrent's files from its peers, and giving a stored package's files to them.
//!
//! Whoever takes part in a torrent is visible to everybody in it: peers and trackers see this machine's address. Nothing here
//! starts by itself.

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use librqbit::storage::{BoxStorageFactory, StorageFactory, StorageFactoryExt, TorrentStorage};
use librqbit::{
    AddTorrent, AddTorrentOptions, ListenerOptions, ManagedTorrent, ManagedTorrentShared, Session,
    SessionOptions, TorrentMetadata,
};
use ws_core::Result;
use ws_store::PackageReader;

use crate::err;
use crate::metainfo::Metainfo;

#[derive(Clone, Debug, Default)]
pub struct TorrentSettings {
    /// Where other peers may connect; `None`: only this machine connects to others.
    pub listen: Option<SocketAddr>,
    /// Bytes per second; `None`: no limit.
    pub upload: Option<u32>,
    pub download: Option<u32>,
    /// Look for peers in the public tables of BitTorrent, besides asking the trackers the torrent names.
    pub dht: bool,
    /// Ask no tracker and look for no neighbours: only peers named here. For tests and closed groups.
    pub closed: bool,
}

pub struct Torrents {
    session: Arc<Session>,
}

pub struct Seeding {
    handle: Arc<ManagedTorrent>,
    pub infohash: String,
    pub bytes: u64,
}

impl Seeding {
    pub fn uploaded(&self) -> u64 {
        self.handle.stats().uploaded_bytes
    }

    /// Why it stopped, if it did.
    pub fn error(&self) -> Option<String> {
        self.handle.stats().error
    }
}

fn limit(v: Option<u32>) -> Option<std::num::NonZeroU32> {
    v.and_then(std::num::NonZeroU32::new)
}

impl Torrents {
    /// `dir` is where files go that a torrent brings without saying where.
    pub async fn start(dir: &Path, s: &TorrentSettings) -> Result<Torrents> {
        std::fs::create_dir_all(dir)?;
        let no_v6 = std::net::UdpSocket::bind("[::]:0").is_err();
        let mut o = SessionOptions {
            ipv4_only: no_v6 || s.listen.is_some_and(|a| a.is_ipv4()),
            disable_trackers: s.closed,
            disable_local_service_discovery: s.closed || s.listen.is_none(),
            client_name_and_version: Some(
                concat!("WeightSwarm ", env!("CARGO_PKG_VERSION")).into(),
            ),
            ..Default::default()
        };
        if !s.dht || s.closed {
            o.dht = None;
        }
        o.listen = s.listen.map(|listen_addr| ListenerOptions {
            listen_addr,
            ipv4_only: listen_addr.is_ipv4(),
            ..Default::default()
        });
        o.ratelimits.upload_bps = limit(s.upload);
        o.ratelimits.download_bps = limit(s.download);
        let session = Session::new_with_opts(dir.to_path_buf(), o)
            .await
            .map_err(|e| err(format!("BitTorrent: {e:#}")))?;
        Ok(Torrents { session })
    }

    pub fn address(&self) -> Option<SocketAddr> {
        self.session.listen_addr()
    }

    /// Downloads the files numbered `wanted` into `dest`, giving up when nothing arrives for `patience`. Returns those that are
    /// complete. What did arrive stays, and is not downloaded again next time.
    pub async fn download(
        &self,
        t: &Metainfo,
        wanted: Vec<usize>,
        dest: &Path,
        peers: Vec<SocketAddr>,
        patience: Duration,
        mut progress: impl FnMut(u64, u64),
    ) -> Result<Vec<usize>> {
        let added = self
            .session
            .add_torrent(
                AddTorrent::from_bytes(t.raw.clone()),
                Some(AddTorrentOptions {
                    only_files: Some(wanted.clone()),
                    overwrite: true,
                    output_folder: Some(dest.display().to_string()),
                    initial_peers: Some(peers),
                    ..Default::default()
                }),
            )
            .await
            .map_err(|e| err(format!("BitTorrent: {e:#}")))?;
        let h = added
            .into_handle()
            .ok_or_else(|| err("BitTorrent: the torrent was not added"))?;
        let mut last = (Instant::now(), 0);
        loop {
            let s = h.stats();
            if let Some(e) = s.error {
                let _ = self.session.delete(h.id().into(), false).await;
                return Err(err(format!("BitTorrent: {e}")));
            }
            progress(s.progress_bytes, s.total_bytes);
            if s.finished {
                break;
            }
            if s.progress_bytes != last.1 || s.live.is_none() {
                last = (Instant::now(), s.progress_bytes);
            }
            // nobody to get it from is known sooner than that somebody is slow
            let peers = s.live.as_ref().map_or(0, |l| l.snapshot.peer_stats.live);
            let wait = if peers == 0 {
                patience.min(ALONE)
            } else {
                patience
            };
            if last.0.elapsed() > wait {
                break;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        let have = h.stats().file_progress;
        let whole = |i: &usize| {
            t.files
                .iter()
                .any(|f| f.index == *i && have.get(*i) == Some(&f.size))
        };
        let done = wanted.into_iter().filter(whole).collect();
        self.session
            .delete(h.id().into(), false)
            .await
            .map_err(|e| err(format!("BitTorrent: {e:#}")))?;
        Ok(done)
    }

    /// Gives a stored package's files to a torrent's peers, from the store as it is. `names` maps a path in the torrent to one in the
    /// package where they differ. Every piece is read and compared with the torrent first.
    pub async fn seed(
        &self,
        t: &Metainfo,
        reader: Arc<PackageReader>,
        names: &(dyn Fn(&str) -> String + Sync),
        peers: Vec<SocketAddr>,
    ) -> Result<Seeding> {
        let mut files = Vec::new();
        let mut only = Vec::new();
        let mut bytes = 0;
        for f in &t.files {
            let want = names(&f.path);
            let here = reader
                .manifest()
                .files
                .iter()
                .position(|e| e.path == want && e.size == f.size);
            let Some(n) = here.filter(|n| reader.has_file(*n)) else {
                continue;
            };
            files.resize(files.len().max(f.index + 1), None);
            files[f.index] = Some(n);
            only.push(f.index);
            bytes += f.size;
        }
        if only.is_empty() {
            return Err(err(format!(
                "none of the files of torrent {} are here",
                t.infohash
            )));
        }
        let store = StoreFactory {
            files: Arc::new(files),
            reader,
        };
        let added = self
            .session
            .add_torrent(
                AddTorrent::from_bytes(t.raw.clone()),
                Some(AddTorrentOptions {
                    only_files: Some(only),
                    overwrite: true,
                    initial_peers: Some(peers),
                    storage_factory: Some(store.boxed()),
                    ..Default::default()
                }),
            )
            .await
            .map_err(|e| err(format!("BitTorrent: {e:#}")))?;
        let handle = added
            .into_handle()
            .ok_or_else(|| err("BitTorrent: the torrent was not added"))?;
        handle
            .wait_until_initialized()
            .await
            .map_err(|e| err(format!("BitTorrent: {e:#}")))?;
        if !handle.stats().finished {
            let _ = self.session.delete(handle.id().into(), false).await;
            return Err(err(format!(
                "the stored files are not those of torrent {}",
                t.infohash
            )));
        }
        Ok(Seeding {
            handle,
            infohash: t.infohash.clone(),
            bytes,
        })
    }

    pub async fn stop_seeding(&self, s: Seeding) {
        let _ = self.session.delete(s.handle.id().into(), false).await;
    }

    pub async fn stop(self) {
        self.session.stop().await;
    }
}

/// How long to look for a first peer.
const ALONE: Duration = Duration::from_secs(20);

/// A torrent's files as they lie in the store: readable, not writable.
#[derive(Clone)]
struct StoreFactory {
    /// Number of the file in the package, by its number in the torrent.
    files: Arc<Vec<Option<usize>>>,
    reader: Arc<PackageReader>,
}

struct FromStore(StoreFactory);

impl StorageFactory for StoreFactory {
    type Storage = FromStore;
    fn create(&self, _: &ManagedTorrentShared, _: &TorrentMetadata) -> anyhow::Result<FromStore> {
        Ok(FromStore(self.clone()))
    }
    fn clone_box(&self) -> BoxStorageFactory {
        self.clone().boxed()
    }
}

impl TorrentStorage for FromStore {
    fn init(&mut self, _: &ManagedTorrentShared, _: &TorrentMetadata) -> anyhow::Result<()> {
        Ok(())
    }
    fn pread_exact(&self, file: usize, offset: u64, buf: &mut [u8]) -> anyhow::Result<()> {
        match self.0.files.get(file) {
            Some(Some(n)) => Ok(self.0.reader.read_exact_at(*n, offset, buf)?),
            _ => anyhow::bail!("file {file} is not here"),
        }
    }
    fn pwrite_all(&self, _: usize, _: u64, _: &[u8]) -> anyhow::Result<()> {
        anyhow::bail!("the store is only read from")
    }
    fn remove_file(&self, _: usize, _: &Path) -> anyhow::Result<()> {
        Ok(())
    }
    fn remove_directory_if_empty(&self, _: &Path) -> anyhow::Result<()> {
        Ok(())
    }
    fn ensure_file_length(&self, _: usize, _: u64) -> anyhow::Result<()> {
        Ok(())
    }
    fn take(&self) -> anyhow::Result<Box<dyn TorrentStorage>> {
        Ok(Box::new(FromStore(self.0.clone())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metainfo;
    use ws_core::builder::{ImportOptions, import_path};
    use ws_core::format::testing::random_bytes;
    use ws_core::signing::Envelope;
    use ws_store::{ObjectStore, StoreSink};

    /// A store with a package of three files, and its torrent.
    fn package(dir: &Path) -> (ObjectStore, Arc<PackageReader>, Metainfo) {
        let src = dir.join("src");
        std::fs::create_dir_all(src.join("sub")).unwrap();
        std::fs::write(src.join("model.bin"), random_bytes(3_300_000, 7)).unwrap();
        std::fs::write(src.join("sub/small"), b"hello").unwrap();
        std::fs::write(src.join("z.json"), random_bytes(70_000, 8)).unwrap();
        let store = ObjectStore::open(dir.join("home")).unwrap();
        let opts = ImportOptions {
            name: "m".into(),
            revision: "1".into(),
            license: None,
            source: None,
            created_unix: 0,
            base: None,
        };
        let m = import_path(&src, &opts, &mut StoreSink(&store))
            .unwrap()
            .manifest;
        let root = store.save_envelope(&Envelope::unsigned(m)).unwrap();
        let reader = Arc::new(PackageReader::open(&store, &root).unwrap());
        let files: Vec<_> = reader
            .manifest()
            .files
            .iter()
            .map(|f| (f.path.clone(), f.size))
            .collect();
        let t = metainfo::pack("a--m", &files, &[], None, |p, f| {
            let i = files.iter().position(|x| x.0 == p).unwrap();
            reader.for_file(i, f)
        })
        .unwrap();
        (store, reader, t)
    }

    fn closed() -> TorrentSettings {
        TorrentSettings {
            listen: Some("127.0.0.1:0".parse().unwrap()),
            closed: true,
            ..Default::default()
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_package_is_given_from_the_store_and_fetched_by_another() {
        let d = tempfile::tempdir().unwrap();
        let (store, reader, t) = package(d.path());
        let giver = Torrents::start(&d.path().join("g"), &closed())
            .await
            .unwrap();
        let same = |p: &str| p.to_string();
        let s = giver.seed(&t, reader.clone(), &same, vec![]).await.unwrap();
        assert_eq!(s.bytes, 3_370_005);
        let taker = Torrents::start(&d.path().join("t"), &closed())
            .await
            .unwrap();
        let dest = d.path().join("got");
        let wanted: Vec<usize> = t.files.iter().map(|f| f.index).collect();
        let peers = vec![giver.address().unwrap()];
        let long = Duration::from_secs(30);
        let done = taker
            .download(&t, wanted.clone(), &dest, peers, long, |_, _| ())
            .await
            .unwrap();
        assert_eq!(done, wanted);
        for f in ["model.bin", "sub/small", "z.json"] {
            let (a, b) = (
                std::fs::read(dest.join(f)),
                std::fs::read(d.path().join("src").join(f)),
            );
            assert_eq!(a.unwrap(), b.unwrap(), "{f}");
        }
        assert!(s.uploaded() >= 3_370_005 && s.error().is_none());
        giver.stop_seeding(s).await;

        // nobody has it: gives up instead of waiting for ever
        let short = Duration::from_millis(600);
        let none = taker
            .download(&t, wanted, &d.path().join("none"), vec![], short, |_, _| ())
            .await;
        assert_eq!(none.unwrap(), Vec::<usize>::new());

        // a package that lacks a file gives the others; one with other content gives nothing
        let big = reader
            .manifest()
            .files
            .iter()
            .find(|f| f.path == "model.bin")
            .unwrap();
        store.remove(&big.chunks[0].id).unwrap();
        let s = giver.seed(&t, reader.clone(), &same, vec![]).await.unwrap();
        assert_eq!(s.bytes, 70_005);
        let other = metainfo::pack("x", &[("z.json".into(), 70_000)], &[], None, |_, f| {
            f(&[1; 70_000]);
            Ok(())
        });
        assert!(
            giver
                .seed(&other.unwrap(), reader, &same, vec![])
                .await
                .is_err()
        );
        giver.stop().await;
        taker.stop().await;
    }
}
