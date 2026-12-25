//! From a place to a stored package, and from a stored package back to the places that have it.

use std::collections::BTreeMap;

use sha1::Digest;
use ws_core::builder::{FileSource, ImportOptions, NullSink, import_sources};
use ws_core::manifest::Manifest;
use ws_core::origin::{Claim, Origin, OriginKind, Statement};
use ws_core::signing::Envelope;
use ws_core::{Keypair, ObjectId, Result};
use ws_store::places::{file_url, token_env};
use ws_store::web::{WebClient, WebFile};
use ws_store::{ObjectStore, PackageReader, StoreSink};

use crate::metainfo::Metainfo;
use crate::torrent::Torrents;
use crate::{Checked, Listing, err};

pub struct Fetched {
    pub root: ObjectId,
    pub manifest: Manifest,
    pub origin: Origin,
    /// Files the place gave no hash for.
    pub unchecked: Vec<String>,
}

/// How a listing becomes a package.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Default: the repository's name at the place.
    pub name: Option<String>,
    /// Overrides what the place says.
    pub license: Option<String>,
    /// Keep the data here; otherwise only what is needed to read it from the place again.
    pub keep: bool,
    pub now: u64,
}

/// Reads every file of `l` over HTTPS once, checks it, and stores the package.
pub fn fetch(
    store: &ObjectStore,
    l: &Listing,
    o: &Options,
    key: &Keypair,
    progress: impl FnMut(u64),
) -> Result<Fetched> {
    let client = WebClient::new(token_env(l.kind));
    let mut sources: Vec<(String, Box<dyn FileSource>)> = Vec::new();
    for f in &l.files {
        let url = file_url(l.kind, &l.place, &l.version, &f.path)
            .ok_or_else(|| err("this place has no addresses"))?;
        let file = match f.size {
            Some(s) => WebFile::sized(client.clone(), &url, s),
            None => WebFile::open(client.clone(), &url)?,
        };
        sources.push((f.path.clone(), Box::new(file)));
    }
    store_from(store, l, &sources, o, key, progress, |_| ())
}

/// Stores the package made of `sources`, which are the files of `l` however they were obtained.
pub fn store_from(
    store: &ObjectStore,
    l: &Listing,
    sources: &[(String, Box<dyn FileSource>)],
    o: &Options,
    key: &Keypair,
    progress: impl FnMut(u64),
    done: impl FnMut(&str),
) -> Result<Fetched> {
    let mut license = o.license.clone().or_else(|| l.license.clone());
    if license.is_none()
        && let Some((_, card)) = sources.iter().find(|s| s.0 == "README.md")
    {
        use std::io::Read;
        let mut text = Vec::new();
        card.open_at(0)?
            .take(card.size().min(64 << 10))
            .read_to_end(&mut text)?;
        license = license_in_card(&String::from_utf8_lossy(&text));
    }
    let opts = ImportOptions {
        name: o.name.clone().unwrap_or_else(|| l.place.clone()),
        revision: l.version.chars().take(12).collect(),
        license,
        source: Some(format!("{}:{}@{}", l.kind.tag(), l.place, l.version)),
        created_unix: o.now,
        base: None,
    };
    let _mark = o.keep.then(|| store.importing()).transpose()?;
    let mut copy = StoreSink(store);
    let mut none = NullSink;
    let sink: &mut dyn ws_core::builder::ChunkSink = if o.keep { &mut copy } else { &mut none };
    let mut checked = Checked::new(sink, &l.files)
        .on_progress(progress)
        .on_file(done);
    let manifest = import_sources(sources, &opts, &mut checked)?.manifest;
    let (sha256, unchecked) = (
        std::mem::take(&mut checked.sha256),
        std::mem::take(&mut checked.unchecked),
    );
    let root = store.save_envelope(&Envelope::unsigned(manifest.clone()))?;
    if o.keep {
        store.pin(&root)?;
    }
    let origin = l.origin(sha256);
    record(store, &root, &manifest, l, origin.clone(), key)?;
    Ok(Fetched {
        root,
        manifest,
        origin,
        unchecked,
    })
}

/// A file on this machine that the package is made of, and that is not part of it afterwards.
struct Downloaded {
    path: std::path::PathBuf,
    size: u64,
}

impl FileSource for Downloaded {
    fn size(&self) -> u64 {
        self.size
    }
    fn open_at(&self, offset: u64) -> Result<Box<dyn std::io::Read + Send>> {
        use std::io::Seek;
        let mut f = std::fs::File::open(&self.path)?;
        f.seek(std::io::SeekFrom::Start(offset))?;
        Ok(Box::new(f))
    }
}

/// Gets the files of `l` (some or all of those of `t`) from a torrent's peers, and those that do not come from the address the
/// torrent names, then checks and stores them. A downloaded file is deleted as soon as it is stored, so the disk must hold the
/// package and its largest file, not two packages.
#[allow(clippy::too_many_arguments)]
pub async fn fetch_torrent(
    store: &ObjectStore,
    l: &Listing,
    t: &Metainfo,
    bt: &Torrents,
    peers: Vec<std::net::SocketAddr>,
    patience: std::time::Duration,
    o: &Options,
    key: &Keypair,
    mut progress: impl FnMut(u64, u64),
) -> Result<(Fetched, u64)> {
    let mut wanted = Vec::new();
    for f in &l.files {
        let e = t
            .file(&f.path)
            .ok_or_else(|| err(format!("the torrent does not carry {}", f.path)))?;
        wanted.push(e.index);
    }
    let dest = store.root().join("torrents").join(&t.infohash);
    let got = bt
        .download(t, wanted, &dest, peers, patience, &mut progress)
        .await?;
    let client = WebClient::new(token_env(l.kind));
    let mut sources: Vec<(String, Box<dyn FileSource>)> = Vec::new();
    let mut from_peers = 0;
    for f in &l.files {
        let e = t.file(&f.path).expect("found above");
        let src: Box<dyn FileSource> = if got.contains(&e.index) {
            from_peers += e.size;
            Box::new(Downloaded {
                path: dest.join(&f.path),
                size: e.size,
            })
        } else {
            let url = file_url(l.kind, &l.place, &l.version, &f.path).ok_or_else(|| {
                err(format!(
                    "no peer gave {}, and there is no address to read it from",
                    f.path
                ))
            })?;
            // the site keeps no copy of some files; while Hugging Face has the same commit, they are there
            let elsewhere = file_url(OriginKind::HuggingFace, &l.place, &l.version, &f.path);
            let there = |u: &str| {
                tokio::task::block_in_place(|| client.size_of(u)).is_ok_and(|s| s == e.size)
            };
            let url = match elsewhere {
                Some(hf) if l.kind == OriginKind::PirateFace && !there(&url) && there(&hf) => hf,
                _ => url,
            };
            Box::new(WebFile::sized(client.clone(), &url, e.size))
        };
        sources.push((f.path.clone(), src));
    }
    let (total, mut read) = (l.total_size(), 0);
    let stored = tokio::task::block_in_place(|| {
        store_from(
            store,
            l,
            &sources,
            o,
            key,
            |n| {
                read += n;
                progress(read, total);
            },
            |path| {
                // small files are read a second time for what they say about the model
                let p = dest.join(path);
                if o.keep && std::fs::metadata(&p).is_ok_and(|m| m.len() > 1 << 20) {
                    let _ = std::fs::remove_file(p);
                }
            },
        )
    })?;
    let _ = std::fs::remove_dir_all(&dest);
    // to give it back later without asking anybody
    let kept = store
        .root()
        .join("torrents")
        .join(format!("{}.torrent", t.infohash));
    std::fs::write(kept, &t.raw)?;
    Ok((stored, from_peers))
}

/// The licence a model card names in the block at its top.
pub fn license_in_card(card: &str) -> Option<String> {
    let block = card.strip_prefix("---")?.split("\n---").next()?;
    let field = |name: &str| {
        block.lines().find_map(|l| {
            let v = l
                .strip_prefix(name)?
                .strip_prefix(':')?
                .trim()
                .trim_matches(['"', '\'']);
            (!v.is_empty() && v.len() <= 100 && !v.starts_with(['[', '-'])).then(|| v.to_string())
        })
    };
    field("license")
        .filter(|l| l != "other")
        .or_else(|| field("license_name"))
}

/// Notes under this machine's key where the package is, what it is called there, and what it says it was made from as far as
/// that is stored here too.
fn record(
    store: &ObjectStore,
    root: &ObjectId,
    m: &Manifest,
    l: &Listing,
    o: Origin,
    key: &Keypair,
) -> Result<()> {
    let mut claims = vec![
        Claim::At(o),
        Claim::Named {
            name: m.name.clone(),
            revision: m.revision.clone(),
            license: m.license.clone(),
        },
    ];
    for (repo, how) in &l.made_from {
        if let Some(base) = stored_from(store, repo)?.filter(|b| b != root) {
            claims.push(Claim::MadeFrom {
                base,
                how: how.clone(),
            });
        }
    }
    let signed = claims
        .into_iter()
        .map(|claim| {
            let subject = *root;
            ws_core::origin::Signed::new(Statement { subject, claim }, key)
        })
        .collect::<Result<Vec<_>>>()?;
    store.add_statements(root, signed)?;
    Ok(())
}

/// The stored package that came from the repository `repo`, at any place and commit.
pub fn stored_from(store: &ObjectStore, repo: &str) -> Result<Option<ObjectId>> {
    for (root, _) in store.list_manifests()? {
        let here = store.statements(&root);
        let at = |s: &ws_core::origin::Signed| matches!(&s.statement.claim, Claim::At(o) if o.place.eq_ignore_ascii_case(repo));
        if here.all().iter().any(at) {
            return Ok(Some(root));
        }
    }
    Ok(None)
}

/// SHA-256 and git hash of every file of a stored package, read from here.
pub fn hashes(
    store: &ObjectStore,
    root: &ObjectId,
    mut progress: impl FnMut(u64),
) -> Result<BTreeMap<String, (String, String)>> {
    let r = PackageReader::open(store, root)?;
    let mut out = BTreeMap::new();
    for (i, f) in r.manifest().files.iter().enumerate() {
        let mut sha = sha2::Sha256::new();
        let mut git = sha1::Sha1::new();
        git.update(format!("blob {}\0", f.size));
        r.for_file(i, |d| {
            sha.update(d);
            git.update(d);
            progress(d.len() as u64);
        })?;
        out.insert(
            f.path.clone(),
            (hex::encode(sha.finalize()), hex::encode(git.finalize())),
        );
    }
    Ok(out)
}

/// Compares a stored package with a listing without downloading anything: every file of the package must be at the place, under its
/// own or another name. Returns the record of the place.
pub fn verify_stored(
    m: &Manifest,
    l: &Listing,
    hashes: &BTreeMap<String, (String, String)>,
) -> Result<Origin> {
    let mut renamed = BTreeMap::new();
    let mut sha256 = BTreeMap::new();
    for f in &m.files {
        let (sha, git) = hashes
            .get(&f.path)
            .ok_or_else(|| err(format!("{} was not read", f.path)))?;
        let same = |r: &&crate::RemoteFile| {
            r.sha256.as_ref().map_or_else(
                || {
                    r.git_sha1
                        .as_ref()
                        .is_some_and(|g| g.eq_ignore_ascii_case(git))
                },
                |s| s.eq_ignore_ascii_case(sha),
            )
        };
        let by_name = l.files.iter().find(|r| r.path == f.path);
        match by_name.filter(same).or_else(|| l.files.iter().find(same)) {
            Some(r) => {
                if r.path != f.path {
                    renamed.insert(f.path.clone(), r.path.clone());
                }
                sha256.insert(f.path.clone(), sha.clone());
            }
            None if by_name.is_some() => {
                return Err(err(format!(
                    "{} differs from the file of that name at {}",
                    f.path, l.place
                )));
            }
            None => return Err(err(format!("{} does not have {}", l.place, f.path))),
        }
    }
    Ok(Origin {
        renamed,
        ..l.origin(sha256)
    })
}

/// Compares a stored package with a place's listing and, if it is there, records that.
pub fn seed_of(
    store: &ObjectStore,
    root: &ObjectId,
    l: &Listing,
    key: &Keypair,
    progress: impl FnMut(u64),
) -> Result<Origin> {
    let m = store.load_envelope(root)?.manifest;
    let o = verify_stored(&m, l, &hashes(store, root, progress)?)?;
    record(store, root, &m, l, o.clone(), key)?;
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RemoteFile;
    use std::collections::HashMap;
    use ws_core::format::testing::random_bytes;

    const COMMIT: &str = "12fd25f77366fa6b3b4b768ec3050bf629380bac";

    #[test]
    fn the_licence_is_read_from_the_card() {
        for (card, want) in [
            (
                "---\nlicense: mit\ntags:\n- x\n---\nlicense: gpl",
                Some("mit"),
            ),
            (
                "---\nlicense: other\nlicense_name: \"some-terms\"\n---\n",
                Some("some-terms"),
            ),
            ("---\ntags: []\n---\nlicense: mit", None),
            ("license: mit", None),
        ] {
            assert_eq!(license_in_card(card).as_deref(), want, "{card}");
        }
    }

    /// A mirror that serves `files` as repository a/b, and its listing.
    fn mirror(files: &HashMap<String, Vec<u8>>) -> (ws_store::web::testing::Origin, Listing) {
        let served = files
            .iter()
            .map(|(p, d)| (format!("a/b/resolve/{COMMIT}/{p}"), d.clone()))
            .collect();
        let l = Listing {
            kind: OriginKind::HuggingFace,
            place: "a/b".into(),
            version: COMMIT.into(),
            files: files
                .iter()
                .map(|(p, d)| RemoteFile {
                    path: p.clone(),
                    size: Some(d.len() as u64),
                    sha256: Some(hex::encode(sha2::Sha256::digest(d))),
                    git_sha1: None,
                })
                .collect(),
            license: Some("mit".into()),
            gated: false,
            made_from: vec![],
            infohash: None,
        };
        (ws_store::web::testing::serve(served, None, None), l)
    }

    #[test]
    fn a_model_is_read_checked_recorded_and_read_again_from_the_place() {
        let files = HashMap::from([
            ("model.bin".to_string(), random_bytes(3_000_000, 1)),
            ("config.json".to_string(), b"{}".to_vec()),
        ]);
        let (origin, mut l) = mirror(&files);
        // SAFETY: the only test of this process that sets it, and it is read under this name only here
        unsafe { std::env::set_var("HF_ENDPOINT", format!("http://{}", origin.addr)) };
        let d = tempfile::tempdir().unwrap();
        let store = ObjectStore::open(d.path()).unwrap();
        let key = Keypair::generate();
        let mut settings = ws_store::places::Settings::default();
        settings.trusted.push(key.public());
        settings.save(&store).unwrap();
        let mut seen = 0;
        let o = Options::default();
        let got = fetch(&store, &l, &o, &key, |n| seen += n).unwrap();
        assert_eq!(seen, 3_000_002);
        assert!(got.unchecked.is_empty());
        assert_eq!(
            store.stats().unwrap().objects,
            0,
            "only the description is kept"
        );
        // the recorded place is enough to read it again
        let known = store.origins(&got.root).unwrap();
        assert!(known[0].accepted && known[0].origin.place == "a/b");
        let web = ws_store::web::web_sources(&store, &got.root, &got.manifest).unwrap();
        assert_eq!(web.len(), 1);
        let c = &got.manifest.files[1].chunks[0];
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let data = rt.block_on(web[0].fetch(&c.id, c.len)).unwrap().unwrap();
        assert_eq!(ObjectId::of(&data), c.id);

        // the same files imported from disk are the same package, and are found to be at the place without a download
        let dir = tempfile::tempdir().unwrap();
        for (p, b) in &files {
            std::fs::write(dir.path().join(p), b).unwrap();
        }
        let d2 = tempfile::tempdir().unwrap();
        let other = ObjectStore::open(d2.path()).unwrap();
        let opts = ImportOptions {
            name: "local".into(),
            revision: "1".into(),
            license: None,
            source: None,
            created_unix: 5,
            base: None,
        };
        let m = ws_core::builder::import_path(dir.path(), &opts, &mut StoreSink(&other))
            .unwrap()
            .manifest;
        let root = other.save_envelope(&Envelope::unsigned(m)).unwrap();
        assert_eq!(root, got.root);
        let before = origin.seen_auth.lock().unwrap().len();
        let at = seed_of(&other, &root, &l, &key, |_| ()).unwrap();
        assert_eq!(at, got.origin);
        assert_eq!(origin.seen_auth.lock().unwrap().len(), before);

        // a file that is not what the listing says stops everything before anything is recorded
        let i = l.files.iter().position(|f| f.path == "model.bin").unwrap();
        l.files[i].sha256 = Some("0".repeat(64));
        let d3 = tempfile::tempdir().unwrap();
        let clean = ObjectStore::open(d3.path()).unwrap();
        let e = fetch(&clean, &l, &o, &key, |_| ())
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("model.bin") && e.contains("SHA-256"), "{e}");
        assert!(clean.list_manifests().unwrap().is_empty());
        assert!(
            seed_of(&other, &root, &l, &key, |_| ())
                .unwrap_err()
                .to_string()
                .contains("differs")
        );
    }
}
