//! Web seeds: serving a manifest's chunks from HTTPS objects by range request.
//!
//! A model can be imported *from a URL* without keeping a local copy: the file is streamed once to
//! build its manifest (hashing every chunk), and afterwards the provider fetches chunks it needs
//! straight from the origin with `Range` requests. Every byte is verified against the manifest by
//! the provider like any other source's, so a lying or corrupted origin cannot inject data.
//!
//! Credentials are never stored: a seed records only the *name* of the environment variable that
//! holds a bearer token. The token is sent to the origin host only, never to hosts it redirects to
//! (CDNs), which receive the redirect URL's own signature instead.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use ws_core::builder::FileSource;
use ws_core::manifest::Manifest;
use ws_core::{Error, ObjectId, Result};

use crate::object_store::ObjectStore;
use crate::source::{ObjectSource, Tier};

const MAX_REDIRECTS: usize = 5;

fn host_of(url: &str) -> &str {
    url.split("://")
        .nth(1)
        .and_then(|r| r.split('/').next())
        .unwrap_or("")
}

fn io_err(url: &str, what: impl std::fmt::Display) -> Error {
    Error::Store(format!("{url}: {what}"))
}

/// One HTTPS client shared by a seed.
#[derive(Clone)]
pub struct WebClient {
    agent: ureq::Agent,
    /// Name of the environment variable holding the bearer token, if any.
    auth_env: Option<String>,
}

impl WebClient {
    pub fn new(auth_env: Option<String>) -> WebClient {
        let agent = ureq::AgentBuilder::new()
            .redirects(0)
            .timeout_connect(Duration::from_secs(20))
            .timeout_read(Duration::from_secs(60))
            .user_agent("weightswarm")
            .build();
        WebClient { agent, auth_env }
    }

    fn token(&self) -> Option<String> {
        self.auth_env
            .as_ref()
            .and_then(|v| std::env::var(v).ok())
            .filter(|t| !t.is_empty())
    }

    /// GET `url` for bytes `offset..offset+len` (or to the end), following redirects by hand so the
    /// token only ever goes to the origin host. Returns the status, the total size when the server
    /// reported one, and a reader over the body.
    pub fn get(
        &self,
        url: &str,
        offset: u64,
        len: Option<u64>,
    ) -> Result<(u16, Option<u64>, Box<dyn Read + Send>)> {
        let origin = host_of(url).to_string();
        let mut current = url.to_string();
        for _ in 0..=MAX_REDIRECTS {
            let mut req = self.agent.get(&current).set(
                "Range",
                &match len {
                    Some(l) => format!("bytes={offset}-{}", offset + l.max(1) - 1),
                    None => format!("bytes={offset}-"),
                },
            );
            if host_of(&current) == origin
                && let Some(t) = self.token()
            {
                req = req.set("Authorization", &format!("Bearer {t}"));
            }
            let resp = match req.call() {
                Ok(r) => r,
                Err(ureq::Error::Status(code, r)) => {
                    if (301..=308).contains(&code) {
                        r
                    } else {
                        return Err(io_err(url, format!("HTTP {code}")));
                    }
                }
                Err(e) => return Err(io_err(url, e)),
            };
            let status = resp.status();
            if (301..=308).contains(&status) {
                let loc = resp
                    .header("Location")
                    .ok_or_else(|| io_err(url, "redirect without a Location"))?
                    .to_string();
                current = if loc.starts_with("http") {
                    loc
                } else {
                    format!(
                        "{}://{}{}",
                        if current.starts_with("https") {
                            "https"
                        } else {
                            "http"
                        },
                        host_of(&current),
                        loc
                    )
                };
                continue;
            }
            if status != 206 && !(status == 200 && offset == 0) {
                return Err(io_err(
                    url,
                    format!(
                        "HTTP {status} to a range request (the origin must support byte ranges)"
                    ),
                ));
            }
            let total = resp
                .header("Content-Range")
                .and_then(|c| c.rsplit('/').next())
                .and_then(|t| t.parse().ok())
                .or_else(|| {
                    (status == 200)
                        .then(|| resp.header("Content-Length").and_then(|c| c.parse().ok()))
                        .flatten()
                });
            return Ok((status, total, Box::new(resp.into_reader())));
        }
        Err(io_err(url, "too many redirects"))
    }

    /// Size of the object at `url`.
    pub fn size_of(&self, url: &str) -> Result<u64> {
        let (_, total, mut body) = self.get(url, 0, Some(1))?;
        let mut sink = [0u8; 8];
        let _ = body.read(&mut sink);
        total.ok_or_else(|| io_err(url, "the origin did not report a size"))
    }
}

/// A remote file for the importer: sequential reads from any offset by range request.
pub struct WebFile {
    pub url: String,
    pub size: u64,
    client: WebClient,
}

impl WebFile {
    pub fn open(client: WebClient, url: &str) -> Result<WebFile> {
        let size = client.size_of(url)?;
        Ok(WebFile {
            url: url.to_string(),
            size,
            client,
        })
    }
}

impl FileSource for WebFile {
    fn size(&self) -> u64 {
        self.size
    }
    fn open_at(&self, offset: u64) -> Result<Box<dyn Read + Send>> {
        if offset >= self.size {
            return Ok(Box::new(std::io::empty()));
        }
        Ok(Box::new(RangedReader {
            client: self.client.clone(),
            url: self.url.clone(),
            pos: offset,
            end: self.size,
            body: None,
        }))
    }
}

/// Reads `pos..end` of a remote object, re-requesting in 64 MiB windows so a dropped connection
/// loses little and no single response is unbounded.
struct RangedReader {
    client: WebClient,
    url: String,
    pos: u64,
    end: u64,
    body: Option<(Box<dyn Read + Send>, u64)>,
}

impl Read for RangedReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        const WINDOW: u64 = 64 << 20;
        loop {
            if self.pos >= self.end {
                return Ok(0);
            }
            if self.body.as_ref().is_none_or(|(_, left)| *left == 0) {
                let want = WINDOW.min(self.end - self.pos);
                let mut last = None;
                for attempt in 0..3 {
                    match self.client.get(&self.url, self.pos, Some(want)) {
                        Ok((_, _, r)) => {
                            self.body = Some((r, want));
                            last = None;
                            break;
                        }
                        Err(e) => {
                            last = Some(e);
                            std::thread::sleep(Duration::from_millis(300 * (attempt + 1)));
                        }
                    }
                }
                if let Some(e) = last {
                    return Err(std::io::Error::other(e.to_string()));
                }
            }
            let (r, left) = self.body.as_mut().expect("opened above");
            let take = (buf.len() as u64).min(*left) as usize;
            let n = r.read(&mut buf[..take])?;
            if n == 0 {
                // the window ended early (server closed): reopen from where we are
                self.body = None;
                if take == 0 {
                    continue;
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "the origin ended a range response early",
                ));
            }
            *left -= n as u64;
            self.pos += n as u64;
            return Ok(n);
        }
    }
}

/// Where a manifest's files can be fetched from. Stored beside the manifest; holds no secrets.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebSeed {
    /// File path in the manifest → URL.
    pub files: BTreeMap<String, String>,
    /// Environment variable that holds a bearer token for the origin host.
    pub auth_env: Option<String>,
    /// Write fetched chunks through to the local object store. Turn off when the disk cannot hold the model.
    pub cache: bool,
}

fn seed_path(store: &ObjectStore, root: &ObjectId) -> PathBuf {
    store.root().join("web").join(format!("{root}.json"))
}

pub fn save_seed(store: &ObjectStore, root: &ObjectId, seed: &WebSeed) -> Result<()> {
    let p = seed_path(store, root);
    std::fs::create_dir_all(p.parent().expect("has a parent"))?;
    let tmp = p.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(seed)?)?;
    std::fs::rename(&tmp, &p)?;
    Ok(())
}

pub fn load_seed(store: &ObjectStore, root: &ObjectId) -> Result<Option<WebSeed>> {
    match std::fs::read(seed_path(store, root)) {
        Ok(b) => Ok(Some(serde_json::from_slice(&b)?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Serves chunks of one manifest from its web seed.
pub struct WebSource {
    client: WebClient,
    /// chunk id → (url, offset, len) of one place it occurs.
    index: HashMap<ObjectId, (String, u64, u32)>,
    cache: bool,
}

impl WebSource {
    pub fn new(manifest: &Manifest, seed: &WebSeed) -> WebSource {
        let mut index = HashMap::new();
        for f in &manifest.files {
            let Some(url) = seed.files.get(&f.path) else {
                continue;
            };
            let mut off = 0u64;
            for c in &f.chunks {
                index.entry(c.id).or_insert((url.clone(), off, c.len));
                off += c.len as u64;
            }
        }
        WebSource {
            client: WebClient::new(seed.auth_env.clone()),
            index,
            cache: seed.cache,
        }
    }
}

#[async_trait]
impl ObjectSource for WebSource {
    fn name(&self) -> &str {
        "web-seed"
    }
    fn tier(&self) -> Tier {
        Tier::Swarm
    }
    fn contains(&self, id: &ObjectId) -> bool {
        self.index.contains_key(id)
    }
    async fn fetch(&self, id: &ObjectId, _len: u32) -> Result<Option<Bytes>> {
        let Some((url, off, len)) = self.index.get(id).cloned() else {
            return Ok(None);
        };
        let client = self.client.clone();
        let data = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
            let mut last = None;
            for attempt in 0..3 {
                match client.get(&url, off, Some(len as u64)) {
                    Ok((_, _, r)) => {
                        let mut buf = Vec::with_capacity(len as usize);
                        match r.take(len as u64).read_to_end(&mut buf) {
                            Ok(_) if buf.len() == len as usize => return Ok(buf),
                            Ok(_) => last = Some(io_err(&url, "short range response")),
                            Err(e) => last = Some(io_err(&url, e)),
                        }
                    }
                    Err(e) => last = Some(e),
                }
                std::thread::sleep(Duration::from_millis(250 * (attempt + 1)));
            }
            Err(last.expect("at least one attempt"))
        })
        .await
        .map_err(|e| Error::Store(format!("blocking task failed: {e}")))??;
        Ok(Some(Bytes::from(data)))
    }
    fn admit_to_l3(&self) -> bool {
        self.cache
    }
}

/// The web source for `manifest`, if a seed was recorded for it.
pub fn web_sources(
    store: &ObjectStore,
    root: &ObjectId,
    manifest: &Manifest,
) -> Result<Vec<Arc<dyn ObjectSource>>> {
    Ok(match load_seed(store, root)? {
        Some(seed) => vec![Arc::new(WebSource::new(manifest, &seed))],
        None => Vec::new(),
    })
}

/// A tiny range-capable HTTP origin for tests (also used by the CLI's tests).
#[cfg(any(test, feature = "testing"))]
pub mod testing {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;

    /// A minimal origin: serves `files` with byte ranges, can demand a bearer token, and can redirect
    /// every request to a second server (which records the headers it receives).
    pub struct Origin {
        pub addr: String,
        pub seen_auth: Arc<Mutex<Vec<Option<String>>>>,
    }

    pub fn serve(
        files: HashMap<String, Vec<u8>>,
        token: Option<&'static str>,
        redirect_to: Option<String>,
    ) -> Origin {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s2 = seen.clone();
        std::thread::spawn(move || {
            for stream in l.incoming().flatten() {
                let (files, redirect_to, seen) = (files.clone(), redirect_to.clone(), s2.clone());
                std::thread::spawn(move || {
                    let mut r = BufReader::new(stream.try_clone().unwrap());
                    let mut line = String::new();
                    r.read_line(&mut line).unwrap_or(0);
                    let path = line.split_whitespace().nth(1).unwrap_or("/").to_string();
                    let (mut range, mut auth) = (None, None);
                    loop {
                        let mut h = String::new();
                        if r.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
                            break;
                        }
                        let lower = h.to_ascii_lowercase();
                        if let Some(v) = lower.strip_prefix("range: bytes=") {
                            range = v.trim().split_once('-').map(|(a, b)| {
                                (a.parse::<usize>().unwrap_or(0), b.parse::<usize>().ok())
                            });
                        }
                        if lower.starts_with("authorization:") {
                            auth = Some(h.split_once(':').unwrap().1.trim().to_string());
                        }
                    }
                    seen.lock().unwrap().push(auth.clone());
                    let mut w = stream;
                    if let Some(t) = token
                        && auth.as_deref() != Some(&format!("Bearer {t}"))
                    {
                        let _ = w.write_all(b"HTTP/1.1 401 Unauthorized\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
                        return;
                    }
                    if let Some(to) = &redirect_to {
                        let _ = write!(
                            w,
                            "HTTP/1.1 302 Found\r\nlocation: http://{to}{path}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                        );
                        return;
                    }
                    let Some(data) = files.get(path.trim_start_matches('/')) else {
                        let _ = w.write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
                        return;
                    };
                    let (a, b) = range.unwrap_or((0, None));
                    let b = b.unwrap_or(data.len() - 1).min(data.len() - 1);
                    if a > b {
                        let _ = w.write_all(b"HTTP/1.1 416 Range Not Satisfiable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
                        return;
                    }
                    let body = &data[a..=b];
                    let _ = write!(
                        w,
                        "HTTP/1.1 206 Partial Content\r\ncontent-range: bytes {a}-{b}/{}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        data.len(),
                        body.len()
                    );
                    let _ = w.write_all(body);
                });
            }
        });
        Origin {
            addr,
            seen_auth: seen,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::serve;
    use super::*;

    fn model_files() -> HashMap<String, Vec<u8>> {
        use ws_core::format::testing::*;
        let st = safetensors(
            &[
                StTensor {
                    name: "w",
                    dtype: "F32",
                    shape: vec![300_000],
                    data: random_bytes(1_200_000, 3),
                },
                StTensor {
                    name: "b",
                    dtype: "F32",
                    shape: vec![8],
                    data: random_bytes(32, 4),
                },
            ],
            &[],
        );
        HashMap::from([
            ("model.safetensors".to_string(), st),
            (
                "config.json".to_string(),
                br#"{"model_type":"llama"}"#.to_vec(),
            ),
        ])
    }

    struct Mem(HashMap<ObjectId, Vec<u8>>);
    impl ws_core::builder::ChunkSink for Mem {
        fn put(&mut self, id: &ObjectId, data: &[u8]) -> Result<()> {
            self.0.insert(*id, data.to_vec());
            Ok(())
        }
    }

    fn import_from(
        client: &WebClient,
        base: &str,
        files: &[&str],
    ) -> (ws_core::manifest::Manifest, Mem) {
        let opts = ws_core::builder::ImportOptions {
            name: "web".into(),
            revision: "1".into(),
            license: None,
            source: Some(base.into()),
            created_unix: 1,
            base: None,
        };
        let srcs: Vec<(String, Box<dyn FileSource>)> = files
            .iter()
            .map(|f| {
                (
                    f.to_string(),
                    Box::new(WebFile::open(client.clone(), &format!("{base}/{f}")).unwrap())
                        as Box<dyn FileSource>,
                )
            })
            .collect();
        let mut sink = Mem(HashMap::new());
        let r = ws_core::builder::import_sources(&srcs, &opts, &mut sink).unwrap();
        (r.manifest, sink)
    }

    #[test]
    fn importing_from_a_url_builds_the_same_manifest_as_importing_the_files() {
        let files = model_files();
        let o = serve(files.clone(), None, None);
        let base = format!("http://{}", o.addr);
        let (remote, _) = import_from(
            &WebClient::new(None),
            &base,
            &["config.json", "model.safetensors"],
        );
        let dir = tempfile::tempdir().unwrap();
        for (n, b) in &files {
            std::fs::write(dir.path().join(n), b).unwrap();
        }
        let opts = ws_core::builder::ImportOptions {
            name: "web".into(),
            revision: "1".into(),
            license: None,
            source: Some(base),
            created_unix: 1,
            base: None,
        };
        let local =
            ws_core::builder::import_path(dir.path(), &opts, &mut ws_core::builder::NullSink)
                .unwrap();
        assert_eq!(
            remote.root_id().unwrap(),
            local.manifest.root_id().unwrap(),
            "where the bytes came from does not change their identity"
        );
        assert_eq!(remote.tensors.len(), 2);
    }

    #[tokio::test]
    async fn chunks_are_fetched_by_range_and_a_lying_origin_is_caught_by_the_provider() {
        let files = model_files();
        let o = serve(files.clone(), None, None);
        let base = format!("http://{}", o.addr);
        let (manifest, _) = import_from(&WebClient::new(None), &base, &["model.safetensors"]);
        let seed = WebSeed {
            files: BTreeMap::from([(
                "model.safetensors".to_string(),
                format!("{base}/model.safetensors"),
            )]),
            auth_env: None,
            cache: false,
        };
        let provider = ws_provider_stub::provider(&manifest, WebSource::new(&manifest, &seed));
        let t = provider.read_tensor("w").await.unwrap();
        let entry = manifest.tensor("w").unwrap();
        assert_eq!(
            t,
            files["model.safetensors"][entry.offset as usize..(entry.offset + entry.len) as usize]
        );
        // an origin serving different bytes for the same path
        let mut other = files.clone();
        other.get_mut("model.safetensors").unwrap()[500_000] ^= 0xFF;
        let liar = serve(other, None, None);
        let bad_seed = WebSeed {
            files: BTreeMap::from([(
                "model.safetensors".to_string(),
                format!("http://{}/model.safetensors", liar.addr),
            )]),
            auth_env: None,
            cache: false,
        };
        let provider = ws_provider_stub::provider(&manifest, WebSource::new(&manifest, &bad_seed));
        assert!(
            provider.read_tensor("w").await.is_err(),
            "corrupted chunks must be rejected, not served"
        );
    }

    #[test]
    fn the_token_goes_to_the_origin_and_never_to_the_host_it_redirects_to() {
        let files = model_files();
        let cdn = serve(files, None, None);
        let origin = serve(HashMap::new(), Some("s3cret"), Some(cdn.addr.clone()));
        // the env var is read at request time; the seed stores only its name
        unsafe { std::env::set_var("WS_TEST_WEB_TOKEN", "s3cret") };
        let client = WebClient::new(Some("WS_TEST_WEB_TOKEN".into()));
        let size = client
            .size_of(&format!("http://{}/config.json", origin.addr))
            .unwrap();
        assert_eq!(size, 22);
        assert!(
            origin
                .seen_auth
                .lock()
                .unwrap()
                .iter()
                .any(|a| a.as_deref() == Some("Bearer s3cret"))
        );
        assert!(
            cdn.seen_auth.lock().unwrap().iter().all(|a| a.is_none()),
            "the redirect target must not receive the token: {:?}",
            cdn.seen_auth.lock().unwrap()
        );
        // without the token the origin refuses
        let anon = WebClient::new(None);
        assert!(
            anon.size_of(&format!("http://{}/config.json", origin.addr))
                .is_err()
        );
    }

    #[test]
    fn seeds_round_trip_and_hold_no_secrets() {
        let dir = tempfile::tempdir().unwrap();
        let store = ObjectStore::open(dir.path()).unwrap();
        let root = ObjectId::of(b"m");
        assert!(load_seed(&store, &root).unwrap().is_none());
        let seed = WebSeed {
            files: BTreeMap::from([("a".to_string(), "https://x/a".to_string())]),
            auth_env: Some("HF_TOKEN".into()),
            cache: true,
        };
        save_seed(&store, &root, &seed).unwrap();
        assert_eq!(load_seed(&store, &root).unwrap(), Some(seed));
        let raw = std::fs::read_to_string(seed_path(&store, &root)).unwrap();
        assert!(raw.contains("HF_TOKEN") && !raw.to_ascii_lowercase().contains("bearer"));
    }

    #[test]
    fn errors_are_specific() {
        let o = serve(model_files(), None, None);
        let c = WebClient::new(None);
        assert!(
            c.size_of(&format!("http://{}/missing", o.addr))
                .unwrap_err()
                .to_string()
                .contains("404")
        );
        assert!(c.size_of("http://127.0.0.1:1/x").is_err());
    }

    /// A provider built from one source, without depending on the provider crate from here.
    mod ws_provider_stub {
        use super::*;
        pub struct Stub {
            manifest: ws_core::manifest::Manifest,
            source: WebSource,
        }
        pub fn provider(m: &ws_core::manifest::Manifest, s: WebSource) -> Stub {
            Stub {
                manifest: m.clone(),
                source: s,
            }
        }
        impl Stub {
            /// Reads a tensor's bytes through the source, verifying every chunk against the manifest.
            pub async fn read_tensor(&self, name: &str) -> Result<Vec<u8>> {
                let t = self
                    .manifest
                    .tensor(name)
                    .ok_or_else(|| Error::NotFound(name.into()))?;
                let f = &self.manifest.files[t.file as usize];
                let mut out = Vec::new();
                let mut off = 0u64;
                for c in &f.chunks {
                    let end = off + c.len as u64;
                    if end > t.offset && off < t.offset + t.len {
                        let b = self
                            .source
                            .fetch(&c.id, c.len)
                            .await?
                            .ok_or(Error::Unavailable(c.id))?;
                        if ObjectId::of(&b) != c.id {
                            return Err(Error::Integrity {
                                id: c.id,
                                reason: "origin served different bytes".into(),
                            });
                        }
                        let (lo, hi) = (t.offset.max(off) - off, (t.offset + t.len).min(end) - off);
                        out.extend_from_slice(&b[lo as usize..hi as usize]);
                    }
                    off = end;
                }
                Ok(out)
            }
        }
    }
}
