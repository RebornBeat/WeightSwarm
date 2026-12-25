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

/// Certificates the system trusts (`SSL_CERT_FILE` is honoured), and the built-in set for systems that have none.
#[allow(deprecated)] // the ring provider: the other one needs a C toolchain and CMake on every platform
fn tls() -> Arc<rustls::ClientConfig> {
    static TLS: std::sync::OnceLock<Arc<rustls::ClientConfig>> = std::sync::OnceLock::new();
    TLS.get_or_init(|| {
        let mut roots = rustls::RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        roots.add_parsable_certificates(rustls_native_certs::load_native_certs().certs);
        let config = rustls::ClientConfig::builder_with_provider(Arc::new(
            rustls::crypto::ring::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .expect("ring supports the default versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
        Arc::new(config)
    })
    .clone()
}

fn agent(proxy: Option<ureq::Proxy>) -> ureq::Agent {
    let b = ureq::AgentBuilder::new()
        .redirects(0)
        .try_proxy_from_env(false)
        .tls_config(tls())
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(60))
        .user_agent(concat!("weightswarm/", env!("CARGO_PKG_VERSION")));
    match proxy {
        Some(p) => b.proxy(p).build(),
        None => b.build(),
    }
}

/// The proxy the environment names for `https`, if any.
fn proxy_from_env() -> Option<ureq::Proxy> {
    ["https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"]
        .iter()
        .find_map(|v| std::env::var(v).ok().filter(|s| !s.is_empty()))
        .and_then(|p| ureq::Proxy::new(p).ok())
}

/// Whether `NO_PROXY` exempts `host`.
fn no_proxy(host: &str) -> bool {
    let name = host.split(':').next().unwrap_or(host);
    let list = std::env::var("no_proxy")
        .or_else(|_| std::env::var("NO_PROXY"))
        .unwrap_or_default();
    list.split(',').map(str::trim).any(|e| {
        let e = e.trim_start_matches("*.").trim_start_matches('.');
        e == "*" || (!e.is_empty() && (name == e || name.ends_with(&format!(".{e}"))))
    })
}

/// How long a server that asks to wait is waited for, at most, and how often.
const MAX_WAIT: Duration = Duration::from_secs(60);
const MAX_WAITS: usize = 4;

fn read_all(url: &str, resp: ureq::Response, max: u64) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    resp.into_reader().take(max + 1).read_to_end(&mut out)?;
    if out.len() as u64 > max {
        return Err(io_err(url, "the answer is larger than expected"));
    }
    Ok(out)
}

/// One HTTPS client shared by a seed.
#[derive(Clone)]
pub struct WebClient {
    agent: ureq::Agent,
    proxied: Option<ureq::Agent>,
    /// Name of the environment variable holding the bearer token, if any.
    auth_env: Option<String>,
    /// Where an address led the last time. Hubs answer every request for a file with a signed address elsewhere that is good for a
    /// while, and count how often they are asked.
    led_to: Arc<std::sync::Mutex<HashMap<String, (String, std::time::Instant)>>>,
}

const LED_TO_FRESH: Duration = Duration::from_secs(600);

impl WebClient {
    pub fn new(auth_env: Option<String>) -> WebClient {
        WebClient {
            agent: agent(None),
            proxied: proxy_from_env().map(|p| agent(Some(p))),
            auth_env,
            led_to: Arc::default(),
        }
    }

    fn agent_for(&self, url: &str) -> &ureq::Agent {
        match &self.proxied {
            Some(p) if url.starts_with("https://") && !no_proxy(host_of(url)) => p,
            _ => &self.agent,
        }
    }

    /// One answer to a request made anew for every address it is redirected to. The token goes to the first host only. A server
    /// that says it is overloaded is waited for.
    fn follow(
        &self,
        url: &str,
        send: &dyn Fn(&ureq::Agent, &str) -> ureq::Request,
        body: Option<&str>,
    ) -> Result<ureq::Response> {
        let origin = host_of(url).to_string();
        let mut current = url.to_string();
        let (mut hops, mut waits) = (0, 0);
        loop {
            let mut req = send(self.agent_for(&current), &current);
            // a token never travels unencrypted, except to this machine
            let private =
                current.starts_with("https://") || current.starts_with("http://127.0.0.1");
            if host_of(&current) == origin
                && private
                && let Some(t) = self.token()
            {
                req = req.set("Authorization", &format!("Bearer {t}"));
            }
            let sent = match body {
                Some(b) => req.set("Content-Type", "application/json").send_string(b),
                None => req.call(),
            };
            let resp = match sent {
                Ok(r) => r,
                Err(ureq::Error::Status(code, r))
                    if matches!(code, 429 | 503) && waits < MAX_WAITS =>
                {
                    waits += 1;
                    let asked = r.header("Retry-After").and_then(|s| s.trim().parse().ok());
                    let wait = asked.map_or(Duration::from_secs(1 << waits), Duration::from_secs);
                    if wait > MAX_WAIT {
                        return Err(io_err(
                            url,
                            format!("HTTP {code}, asked to wait {}s", wait.as_secs()),
                        ));
                    }
                    std::thread::sleep(wait);
                    continue;
                }
                Err(ureq::Error::Status(code, r)) => {
                    if (301..=308).contains(&code) {
                        r
                    } else {
                        return Err(io_err(url, format!("HTTP {code}")));
                    }
                }
                Err(e) => return Err(io_err(url, e)),
            };
            if !(301..=308).contains(&resp.status()) {
                return Ok(resp);
            }
            hops += 1;
            if hops > MAX_REDIRECTS {
                return Err(io_err(url, "too many redirects"));
            }
            let loc = resp
                .header("Location")
                .ok_or_else(|| io_err(url, "redirect without a Location"))?;
            let next = if loc.starts_with("http") {
                loc.to_string()
            } else {
                let scheme = current.split("://").next().unwrap_or("https");
                format!("{scheme}://{}{loc}", host_of(&current))
            };
            if current.starts_with("https://") && !next.starts_with("https://") {
                return Err(io_err(url, "redirected to an unencrypted address"));
            }
            current = next;
        }
    }

    /// The whole answer at `url`, of at most `max` bytes, and the address of the next page if the server names one.
    pub fn get_all(&self, url: &str, max: u64) -> Result<(Vec<u8>, Option<String>)> {
        let resp = self.follow(url, &|a, u| a.get(u), None)?;
        let next = resp.header("Link").and_then(|l| {
            l.split(',')
                .find(|p| p.contains("rel=\"next\""))
                .and_then(|p| p.split_once('<')?.1.split_once('>'))
                .map(|p| p.0.to_string())
        });
        Ok((read_all(url, resp, max)?, next))
    }

    /// Sends JSON and returns the answer, of at most `max` bytes.
    pub fn post_json(&self, url: &str, body: &str, max: u64) -> Result<Vec<u8>> {
        let resp = self.follow(url, &|a, u| a.post(u), Some(body))?;
        read_all(url, resp, max)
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
        let range = match len {
            Some(l) => format!("bytes={offset}-{}", offset + l.max(1) - 1),
            None => format!("bytes={offset}-"),
        };
        let known = {
            let mut led = self.led_to.lock().unwrap_or_else(|p| p.into_inner());
            led.retain(|_, (_, at)| at.elapsed() < LED_TO_FRESH);
            led.get(url).map(|l| l.0.clone())
        };
        let direct = known.and_then(|to| {
            let r = self.agent_for(&to).get(&to).set("Range", &range).call();
            r.ok().filter(|r| r.status() == 206)
        });
        let resp = match direct {
            Some(r) => r,
            None => {
                let r = self.follow(url, &|a, u| a.get(u).set("Range", &range), None)?;
                let mut led = self.led_to.lock().unwrap_or_else(|p| p.into_inner());
                if host_of(r.get_url()) != host_of(url) {
                    led.insert(
                        url.to_string(),
                        (r.get_url().to_string(), std::time::Instant::now()),
                    );
                } else {
                    led.remove(url);
                }
                r
            }
        };
        let status = resp.status();
        if status != 206 && !(status == 200 && offset == 0) {
            return Err(io_err(
                url,
                format!("HTTP {status} to a range request (the origin must support byte ranges)"),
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
        Ok((status, total, Box::new(resp.into_reader())))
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
    /// A download that was read up to some position and can go on from there. The importer reads a file tensor by tensor; without
    /// this, each would be a request of its own.
    resting: Arc<std::sync::Mutex<Option<RangedReader>>>,
}

impl WebFile {
    pub fn open(client: WebClient, url: &str) -> Result<WebFile> {
        let size = client.size_of(url)?;
        Ok(WebFile {
            url: url.to_string(),
            size,
            client,
            resting: Arc::default(),
        })
    }
}

impl WebFile {
    /// A file whose size is known from a listing.
    pub fn sized(client: WebClient, url: &str, size: u64) -> WebFile {
        WebFile {
            url: url.to_string(),
            size,
            client,
            resting: Arc::default(),
        }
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
        let rested = self
            .resting
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        let reader = rested
            .filter(|r| r.pos == offset)
            .unwrap_or_else(|| RangedReader {
                client: self.client.clone(),
                url: self.url.clone(),
                pos: offset,
                end: self.size,
                body: None,
                broken: 0,
            });
        Ok(Box::new(Borrowed {
            reader: Some(reader),
            home: self.resting.clone(),
        }))
    }
}

/// A reader that goes back to its file when it is dropped.
struct Borrowed {
    reader: Option<RangedReader>,
    home: Arc<std::sync::Mutex<Option<RangedReader>>>,
}

impl Read for Borrowed {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.reader.as_mut().expect("until dropped").read(buf)
    }
}

impl Drop for Borrowed {
    fn drop(&mut self) {
        *self.home.lock().unwrap_or_else(|p| p.into_inner()) = self.reader.take();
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
    /// Broken connections in a row.
    broken: u32,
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
            match r.read(&mut buf[..take]) {
                Ok(n) if n > 0 || take == 0 => {
                    *left -= n as u64;
                    self.pos += n as u64;
                    self.broken = 0;
                    return Ok(n);
                }
                // the connection broke or the server closed it: go on from where we are
                other => {
                    self.body = None;
                    self.broken += 1;
                    if self.broken > 5 {
                        return Err(other.err().unwrap_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::UnexpectedEof,
                                "the origin keeps ending its answers early",
                            )
                        }));
                    }
                    std::thread::sleep(Duration::from_millis(200 << self.broken));
                }
            }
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

/// Chunks that lie within this many bytes of a file are fetched with one request once more than one of them is wanted.
pub const STRETCH: u64 = 8 << 20;
/// Stretches whose chunks are held until they are asked for.
const STRETCHES_HELD: usize = 8;

/// One file of a web seed: its address, and its chunks in order with their positions.
struct SeedFile {
    url: String,
    chunks: Vec<(u64, u32, ObjectId)>,
}

#[derive(Default)]
struct Stretch {
    asked: u32,
    /// Places in the file's list of chunks that were fetched.
    had: std::collections::HashSet<usize>,
    /// Fetched together with another chunk and not asked for yet.
    ahead: HashMap<ObjectId, Bytes>,
}

type StretchKey = (usize, u64);

/// Serves chunks of one manifest from its web seed.
pub struct WebSource {
    client: WebClient,
    files: Vec<SeedFile>,
    /// chunk id → file and place in its list of chunks, of one place it occurs.
    index: HashMap<ObjectId, (usize, usize)>,
    /// Most recently used last.
    stretches: std::sync::Mutex<Vec<(StretchKey, Arc<tokio::sync::Mutex<Stretch>>)>>,
    cache: bool,
    /// Chunks that are not read along with others.
    held: Arc<std::collections::HashSet<ObjectId>>,
}

impl WebSource {
    pub fn new(manifest: &Manifest, seed: &WebSeed) -> WebSource {
        let mut index = HashMap::new();
        let mut files = Vec::new();
        for f in &manifest.files {
            let Some(url) = seed.files.get(&f.path) else {
                continue;
            };
            let mut off = 0u64;
            let mut chunks = Vec::with_capacity(f.chunks.len());
            for (i, c) in f.chunks.iter().enumerate() {
                index.entry(c.id).or_insert((files.len(), i));
                chunks.push((off, c.len, c.id));
                off += u64::from(c.len);
            }
            files.push(SeedFile {
                url: url.clone(),
                chunks,
            });
        }
        WebSource {
            client: WebClient::new(seed.auth_env.clone()),
            files,
            index,
            stretches: Default::default(),
            cache: seed.cache,
            held: Default::default(),
        }
    }

    fn stretch(&self, key: StretchKey) -> Arc<tokio::sync::Mutex<Stretch>> {
        let mut all = self.stretches.lock().unwrap_or_else(|p| p.into_inner());
        let found = all
            .iter()
            .position(|(k, _)| *k == key)
            .map(|i| all.remove(i).1);
        let s = found.unwrap_or_default();
        all.push((key, s.clone()));
        if all.len() > STRETCHES_HELD {
            all.remove(0);
        }
        s
    }

    async fn range(&self, url: &str, off: u64, len: u64) -> Result<Bytes> {
        let (client, url) = (self.client.clone(), url.to_string());
        tokio::task::spawn_blocking(move || -> Result<Bytes> {
            let mut last = None;
            for attempt in 0..3 {
                match client.get(&url, off, Some(len)) {
                    Ok((_, _, r)) => {
                        let mut buf = Vec::with_capacity(len as usize);
                        match r.take(len).read_to_end(&mut buf) {
                            Ok(_) if buf.len() as u64 == len => return Ok(buf.into()),
                            Ok(_) => last = Some(io_err(&url, "short range response")),
                            Err(e) => last = Some(io_err(&url, e)),
                        }
                    }
                    // asking again does not bring back what is not there
                    Err(e) if e.to_string().contains("HTTP 4") => return Err(e),
                    Err(e) => last = Some(e),
                }
                std::thread::sleep(Duration::from_millis(250 * (attempt + 1)));
            }
            Err(last.expect("at least one attempt"))
        })
        .await
        .map_err(|e| Error::Store(format!("blocking task failed: {e}")))?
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
    fn at_hand(&self, id: &ObjectId) -> bool {
        let Some(&(file, at)) = self.index.get(id) else {
            return false;
        };
        let key = (file, self.files[file].chunks[at].0 / STRETCH);
        let all = self.stretches.lock().unwrap_or_else(|p| p.into_inner());
        let mut held = all.iter().filter(|(k, _)| *k == key);
        // one that is being fetched right now will have it in a moment
        held.any(|(_, s)| s.try_lock().map_or(true, |s| s.ahead.contains_key(id)))
    }
    async fn fetch(&self, id: &ObjectId, _len: u32) -> Result<Option<Bytes>> {
        let Some(&(file, at)) = self.index.get(id) else {
            return Ok(None);
        };
        let f = &self.files[file];
        let (off, len, _) = f.chunks[at];
        let stretch = self.stretch((file, off / STRETCH));
        let mut s = stretch.lock().await;
        if let Some(b) = s.ahead.remove(id) {
            return Ok(Some(b));
        }
        s.asked += 1;
        if s.asked < 2 {
            // whether more of this part is wanted is not known yet
            s.had.insert(at);
            drop(s);
            return self.range(&f.url, off, u64::from(len)).await.map(Some);
        }
        // everything around it in this stretch that was not fetched yet; requests come in no particular order
        let free = |i: &usize| {
            let same = f
                .chunks
                .get(*i)
                .is_some_and(|c| c.0 / STRETCH == off / STRETCH);
            same && !s.had.contains(i) && !self.held.contains(&f.chunks[*i].2)
        };
        let first = (0..at).rev().take_while(free).last().unwrap_or(at);
        let last = (at + 1..).take_while(free).last().unwrap_or(at);
        let part = &f.chunks[first..=last];
        let (from, end) = (part[0].0, f.chunks[last].0 + u64::from(f.chunks[last].1));
        let all = self.range(&f.url, from, end - from).await?;
        let mut wanted = None;
        for (i, (o, l, c)) in part.iter().enumerate() {
            let start = (o - from) as usize;
            let data = all.slice(start..start + *l as usize);
            s.had.insert(first + i);
            if first + i == at {
                wanted = Some(data);
            } else {
                s.ahead.insert(*c, data);
            }
        }
        Ok(wanted)
    }
    fn admit_to_l3(&self) -> bool {
        self.cache
    }
}

/// The addresses `manifest` can be read from: the seed recorded for it, and the places it is credibly said to be at.
pub fn web_sources(
    store: &ObjectStore,
    root: &ObjectId,
    manifest: &Manifest,
) -> Result<Vec<Arc<dyn ObjectSource>>> {
    web_sources_except(store, root, manifest, &Default::default())
}

/// [`web_sources`] that do not read the chunks of `held` along with others: those are to be had elsewhere.
pub fn web_sources_except(
    store: &ObjectStore,
    root: &ObjectId,
    manifest: &Manifest,
    held: &Arc<std::collections::HashSet<ObjectId>>,
) -> Result<Vec<Arc<dyn ObjectSource>>> {
    let mut seeds = Vec::new();
    seeds.extend(load_seed(store, root)?);
    let settings = crate::places::Settings::load(store)?;
    let keep = store.is_pinned(root);
    for k in store.origins(root)? {
        if k.accepted && !k.gone && settings.allows(&k.origin) {
            seeds.extend(crate::places::origin_seed(&k.origin, manifest, keep));
        }
    }
    Ok(seeds
        .into_iter()
        .map(|seed| {
            let mut s = WebSource::new(manifest, &seed);
            s.held = held.clone();
            Arc::new(s) as Arc<dyn ObjectSource>
        })
        .collect())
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
        /// Set to make it hang up on everybody.
        pub down: Arc<std::sync::atomic::AtomicBool>,
        /// Bytes a second it sends on one connection; 0: as fast as it can.
        pub speed: Arc<std::sync::atomic::AtomicU64>,
        /// Bytes of files sent.
        pub sent: Arc<std::sync::atomic::AtomicU64>,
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
        let (down, sent): (
            Arc<std::sync::atomic::AtomicBool>,
            Arc<std::sync::atomic::AtomicU64>,
        ) = Default::default();
        let speed: Arc<std::sync::atomic::AtomicU64> = Arc::default();
        let speed2 = speed.clone();
        let (down2, sent2) = (down.clone(), sent.clone());
        std::thread::spawn(move || {
            for stream in l.incoming().flatten() {
                if down2.load(std::sync::atomic::Ordering::SeqCst) {
                    continue;
                }
                let (sent, speed) = (sent2.clone(), speed2.clone());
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
                    sent.fetch_add(body.len() as u64, std::sync::atomic::Ordering::SeqCst);
                    let _ = write!(
                        w,
                        "HTTP/1.1 206 Partial Content\r\ncontent-range: bytes {a}-{b}/{}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        data.len(),
                        body.len()
                    );
                    let speed = speed.load(std::sync::atomic::Ordering::SeqCst);
                    for part in body.chunks(256 << 10) {
                        if w.write_all(part).is_err() {
                            break;
                        }
                        if speed > 0 {
                            std::thread::sleep(Duration::from_secs_f64(
                                part.len() as f64 / speed as f64,
                            ));
                        }
                    }
                });
            }
        });
        Origin {
            addr,
            seen_auth: seen,
            down,
            speed,
            sent,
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
        // a size and a content request for each file, one more to go back after the header; not one for each tensor
        assert_eq!(o.seen_auth.lock().unwrap().len(), 2 + 2 + 1 + 1);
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
