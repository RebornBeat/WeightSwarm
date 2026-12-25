//! A door for programs that know nothing of WeightSwarm: it speaks as Hugging Face does, and as Ollama's registry does.
//!
//! `HF_ENDPOINT=http://127.0.0.1:7448` makes transformers, vLLM, SGLang, llama.cpp, MLX and everything else built on Hugging Face's
//! client load from here, and `ollama pull 127.0.0.1:7448/org/name:Q4_K_M --insecure` does the same for Ollama. A model that is stored
//! is given from the store; otherwise it comes from the network while it is being read; what nobody has yet is read from Hugging Face
//! once, checked, kept, and is in the network from then on.

use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use sha2::Digest;
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use ws_core::builder::{FileSource, local_file};
use ws_core::origin::{Claim, OriginKind, place_id};
use ws_core::{Error, Keypair, ObjectId, Result};
use ws_hub::import::{Options, store_from};
use ws_hub::{Listing, RemoteFile, gguf_name};
use ws_provider::{Lane, ProviderConfig, WeightProvider};
use ws_store::places::{Settings, file_url, token_env};
use ws_store::web::WebClient;
use ws_swarm::Swarm;

/// Files up to this size that belong to no model are passed on without being kept.
const SMALL: u64 = 16 << 20;
const LISTING_FRESH: Duration = Duration::from_secs(300);
/// Chunks read ahead of what the client has taken.
const AHEAD: usize = 8;

fn err(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

/// What a repository holds, as far as is known here.
#[derive(Clone, Debug)]
struct View {
    repo: String,
    commit: String,
    files: Vec<RemoteFile>,
    license: Option<String>,
    /// Told by the place itself just now, and so complete.
    from_place: bool,
}

/// A file on its way from Hugging Face to this disk.
struct Arriving {
    path: PathBuf,
    size: u64,
    have: AtomicU64,
    failed: Mutex<Option<String>>,
    more: tokio::sync::Notify,
}

/// A model being brought in: its files by path.
struct Bringing {
    files: BTreeMap<String, Arc<Arriving>>,
}

pub struct Gateway {
    home: PathBuf,
    swarm: Arc<Swarm>,
    key: Keypair,
    views: Mutex<HashMap<(String, String), (Instant, View)>>,
    bringing: Mutex<HashMap<String, Arc<Bringing>>>,
    providers: Mutex<HashMap<ObjectId, (Instant, Arc<WeightProvider>)>>,
    /// Names this door may be called by.
    hosts: Vec<String>,
}

struct Request {
    method: String,
    path: String,
    query: String,
    headers: HashMap<String, String>,
}

struct Failure(u16, String);

impl From<Error> for Failure {
    fn from(e: Error) -> Self {
        let text = e.to_string();
        let code = if text.contains("HTTP 404") || text.contains("HTTP 401") {
            404
        } else {
            502
        };
        Failure(code, text)
    }
}

type Answered = std::result::Result<(), Failure>;

impl Gateway {
    pub fn new(home: PathBuf, swarm: Arc<Swarm>, key: Keypair, addr: SocketAddr) -> Arc<Gateway> {
        Arc::new(Gateway {
            home,
            swarm,
            key,
            views: Mutex::default(),
            bringing: Mutex::default(),
            providers: Mutex::default(),
            hosts: vec![
                "localhost".into(),
                "127.0.0.1".into(),
                "[::1]".into(),
                addr.ip().to_string(),
                format!("[::ffff:{}]", addr.ip()),
            ],
        })
    }

    pub async fn serve(self: Arc<Self>, listener: TcpListener) {
        let slots = Arc::new(tokio::sync::Semaphore::new(128));
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            };
            let Ok(slot) = slots.clone().acquire_owned().await else {
                return;
            };
            let me = self.clone();
            tokio::spawn(async move {
                let _slot = slot;
                me.connection(stream).await;
            });
        }
    }

    async fn connection(self: Arc<Self>, mut s: TcpStream) {
        let _ = s.set_nodelay(true);
        // clients of Hugging Face ask many small things one after another over the same connection
        for _ in 0..1000 {
            let Ok(Some(req)) =
                tokio::time::timeout(Duration::from_secs(60), read_request(&mut s)).await
            else {
                return;
            };
            let keep = req
                .headers
                .get("connection")
                .is_none_or(|c| !c.eq_ignore_ascii_case("close"));
            let head = req.method == "HEAD";
            let result = if !self.expected(&req) {
                Err(Failure(
                    403,
                    "this door is for programs on this machine, not for web pages".into(),
                ))
            } else {
                self.answer(&req, &mut s).await
            };
            if let Err(Failure(code, why)) = result {
                tracing::debug!(path = req.path, code, why, "gateway");
                let body = json!({ "error": why }).to_string();
                let headers = [
                    ("content-type", "application/json".to_string()),
                    ("x-error-message", one_line(&why)),
                ];
                if !send(
                    &mut s,
                    code,
                    &headers,
                    if head { None } else { Some(body.as_bytes()) },
                    body.len() as u64,
                )
                .await
                {
                    return;
                }
            }
            if !keep {
                return;
            }
        }
    }

    /// A web page a user visits can make the browser ask this machine, in the name of that page's host or as a picture on it, and
    /// every such question could bring in a model. Programs do not send what browsers add.
    fn expected(&self, r: &Request) -> bool {
        let host = r.headers.get("host").map_or("", String::as_str);
        let named = self.hosts.iter().any(|x| {
            host.split(':')
                .next()
                .is_some_and(|h| x.eq_ignore_ascii_case(h))
        });
        let page = r
            .headers
            .get("sec-fetch-site")
            .is_some_and(|v| v != "none" && v != "same-origin");
        (named || !ws_runtime::server::is_public_name(host))
            && !page
            && !r.headers.contains_key("origin")
    }

    async fn answer(self: &Arc<Self>, r: &Request, s: &mut TcpStream) -> Answered {
        if !matches!(r.method.as_str(), "GET" | "HEAD") {
            return Err(Failure(405, "only reading is possible here".into()));
        }
        let parts: Vec<&str> = r.path.trim_matches('/').split('/').collect();
        match parts[..] {
            [""] | ["health"] => {
                json_out(
                    r,
                    s,
                    &json!({"weightswarm": env!("CARGO_PKG_VERSION")}),
                    &[],
                )
                .await
            }
            ["api", "models", ref rest @ ..] => self.api(r, rest, s).await,
            ["v2"] | ["v2", ""] => json_out(r, s, &json!({}), &[]).await,
            ["v2", ref rest @ ..] => self.registry(r, rest, s).await,
            _ => {
                let i = parts.iter().position(|p| *p == "resolve" || *p == "raw");
                match i {
                    Some(i @ (1 | 2)) if parts.len() > i + 2 => {
                        let v = self.view(&parts[..i].join("/"), parts[i + 1]).await?;
                        self.file(r, &v, &parts[i + 2..].join("/"), s).await
                    }
                    _ => Err(Failure(404, "there is nothing at this address".into())),
                }
            }
        }
    }

    /// What Hugging Face says, if it answers; otherwise what is known here and in the network.
    async fn view(self: &Arc<Self>, repo: &str, rev: &str) -> std::result::Result<View, Failure> {
        let key = (repo.to_ascii_lowercase(), rev.to_string());
        if let Some((at, v)) = self
            .views
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key)
            && at.elapsed() < LISTING_FRESH
        {
            return Ok(v.clone());
        }
        let (repo2, rev2) = (repo.to_string(), rev.to_string());
        let told = tokio::task::spawn_blocking(move || {
            ws_hub::listing(OriginKind::HuggingFace, &repo2, Some(&rev2))
        })
        .await
        .map_err(|e| Failure(500, e.to_string()))?;
        let v = match told {
            Ok(l) => View {
                repo: l.place.clone(),
                commit: l.version.clone(),
                license: l.license.clone(),
                files: l.files,
                from_place: true,
            },
            Err(e) => match self.known(repo, rev).await? {
                Some(v) => v,
                None => return Err(e.into()),
            },
        };
        let mut all = self.views.lock().unwrap_or_else(|p| p.into_inner());
        all.retain(|_, (at, _)| at.elapsed() < LISTING_FRESH);
        all.insert(key, (Instant::now(), v.clone()));
        Ok(v)
    }

    /// Packages here that are from this repository, or are called like it, with the hashes of their files.
    fn stored(
        &self,
        repo: &str,
        rev: Option<&str>,
    ) -> Vec<(ObjectId, String, BTreeMap<String, String>)> {
        let store = &self.swarm.store;
        let mut out = Vec::new();
        for (root, env) in store.list_manifests().unwrap_or_default() {
            let mut hashes = BTreeMap::new();
            let mut commit = None;
            for s in store.statements(&root).all() {
                match &s.statement.claim {
                    Claim::At(o) if o.place.eq_ignore_ascii_case(repo) => {
                        if rev.is_none_or(|r| r.len() < 40 || o.version == r) {
                            commit = Some(o.version.clone());
                            hashes = o.sha256.clone();
                        }
                    }
                    Claim::Files { sha256 } if hashes.is_empty() => hashes = sha256.clone(),
                    _ => {}
                }
            }
            let named = env.manifest.name.eq_ignore_ascii_case(repo)
                || store
                    .names(&root)
                    .iter()
                    .any(|n| n.name.eq_ignore_ascii_case(repo));
            // a version of its own needs something that looks like a commit
            let commit = commit.or_else(|| named.then(|| root.to_hex()[..40].to_string()));
            if let Some(c) = commit {
                out.push((root, c, hashes));
            }
        }
        out
    }

    async fn known(&self, repo: &str, rev: &str) -> std::result::Result<Option<View>, Failure> {
        let mut found = self.stored(repo, Some(rev));
        if found.is_empty() {
            let commit = if rev.len() == 40 { rev } else { "*" };
            let said = self
                .swarm
                .find_statements(&place_id(OriginKind::HuggingFace, repo, commit))
                .await;
            let c = Settings::load(&self.swarm.store)?.confidence();
            for x in said.all() {
                let Claim::At(o) = &x.statement.claim else {
                    continue;
                };
                let root = x.statement.subject;
                if c.accepts(&x.signers()?) && self.swarm.pull_manifest(&root, None).await.is_ok() {
                    self.swarm.store.add_statements(&root, [x.clone()])?;
                    found.push((root, o.version.clone(), o.sha256.clone()));
                }
            }
        }
        let Some(commit) = found.first().map(|f| f.1.clone()) else {
            return Ok(None);
        };
        let mut v = View {
            repo: repo.to_string(),
            commit: commit.clone(),
            files: Vec::new(),
            license: None,
            from_place: false,
        };
        for (root, c, hashes) in found.iter().filter(|f| f.1 == commit) {
            debug_assert_eq!(*c, commit);
            let m = self.swarm.store.load_envelope(root)?.manifest;
            v.license = v.license.or(m.license.clone());
            for f in &m.files {
                if !v.files.iter().any(|x| x.path == f.path) {
                    v.files.push(RemoteFile {
                        path: f.path.clone(),
                        size: Some(f.size),
                        // without the file's SHA-256 our own hash of it is as good a mark for "unchanged"
                        sha256: hashes
                            .get(&f.path)
                            .cloned()
                            .or_else(|| Some(f.blake3.to_hex())),
                        git_sha1: None,
                    });
                }
            }
        }
        Ok(Some(v))
    }

    // ───────────────────────────── as Hugging Face ─────────────────────────────

    async fn api(self: &Arc<Self>, r: &Request, rest: &[&str], s: &mut TcpStream) -> Answered {
        let verbs = ["revision", "tree", "refs"];
        let i = rest
            .iter()
            .position(|p| verbs.contains(p))
            .filter(|i| *i > 0)
            .unwrap_or(rest.len());
        let repo = rest[..i].join("/");
        let rev = rest.get(i + 1).copied().unwrap_or("main");
        let refs = rest.get(i) == Some(&"refs");
        let v = self
            .view(&repo, &if refs { "main".into() } else { unescape(rev) })
            .await?;
        let commit = [("x-repo-commit", v.commit.clone())];
        // llama.cpp asks for the branches first; only the one it was brought in from is known here
        if refs {
            let main = json!({"name": "main", "ref": "refs/heads/main", "targetCommit": v.commit});
            return json_out(
                r,
                s,
                &json!({"branches": [main], "tags": [], "converts": []}),
                &[],
            )
            .await;
        }
        if rest.get(i) == Some(&"tree") {
            let below = rest.get(i + 2..).map(|p| p.join("/")).unwrap_or_default();
            let all = r.query.contains("recursive=true")
                || r.query.contains("recursive=True")
                || r.query.contains("recursive=1");
            let mut list = Vec::new();
            let mut dirs = std::collections::BTreeSet::new();
            for f in &v.files {
                let Some(rel) = (if below.is_empty() {
                    Some(f.path.as_str())
                } else {
                    f.path.strip_prefix(&format!("{below}/"))
                }) else {
                    continue;
                };
                if let Some((d, _)) = rel.split_once('/').filter(|_| !all) {
                    let d = if below.is_empty() {
                        d.to_string()
                    } else {
                        format!("{below}/{d}")
                    };
                    if dirs.insert(d.clone()) {
                        list.push(json!({"type": "directory", "oid": "0".repeat(40), "size": 0, "path": d}));
                    }
                    continue;
                }
                let mut e = json!({"type": "file", "oid": oid(f), "size": f.size, "path": f.path});
                if let Some(sha) = f.sha256.as_ref().filter(|_| f.git_sha1.is_none()) {
                    e["lfs"] = json!({"oid": sha, "size": f.size, "pointerSize": 134});
                }
                list.push(e);
            }
            return json_out(r, s, &Value::Array(list), &commit).await;
        }
        let siblings: Vec<Value> = v
            .files
            .iter()
            .map(|f| {
                let mut e = json!({"rfilename": f.path, "size": f.size, "blobId": oid(f)});
                if let Some(sha) = f.sha256.as_ref().filter(|_| f.git_sha1.is_none()) {
                    e["lfs"] = json!({"sha256": sha, "size": f.size, "pointerSize": 134});
                }
                e
            })
            .collect();
        let tags: Vec<String> = v.license.iter().map(|l| format!("license:{l}")).collect();
        let body = json!({
            "_id": &v.commit[..24.min(v.commit.len())], "id": v.repo, "modelId": v.repo, "sha": v.commit, "private": false,
            "gated": false, "disabled": false, "downloads": 0, "likes": 0, "tags": tags, "cardData": {"license": v.license},
            "lastModified": "2026-01-01T00:00:00.000Z", "createdAt": "2026-01-01T00:00:00.000Z", "siblings": siblings,
        });
        json_out(r, s, &body, &commit).await
    }

    async fn file(
        self: &Arc<Self>,
        r: &Request,
        v: &View,
        path: &str,
        s: &mut TcpStream,
    ) -> Answered {
        let path = unescape(path);
        let Some(f) = v.files.iter().find(|f| f.path == path) else {
            return Err(Failure(404, format!("{} has no file {path}", v.repo)));
        };
        let size = f
            .size
            .ok_or_else(|| Failure(502, "its size is not known".into()))?;
        let etag = f.git_sha1.clone().or(f.sha256.clone()).unwrap_or_default();
        let (from, to, partial) = match r.headers.get("range").map(|x| range_of(x, size)) {
            None => (0, size, false),
            Some(Some((a, b))) => (a, b, true),
            Some(None) => {
                let h = [("content-range", format!("bytes */{size}"))];
                send(s, 416, &h, Some(b""), 0).await;
                return Ok(());
            }
        };
        let mut headers = vec![
            ("content-type", "application/octet-stream".to_string()),
            ("etag", format!("\"{etag}\"")),
            ("x-repo-commit", v.commit.clone()),
            ("x-linked-etag", format!("\"{etag}\"")),
            ("x-linked-size", size.to_string()),
            ("accept-ranges", "bytes".to_string()),
            (
                "content-disposition",
                format!(
                    "inline; filename=\"{}\"",
                    path.rsplit('/').next().unwrap_or("file").replace('"', "")
                ),
            ),
        ];
        if partial {
            headers.push((
                "content-range",
                format!("bytes {from}-{}/{size}", to.max(1) - 1),
            ));
        }
        let status = if partial { 206 } else { 200 };
        if r.method == "HEAD" {
            send(s, status, &headers, None, to - from).await;
            return Ok(());
        }
        let mut body = self.open(v, &path, size).await?;
        if !send(s, status, &headers, None, to - from).await {
            return Ok(());
        }
        let r = body.copy(from, to, s).await;
        if let Err(e) = r {
            tracing::warn!("gateway: {path}: {e}");
            // the length was promised: closing is the only way left to say that it cannot be kept
            let _ = s.shutdown().await;
        }
        Ok(())
    }

    /// Where the bytes of a file will come from.
    async fn open(
        self: &Arc<Self>,
        v: &View,
        path: &str,
        size: u64,
    ) -> std::result::Result<Body, Failure> {
        // 1. a package here, or known to the network, that has it
        if let Some(b) = self.from_package(v, path).await? {
            return Ok(b);
        }
        let l = Listing {
            kind: OriginKind::HuggingFace,
            place: v.repo.clone(),
            version: v.commit.clone(),
            files: v.files.clone(),
            license: v.license.clone(),
            gated: false,
            made_from: vec![],
            infohash: None,
        };
        let picked = pick(l, path);
        if picked.files.iter().any(|f| f.path == path) {
            // 2. the network has the package under this place's name
            let said = self
                .swarm
                .find_statements(&place_id(OriginKind::HuggingFace, &v.repo, &v.commit))
                .await;
            for x in said.all() {
                let Claim::At(o) = &x.statement.claim else {
                    continue;
                };
                let same = o.sha256.len() == picked.files.len()
                    && picked
                        .files
                        .iter()
                        .all(|f| match (&f.sha256, o.sha256.get(&f.path)) {
                            (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
                            (None, Some(_)) => true,
                            _ => false,
                        });
                let root = x.statement.subject;
                if same && self.swarm.pull_manifest(&root, None).await.is_ok() {
                    self.swarm.store.pin(&root)?;
                    // compared with the place's hashes once it is complete, see `complete`
                    self.swarm.store.add_statements(&root, [x.clone()])?;
                    self.clone().complete(root, picked.clone());
                    if let Some(b) = self.package_body(&root, path).await? {
                        return Ok(b);
                    }
                }
            }
            // 3. nobody has it: bring it in
            if v.from_place {
                let b = self.bring(picked)?;
                if let Some(a) = b.files.get(path) {
                    return Ok(Body::Arriving(a.clone()));
                }
            }
        }
        // 4. something beside the model
        if v.from_place {
            if size > SMALL {
                tracing::info!(
                    "gateway: {path} is not part of the model and is passed on without being kept"
                );
            }
            let url = file_url(OriginKind::HuggingFace, &v.repo, &v.commit, path)
                .expect("this place has addresses");
            return Ok(Body::Web(
                WebClient::new(token_env(OriginKind::HuggingFace)),
                url,
            ));
        }
        Err(Failure(404, format!("nobody has {path} now")))
    }

    async fn from_package(
        self: &Arc<Self>,
        v: &View,
        path: &str,
    ) -> std::result::Result<Option<Body>, Failure> {
        for (root, commit, hashes) in self.stored(&v.repo, Some(&v.commit)) {
            if commit != v.commit {
                continue;
            }
            let wanted = v
                .files
                .iter()
                .find(|f| f.path == path)
                .and_then(|f| f.sha256.as_ref());
            // the same content may be here under another name of the same repository
            let here = match wanted {
                Some(w) => hashes
                    .iter()
                    .find(|(_, h)| h.eq_ignore_ascii_case(w))
                    .map(|(p, _)| p.clone()),
                None => None,
            };
            let unknown = !hashes.contains_key(path) || wanted.is_none();
            let Some(name) = here.or_else(|| unknown.then(|| path.to_string())) else {
                continue;
            };
            if let Some(b) = self.package_body(&root, &name).await? {
                return Ok(Some(b));
            }
        }
        Ok(None)
    }

    async fn package_body(
        &self,
        root: &ObjectId,
        path: &str,
    ) -> std::result::Result<Option<Body>, Failure> {
        let ready = {
            let mut all = self.providers.lock().unwrap_or_else(|p| p.into_inner());
            all.retain(|_, (at, _)| at.elapsed() < LISTING_FRESH);
            all.get(root).map(|p| p.1.clone())
        };
        let p = match ready {
            Some(p) => p,
            None => {
                let m = self.swarm.store.load_envelope(root)?.manifest;
                let known = if ws_store::missing_locally(&self.swarm.store, root)? > 0 {
                    self.swarm.coverage(root, &m).await
                } else {
                    Default::default()
                };
                let (sources, _) = self.swarm.sources_for(root, &m, &known)?;
                let cfg = ProviderConfig {
                    ram_budget: 64 << 20,
                    ..Default::default()
                };
                let p = Arc::new(WeightProvider::new(
                    m,
                    sources,
                    Some(self.swarm.store.clone()),
                    cfg,
                )?);
                let mut all = self.providers.lock().unwrap_or_else(|p| p.into_inner());
                all.insert(*root, (Instant::now(), p.clone()));
                p
            }
        };
        let n = p.manifest().files.iter().position(|f| f.path == path);
        Ok(n.map(|n| Body::Package(p, n)))
    }

    /// Fetches what is missing of a package while its files are being read, and compares it with the place's hashes at the end.
    fn complete(self: Arc<Self>, root: ObjectId, l: Listing) {
        tokio::spawn(async move {
            let store = self.swarm.store.clone();
            match self.swarm.fill(&root, None).await {
                Ok(f) if f.report.unavailable.is_empty() => {}
                Ok(f) => {
                    return tracing::warn!(
                        "gateway: {} parts of {} are nowhere to be had now",
                        f.report.unavailable.len(),
                        l.place
                    );
                }
                Err(e) => return tracing::warn!("gateway: {}: {e}", l.place),
            }
            let checked = tokio::task::block_in_place(|| {
                ws_hub::seed_of(&store, &root, &l, &self.key, |_| ())
            });
            match checked {
                Ok(_) => {
                    let _ = self.swarm.announce_model(&root).await;
                    if self.swarm.may_be_shared(&root) {
                        let _ = self.swarm.publish_statements(&root).await;
                    }
                    tracing::info!(
                        "{} came from the network and is what Hugging Face has",
                        l.place
                    );
                }
                Err(e) => {
                    tracing::error!(
                        "{} from the network is NOT what Hugging Face has and is removed: {e}",
                        l.place
                    );
                    if let Ok(env) = store.load_envelope(&root) {
                        let _ = store.remove_manifest(&root);
                        let _ = store.remove_unneeded(env.manifest.unique_chunk_ids());
                    }
                }
            }
        });
    }

    /// Starts reading a model from Hugging Face, or joins those who wait for it already.
    fn bring(self: &Arc<Self>, l: Listing) -> std::result::Result<Arc<Bringing>, Failure> {
        let names: Vec<&str> = l.files.iter().map(|f| f.path.as_str()).collect();
        let id = hex::encode(sha2::Sha256::digest(format!(
            "{}\n{}\n{}",
            l.place,
            l.version,
            names.join("\n")
        )));
        let mut all = self.bringing.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(b) = all.get(&id) {
            return Ok(b.clone());
        }
        let free = ws_store::fsutil::free_space(self.swarm.store.root()).unwrap_or(u64::MAX);
        let largest = l.files.iter().filter_map(|f| f.size).max().unwrap_or(0);
        if free < l.total_size() + largest + crate::source_cmd::KEEP_FREE {
            return Err(Failure(
                507,
                format!(
                    "{} needs {}, and the disk has {} free",
                    l.place,
                    crate::human(l.total_size()),
                    crate::human(free)
                ),
            ));
        }
        let dir = self.home.join("arriving").join(&id[..16]);
        std::fs::create_dir_all(&dir).map_err(Error::from)?;
        let mut files = BTreeMap::new();
        for (i, f) in l.files.iter().enumerate() {
            let path = dir.join(i.to_string());
            files.insert(
                f.path.clone(),
                Arc::new(Arriving {
                    path,
                    size: f.size.unwrap_or(0),
                    have: AtomicU64::new(0),
                    failed: Mutex::default(),
                    more: tokio::sync::Notify::new(),
                }),
            );
        }
        let b = Arc::new(Bringing { files });
        all.insert(id.clone(), b.clone());
        drop(all);
        let (me, b2) = (self.clone(), b.clone());
        tokio::spawn(async move {
            let r = me.bring_in(&l, &b2).await;
            if let Err(e) = &r {
                tracing::error!("gateway: {}: {e}", l.place);
            }
            // the next request finds the package, or starts anew; whoever reads a file now still needs it
            me.bringing
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&id);
            tokio::time::sleep(Duration::from_secs(30)).await;
            let _ = std::fs::remove_dir_all(&dir);
        });
        Ok(b)
    }

    async fn bring_in(&self, l: &Listing, b: &Bringing) -> Result<ObjectId> {
        use futures::StreamExt;
        tracing::info!(
            "{} is not in the network yet: reading it from Hugging Face",
            l.place
        );
        let all = futures::stream::iter(l.files.clone()).map(|f| {
            let a = b.files[&f.path].clone();
            let url = file_url(l.kind, &l.place, &l.version, &f.path);
            async move {
                let a2 = a.clone();
                let r = tokio::task::spawn_blocking(move || {
                    fetch_to(&url.ok_or_else(|| err("no address"))?, &a2)
                })
                .await;
                let r = r.map_err(err).and_then(|r| r);
                if let Err(e) = &r {
                    *a.failed.lock().unwrap_or_else(|p| p.into_inner()) = Some(e.to_string());
                }
                a.more.notify_waiters();
                r
            }
        });
        let results: Vec<Result<()>> = all.buffer_unordered(4).collect().await;
        results.into_iter().collect::<Result<Vec<()>>>()?;
        let store = self.swarm.store.clone();
        let o = Options {
            keep: true,
            now: crate::now_unix(),
            ..Default::default()
        };
        let got = tokio::task::block_in_place(|| {
            let sources: Vec<(String, Box<dyn FileSource>)> = l
                .files
                .iter()
                .map(|f| (f.path.clone(), local_file(b.files[&f.path].path.clone())))
                .collect();
            store_from(&store, l, &sources, &o, &self.key, |_| (), |_| ())
        })?;
        self.swarm.announce_model(&got.root).await?;
        if self.swarm.may_be_shared(&got.root) {
            self.swarm.publish_statements(&got.root).await?;
        }
        tracing::info!(root = %got.root, "{} is in the network now", l.place);
        Ok(got.root)
    }

    // ───────────────────────────── as Ollama's registry ─────────────────────────────

    async fn registry(self: &Arc<Self>, r: &Request, rest: &[&str], s: &mut TcpStream) -> Answered {
        let Some(i) = rest
            .iter()
            .position(|p| *p == "manifests" || *p == "blobs")
            .filter(|i| *i > 0)
        else {
            return Err(Failure(404, "not a registry address".into()));
        };
        let repo = rest[..i]
            .iter()
            .filter(|p| **p != "library")
            .copied()
            .collect::<Vec<_>>()
            .join("/");
        let what = unescape(&rest[i + 1..].join("/"));
        if rest[i] == "blobs" {
            return self
                .blob(r, &repo, what.trim_start_matches("sha256:"), s)
                .await;
        }
        let v = self.view(&repo, "main").await?;
        let f = quant(&v.files, &what).ok_or_else(|| {
            let all: Vec<&str> = v
                .files
                .iter()
                .map(|f| f.path.as_str())
                .filter(|p| p.ends_with(".gguf"))
                .collect();
            Failure(
                404,
                format!(
                    "{repo} has no single GGUF file for '{what}'; it has: {}",
                    all.join(", ")
                ),
            )
        })?;
        let eyes = v
            .files
            .iter()
            .find(|f| f.path.ends_with(".gguf") && f.path.to_ascii_lowercase().contains("mmproj"));
        if r.headers
            .get("user-agent")
            .is_some_and(|a| a.contains("llama-cpp"))
        {
            let file = |f: &RemoteFile| json!({"rfilename": f.path, "size": f.size, "lfs": {"sha256": f.sha256, "size": f.size}});
            let mut body = json!({"ggufFile": file(f)});
            if let Some(e) = eyes {
                body["mmprojFile"] = file(e);
            }
            return json_out(r, s, &body, &[("x-repo-commit", v.commit.clone())]).await;
        }
        let layer = |kind: &str, sha: &str, size: u64| json!({"mediaType": format!("application/vnd.ollama.image.{kind}"), "digest": format!("sha256:{sha}"), "size": size});
        let mut layers = vec![layer(
            "model",
            f.sha256.as_deref().unwrap_or(""),
            f.size.unwrap_or(0),
        )];
        if let Some(e) = eyes {
            layers.push(layer(
                "projector",
                e.sha256.as_deref().unwrap_or(""),
                e.size.unwrap_or(0),
            ));
        }
        // the chat template is in the first part of the file
        let mut head = Collect(Vec::new());
        let mut body = self.open(&v, &f.path, f.size.unwrap_or(0)).await?;
        let mut template = None;
        for want in [1u64 << 20, 16 << 20, 64 << 20] {
            head.0.clear();
            body.copy(0, want.min(f.size.unwrap_or(0)), &mut head)
                .await?;
            if let Ok(h) = ws_runtime::gguf::parse_header(&head.0) {
                template = h.str("tokenizer.chat_template").and_then(ollama_template);
                break;
            }
        }
        let mut small: Vec<Vec<u8>> = Vec::new();
        if let Some((t, stop)) = template {
            small.push(t.as_bytes().to_vec());
            layers.push(layer(
                "template",
                &hex::encode(sha2::Sha256::digest(t)),
                t.len() as u64,
            ));
            let p = json!({ "stop": stop }).to_string().into_bytes();
            layers.push(layer(
                "params",
                &hex::encode(sha2::Sha256::digest(&p)),
                p.len() as u64,
            ));
            small.push(p);
        }
        let ids: Vec<Value> = layers.iter().map(|l| l["digest"].clone()).collect();
        let config = json!({"model_format": "gguf", "model_family": "llama", "model_families": ["llama"], "architecture": "amd64", "os": "linux", "rootfs": {"type": "layers", "diff_ids": ids}}).to_string();
        let digest = hex::encode(sha2::Sha256::digest(&config));
        let size = config.len();
        small.push(config.into_bytes());
        let dir = self.home.join("registry");
        std::fs::create_dir_all(&dir).map_err(Error::from)?;
        for b in small {
            std::fs::write(dir.join(hex::encode(sha2::Sha256::digest(&b))), &b)
                .map_err(Error::from)?;
        }
        let m = json!({
            "schemaVersion": 2, "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
            "config": {"mediaType": "application/vnd.docker.container.image.v1+json", "digest": format!("sha256:{digest}"), "size": size},
            "layers": layers,
        });
        json_out(r, s, &m, &[]).await
    }

    async fn blob(
        self: &Arc<Self>,
        r: &Request,
        repo: &str,
        sha: &str,
        s: &mut TcpStream,
    ) -> Answered {
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Failure(404, "not a digest".into()));
        }
        // Ollama asks for an address to read from, and accepts no answer but a redirection to another host
        if r.method == "GET" && !r.query.contains("direct") {
            let host = r.headers.get("host").cloned().unwrap_or_default();
            let to = format!("http://{}{}?direct=1", other_name(&host), r.path);
            send(s, 307, &[("location", to)], Some(b""), 0).await;
            return Ok(());
        }
        if let Ok(b) = std::fs::read(self.home.join("registry").join(sha)) {
            let h = [("content-type", "application/octet-stream".to_string())];
            send(
                s,
                200,
                &h,
                if r.method == "HEAD" { None } else { Some(&b) },
                b.len() as u64,
            )
            .await;
            return Ok(());
        }
        let v = self.view(repo, "main").await?;
        let path = v
            .files
            .iter()
            .find(|f| f.sha256.as_deref() == Some(sha))
            .map(|f| f.path.clone());
        self.file(
            r,
            &v,
            &path.ok_or_else(|| Failure(404, "no such blob".into()))?,
            s,
        )
        .await
    }
}

/// The files of the package that holds `path`: the model, or of many quantizations the one asked for.
fn pick(mut l: Listing, path: &str) -> Listing {
    let mut standard = l.clone();
    if standard.select(&[], false).is_ok() && standard.files.iter().any(|f| f.path == path) {
        return standard;
    }
    let name = gguf_name(path).to_string();
    l.files
        .retain(|f| f.path.ends_with(".gguf") && gguf_name(&f.path) == name);
    l
}

/// The GGUF a tag means: `Q4_K_M`, a file's name, or `latest`.
fn quant<'a>(files: &'a [RemoteFile], tag: &str) -> Option<&'a RemoteFile> {
    let all: Vec<&RemoteFile> = files
        .iter()
        .filter(|f| f.path.ends_with(".gguf") && !f.path.to_ascii_lowercase().contains("mmproj"))
        .collect();
    let tag = tag.to_ascii_lowercase();
    if tag == "latest" || tag.is_empty() {
        let pre = ["q4_k_m", "q4_0", "q8_0"];
        let best = pre
            .iter()
            .find_map(|q| all.iter().find(|f| f.path.to_ascii_lowercase().contains(q)));
        return best.or(all.first()).copied();
    }
    let tag = tag.trim_end_matches(".gguf");
    let stem = |f: &RemoteFile| {
        f.path
            .rsplit('/')
            .next()
            .unwrap_or("")
            .trim_end_matches(".gguf")
            .to_ascii_lowercase()
    };
    let exact = all.iter().find(|f| stem(f) == tag);
    // `q4_k_m` must not find `iq4_k_m`
    let ends = || {
        all.iter().find(|f| {
            let s = stem(f);
            s.strip_suffix(tag)
                .is_some_and(|h| h.ends_with(['-', '.', '_']))
        })
    };
    exact.or_else(ends).copied()
}

/// Ollama's own template language for the usual kinds of chat template, recognised by their marks, and where an answer ends.
fn ollama_template(jinja: &str) -> Option<(&'static str, Vec<&'static str>)> {
    Some(if jinja.contains("<|im_start|>") {
        (
            "{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}<|im_start|>assistant\n",
            vec!["<|im_start|>", "<|im_end|>"],
        )
    } else if jinja.contains("<|start_header_id|>") {
        (
            "{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>\n\n{{ .Content }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>\n\n",
            vec!["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
        )
    } else if jinja.contains("<start_of_turn>") {
        (
            "{{- range .Messages }}<start_of_turn>{{ if eq .Role \"assistant\" }}model{{ else }}user{{ end }}\n{{ .Content }}<end_of_turn>\n{{ end }}<start_of_turn>model\n",
            vec!["<end_of_turn>"],
        )
    } else if jinja.contains("[INST]") {
        (
            "{{- range .Messages }}{{ if eq .Role \"assistant\" }} {{ .Content }}</s>{{ else }}[INST] {{ .Content }} [/INST]{{ end }}{{ end }}",
            vec!["[INST]", "[/INST]"],
        )
    } else if jinja.contains("<|end|>") && jinja.contains("<|user|>") {
        (
            "{{- range .Messages }}<|{{ .Role }}|>\n{{ .Content }}<|end|>\n{{ end }}<|assistant|>\n",
            vec!["<|end|>", "<|user|>", "<|assistant|>"],
        )
    } else {
        return None;
    })
}

/// Reads a file into its place on disk, telling how far it is. A file begun before goes on where it stopped.
fn fetch_to(url: &str, a: &Arriving) -> Result<()> {
    use std::io::{Read, Write};
    let client = WebClient::new(token_env(OriginKind::HuggingFace));
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&a.path)?;
    let mut have = out.metadata()?.len();
    if have > a.size {
        out.set_len(0)?;
        have = 0;
    }
    a.have.store(have, Ordering::Release);
    let src = ws_store::web::WebFile::sized(client, url, a.size);
    let mut r = src.open_at(have)?;
    let mut buf = vec![0u8; 256 << 10];
    while have < a.size {
        let n = r.read(&mut buf)?;
        if n == 0 {
            return Err(err("the file ended early"));
        }
        out.write_all(&buf[..n])?;
        have += n as u64;
        a.have.store(have, Ordering::Release);
        a.more.notify_waiters();
    }
    Ok(())
}

enum Body {
    Package(Arc<WeightProvider>, usize),
    Arriving(Arc<Arriving>),
    Web(WebClient, String),
}

struct Collect(Vec<u8>);

impl tokio::io::AsyncWrite for Collect {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
        b: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        self.0.extend_from_slice(b);
        std::task::Poll::Ready(Ok(b.len()))
    }
    fn poll_flush(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }
    fn poll_shutdown(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }
}

impl Body {
    async fn copy<W: tokio::io::AsyncWrite + Unpin>(
        &mut self,
        from: u64,
        to: u64,
        out: &mut W,
    ) -> Result<()> {
        use futures::StreamExt;
        match self {
            Body::Package(p, n) => {
                let mut at = 0u64;
                let mut parts = Vec::new();
                for c in &p.manifest().files[*n].chunks {
                    let end = at + u64::from(c.len);
                    if end > from && at < to {
                        parts.push((*c, at));
                    }
                    at = end;
                }
                let p = p.clone();
                let mut got = futures::stream::iter(parts)
                    .map(|(c, at)| {
                        let p = p.clone();
                        async move { p.chunk(&c, Lane::Inference).await.map(|b| (at, b)) }
                    })
                    .buffered(AHEAD);
                while let Some(r) = got.next().await {
                    let (at, b) = r?;
                    let lo = from.saturating_sub(at) as usize;
                    let hi = (to - at).min(b.len() as u64) as usize;
                    out.write_all(&b[lo..hi]).await?;
                }
            }
            Body::Arriving(a) => {
                let mut at = from;
                let mut file: Option<tokio::fs::File> = None;
                let mut buf = vec![0u8; 256 << 10];
                while at < to {
                    let more = a.more.notified();
                    let have = a.have.load(Ordering::Acquire).min(to);
                    if have <= at {
                        if let Some(e) = a.failed.lock().unwrap_or_else(|p| p.into_inner()).clone()
                        {
                            return Err(err(e));
                        }
                        let _ = tokio::time::timeout(Duration::from_millis(500), more).await;
                        continue;
                    }
                    let f = match &mut file {
                        Some(f) => f,
                        None => {
                            let mut f = tokio::fs::File::open(&a.path).await?;
                            f.seek(std::io::SeekFrom::Start(at)).await?;
                            file.insert(f)
                        }
                    };
                    let n = f
                        .read(&mut buf[..((have - at).min(256 << 10)) as usize])
                        .await?;
                    if n == 0 {
                        return Err(err("the file on disk is shorter than it was said to be"));
                    }
                    out.write_all(&buf[..n]).await?;
                    at += n as u64;
                }
            }
            Body::Web(client, url) => {
                let (tx, mut rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>>>(4);
                let (client, url) = (client.clone(), url.clone());
                tokio::task::spawn_blocking(move || {
                    use std::io::Read;
                    let r = client.get(&url, from, Some(to - from));
                    let mut body = match r {
                        Ok((_, _, b)) => b.take(to - from),
                        Err(e) => return drop(tx.blocking_send(Err(e))),
                    };
                    loop {
                        let mut buf = vec![0u8; 64 << 10];
                        match body.read(&mut buf) {
                            Ok(0) => return,
                            Ok(n) => {
                                buf.truncate(n);
                                if tx.blocking_send(Ok(buf)).is_err() {
                                    return;
                                }
                            }
                            Err(e) => return drop(tx.blocking_send(Err(e.into()))),
                        }
                    }
                });
                let mut n = 0;
                while let Some(b) = rx.recv().await {
                    let b = b?;
                    n += b.len() as u64;
                    out.write_all(&b).await?;
                }
                if n != to - from {
                    return Err(err("the place ended its answer early"));
                }
            }
        }
        Ok(())
    }
}

/// The same host under another name.
fn other_name(host: &str) -> String {
    let (name, port) = host.rsplit_once(':').unwrap_or((host, "80"));
    match name.parse::<std::net::Ipv4Addr>() {
        Ok(ip) if ip.is_loopback() => format!("localhost:{port}"),
        Ok(ip) => format!("[::ffff:{ip}]:{port}"),
        Err(_) if name == "localhost" => format!("127.0.0.1:{port}"),
        // names are the same whatever their capitals, but not for Ollama's comparison
        Err(_) => format!("{}:{port}", name.to_ascii_uppercase()),
    }
}

fn oid(f: &RemoteFile) -> String {
    f.git_sha1
        .clone()
        .unwrap_or_else(|| f.sha256.as_deref().unwrap_or("").chars().take(40).collect())
}

fn one_line(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_control() || !c.is_ascii() {
                ' '
            } else {
                c
            }
        })
        .take(300)
        .collect()
}

fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2]))
        {
            out.push((h * 16 + l) as u8);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// First and one past the last byte of a `Range` header; `None` if it cannot be met.
fn range_of(h: &str, size: u64) -> Option<(u64, u64)> {
    let (a, b) = h
        .trim()
        .strip_prefix("bytes=")?
        .split(',')
        .next()?
        .split_once('-')?;
    let (from, to) = match (a.trim(), b.trim()) {
        ("", n) => (size.saturating_sub(n.parse().ok()?), size),
        (a, "") => (a.parse().ok()?, size),
        (a, b) => (
            a.parse().ok()?,
            b.parse::<u64>().ok()?.saturating_add(1).min(size),
        ),
    };
    (from < to).then_some((from, to))
}

async fn read_request(s: &mut TcpStream) -> Option<Request> {
    let mut buf = Vec::with_capacity(1024);
    let mut b = [0u8; 1];
    // byte by byte from the socket's buffer: what follows belongs to the next request
    while !buf.ends_with(b"\r\n\r\n") {
        if buf.len() > 32 << 10 || s.read(&mut b).await.ok()? == 0 {
            return None;
        }
        buf.push(b[0]);
    }
    let text = String::from_utf8(buf).ok()?;
    let mut lines = text.split("\r\n");
    let mut first = lines.next()?.split(' ');
    let (method, target) = (first.next()?.to_string(), first.next()?);
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let headers: HashMap<String, String> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    // nothing asked here has a body; a client that sends one is read past it
    let len: u64 = headers
        .get("content-length")
        .and_then(|l| l.parse().ok())
        .unwrap_or(0);
    if len > 1 << 20 {
        return None;
    }
    let mut skip = vec![0u8; len as usize];
    s.read_exact(&mut skip).await.ok()?;
    Some(Request {
        method,
        path: path.to_string(),
        query: query.to_string(),
        headers,
    })
}

async fn send(
    s: &mut TcpStream,
    code: u16,
    headers: &[(&str, String)],
    body: Option<&[u8]>,
    len: u64,
) -> bool {
    let text = match code {
        200 => "OK",
        206 => "Partial Content",
        307 => "Temporary Redirect",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        416 => "Range Not Satisfiable",
        507 => "Insufficient Storage",
        _ => "Error",
    };
    let mut h = format!("HTTP/1.1 {code} {text}\r\ncontent-length: {len}\r\n");
    for (k, v) in headers {
        h.push_str(&format!("{k}: {v}\r\n"));
    }
    if code == 404 {
        // Hugging Face's client tells "no such repository" from "no network" by this
        h.push_str("x-error-code: EntryNotFound\r\n");
    }
    h.push_str("\r\n");
    if s.write_all(h.as_bytes()).await.is_err() {
        return false;
    }
    match body {
        Some(b) => s.write_all(b).await.is_ok(),
        None => true,
    }
}

async fn json_out(r: &Request, s: &mut TcpStream, v: &Value, extra: &[(&str, String)]) -> Answered {
    let b = v.to_string();
    let mut h = vec![("content-type", "application/json".to_string())];
    h.extend(extra.iter().map(|(k, v)| (*k, v.clone())));
    send(
        s,
        200,
        &h,
        if r.method == "HEAD" {
            None
        } else {
            Some(b.as_bytes())
        },
        b.len() as u64,
    )
    .await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(names: &[&str]) -> Vec<RemoteFile> {
        let one = |n: &&str| RemoteFile {
            path: n.to_string(),
            size: Some(1),
            ..Default::default()
        };
        names.iter().map(one).collect()
    }

    #[test]
    fn tags_find_their_file() {
        let f = files(&[
            "README.md",
            "m-IQ4_K_M.gguf",
            "m-Q4_K_M.gguf",
            "m-Q8_0.gguf",
            "mmproj-m.gguf",
        ]);
        for (tag, want) in [
            ("Q4_K_M", "m-Q4_K_M.gguf"),
            ("latest", "m-IQ4_K_M.gguf"),
            ("q8_0", "m-Q8_0.gguf"),
            ("m-Q8_0.gguf", "m-Q8_0.gguf"),
        ] {
            assert_eq!(quant(&f, tag).unwrap().path, want, "{tag}");
        }
        assert!(quant(&f, "Q2_K").is_none());
    }

    #[test]
    fn ranges_are_read_as_the_standard_says() {
        assert_eq!(range_of("bytes=0-0", 10), Some((0, 1)));
        assert_eq!(range_of("bytes=5-", 10), Some((5, 10)));
        assert_eq!(range_of("bytes=-3", 10), Some((7, 10)));
        assert_eq!(range_of("bytes=2-99", 10), Some((2, 10)));
        for bad in ["bytes=10-", "bytes=5-2", "x", "bytes=a-b"] {
            assert_eq!(range_of(bad, 10), None, "{bad}");
        }
    }

    #[test]
    fn addresses_are_unescaped() {
        assert_eq!(unescape("a%2Fb%20c%zz%4"), "a/b c%zz%4");
    }

    #[test]
    fn a_file_belongs_to_the_model_or_to_its_own_quantization() {
        let l = |names: &[&str]| {
            let mut l = Listing::local(std::iter::empty());
            l.files = files(names);
            l
        };
        let model = l(&["config.json", "model.safetensors", "onnx/model.onnx"]);
        assert_eq!(pick(model.clone(), "config.json").files.len(), 2);
        assert!(pick(model, "onnx/model.onnx").files.is_empty());
        let many = l(&[
            "README.md",
            "m-Q4-00001-of-00002.gguf",
            "m-Q4-00002-of-00002.gguf",
            "m-Q8.gguf",
        ]);
        assert_eq!(
            pick(many.clone(), "m-Q4-00001-of-00002.gguf").files.len(),
            2
        );
        assert!(pick(many, "README.md").files.is_empty());
    }
}
