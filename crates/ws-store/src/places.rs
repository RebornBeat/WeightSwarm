//! The addresses of the places models come from, what this machine believes about them, and which it may use.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use ws_core::manifest::Manifest;
use ws_core::origin::{Confidence, Known, Origin, OriginKind, Signed, Statements};
use ws_core::{ObjectId, PublicKey, Result};

use crate::object_store::ObjectStore;
use crate::web::WebSeed;

/// The variable a token for the place is read from, if it is set.
pub fn token_env(kind: OriginKind) -> Option<String> {
    let v = match kind {
        OriginKind::HuggingFace => "HF_TOKEN",
        OriginKind::ModelScope => "MODELSCOPE_API_TOKEN",
        OriginKind::PirateFace => "PIRATEFACE_KEY",
        _ => return None,
    };
    std::env::var_os(v)
        .filter(|s| !s.is_empty())
        .map(|_| v.to_string())
}

static OWN_DOOR: std::sync::OnceLock<u16> = std::sync::OnceLock::new();

/// This process answers in Hugging Face's place at this port. Whoever points `HF_ENDPOINT` there for all programs points it there for
/// this one too, which must not ask itself.
pub fn set_own_door(port: u16) {
    let _ = OWN_DOOR.set(port);
}

fn is_own_door(address: &str) -> bool {
    let host = address
        .split("://")
        .nth(1)
        .unwrap_or(address)
        .trim_end_matches('/');
    let here = ["127.0.0.1", "localhost", "[::1]", "0.0.0.0"];
    OWN_DOOR
        .get()
        .is_some_and(|p| here.iter().any(|h| host == format!("{h}:{p}")))
}

/// The address of a hub, or of the mirror the environment names instead.
pub fn endpoint(kind: OriginKind) -> String {
    let (var, default) = match kind {
        OriginKind::HuggingFace => ("HF_ENDPOINT", "https://huggingface.co"),
        OriginKind::ModelScope => ("MODELSCOPE_ENDPOINT", "https://modelscope.cn"),
        _ => ("PIRATEFACE_ENDPOINT", "https://pirateface.co"),
    };
    std::env::var(var)
        .ok()
        .filter(|s| !s.is_empty() && !is_own_door(s))
        .unwrap_or_else(|| default.to_string())
        .trim_end_matches('/')
        .to_string()
}

/// Escapes what may not stand in a path, but leaves its slashes.
pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~/".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Where a file of a fixed version is downloaded from.
pub fn file_url(kind: OriginKind, place: &str, version: &str, path: &str) -> Option<String> {
    let (base, path) = (endpoint(kind), escape(path));
    Some(match kind {
        OriginKind::HuggingFace => format!("{base}/{place}/resolve/{version}/{path}"),
        OriginKind::ModelScope => format!("{base}/models/{place}/resolve/{version}/{path}"),
        // the address the torrents name for clients that find no peers
        OriginKind::PirateFace => format!("{base}/api/ws/{place}/{version}/{path}"),
        OriginKind::Https => format!("{}/{path}", place.trim_end_matches('/')),
        OriginKind::Torrent => return None,
    })
}

/// Whom this machine believes and which servers it may be sent to. `sources.json` in the store.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// One of these is enough for a statement to count.
    pub trusted: Vec<PublicKey>,
    /// Without one of them, this many others must agree (0: never).
    pub strangers: usize,
    /// Servers other than the known hubs that others may send this machine to.
    pub hosts: Vec<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            trusted: Vec::new(),
            strangers: Confidence::default().strangers,
            hosts: Vec::new(),
        }
    }
}

impl Settings {
    pub fn load(store: &ObjectStore) -> Result<Settings> {
        match std::fs::read(store.root().join("sources.json")) {
            Ok(b) => Ok(serde_json::from_slice(&b)?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Settings::default()),
            Err(e) => Err(e.into()),
        }
    }

    pub fn save(&self, store: &ObjectStore) -> Result<()> {
        crate::fsutil::write_atomic(
            &store.tmp(),
            &store.root().join("sources.json"),
            &serde_json::to_vec_pretty(self)?,
            true,
        )?;
        Ok(())
    }

    pub fn confidence(&self) -> Confidence {
        Confidence {
            trusted: self.trusted.clone(),
            strangers: self.strangers,
        }
    }

    /// Whether files may be read from there. The known hubs always; any other server only when its owner's machine was named here,
    /// because an address in somebody's statement could point at anything, this network included.
    pub fn allows(&self, o: &Origin) -> bool {
        match o.kind {
            OriginKind::Https => {
                let host = o
                    .place
                    .strip_prefix("https://")
                    .and_then(|r| r.split('/').next())
                    .unwrap_or("");
                self.hosts.iter().any(|h| h.eq_ignore_ascii_case(host))
            }
            OriginKind::Torrent => false, // not readable piece by piece at an address
            _ => true,
        }
    }
}

/// The addresses of a package's files at `o`. `None` when the place has none to read from.
pub fn origin_seed(o: &Origin, m: &Manifest, cache: bool) -> Option<WebSeed> {
    let mut files = BTreeMap::new();
    for f in &m.files {
        let there = o.renamed.get(&f.path).unwrap_or(&f.path);
        files.insert(
            f.path.clone(),
            file_url(o.kind, &o.place, &o.version, there)?,
        );
    }
    Some(WebSeed {
        files,
        auth_env: token_env(o.kind),
        cache,
    })
}

impl ObjectStore {
    fn statements_path(&self, root: &ObjectId) -> std::path::PathBuf {
        self.root().join("statements").join(format!("{root}.json"))
    }

    /// Everything signed that this machine knows about a package.
    pub fn statements(&self, root: &ObjectId) -> Statements {
        std::fs::read(self.statements_path(root))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    /// Adds statements about `root`, leaving out what is invalid or about something else. Returns how many were new.
    pub fn add_statements(
        &self,
        root: &ObjectId,
        new: impl IntoIterator<Item = Signed>,
    ) -> Result<usize> {
        static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|p| p.into_inner());
        let mut all = self.statements(root);
        let mut n = 0;
        for s in new {
            if s.statement.subject == *root {
                n += usize::from(all.add(s).unwrap_or(false));
            }
        }
        if n > 0 {
            let path = self.statements_path(root);
            std::fs::create_dir_all(path.parent().expect("has a parent"))?;
            crate::fsutil::write_atomic(&self.tmp(), &path, &serde_json::to_vec(&all)?, true)?;
        }
        Ok(n)
    }

    /// Takes back a statement this machine made.
    pub fn retract(
        &self,
        root: &ObjectId,
        claim: &ws_core::origin::Claim,
        key: &PublicKey,
    ) -> Result<bool> {
        let mut all = self.statements(root);
        let had = all.retract(claim, key);
        if had {
            crate::fsutil::write_atomic(
                &self.tmp(),
                &self.statements_path(root),
                &serde_json::to_vec(&all)?,
                true,
            )?;
        }
        Ok(had)
    }

    pub(crate) fn remove_statements(&self, root: &ObjectId) {
        let _ = std::fs::remove_file(self.statements_path(root));
    }

    /// The places that have this package, best first, with whether each may be believed.
    pub fn origins(&self, root: &ObjectId) -> Result<Vec<Known>> {
        Ok(self
            .statements(root)
            .origins(&Settings::load(self)?.confidence()))
    }
}
