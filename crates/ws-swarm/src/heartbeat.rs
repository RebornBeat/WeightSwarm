//! Files that stay where their owner has them.
//!
//! Whoever registers a file keeps it: nothing is copied, the network is told what it is, and it is read from its place when others
//! ask. For that to be honest the owner's node looks at the files again and again. The moment one is gone or changed, it stops
//! offering it; when it is back, it is offered again. A changed one becomes a version of its own, and that one stays private: its owner
//! agreed to pass on what the file was, not what it has become.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use ws_core::builder::{FileSource, ImportOptions, NullSink, import_sources, local_file};
use ws_core::origin::{Claim, OriginKind, Signed, Statement, place_id, sha256_id};
use ws_core::signing::Envelope;
use ws_core::{Error, Keypair, ObjectId, Result};
use ws_net::dht::now_unix;
use ws_store::object_store::Alias;
use ws_store::{LinkFile, LinkIndex, LinkRecord, ObjectStore};

use crate::swarm::Swarm;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state", content = "detail")]
pub enum FileState {
    /// Every file is where it was, unchanged as far as size, time and the parts looked at tell.
    Here,
    /// A file is not there; its disk may be unplugged.
    Away(String),
    /// A file has other content now.
    Changed(String),
}

/// What the last look at a registered model found. Kept in `heartbeat.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Beat {
    pub name: String,
    pub checked_unix: u64,
    #[serde(flatten)]
    pub state: FileState,
    /// Parts compared with their ids since it was registered.
    pub parts_checked: u64,
}

pub type Beats = BTreeMap<ObjectId, Beat>;

pub fn load_beats(store: &ObjectStore) -> Beats {
    std::fs::read(store.root().join("heartbeat.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

fn save_beats(store: &ObjectStore, b: &Beats) -> Result<()> {
    let tmp = store.root().join("tmp").join("heartbeat.json");
    std::fs::write(&tmp, serde_json::to_vec_pretty(b)?)?;
    std::fs::rename(tmp, store.root().join("heartbeat.json"))?;
    Ok(())
}

/// Registers files under the given names, without copying them. Returns the package and its description.
pub fn register(
    store: &ObjectStore,
    files: Vec<(String, std::path::PathBuf)>,
    opts: &ImportOptions,
    sink: &mut dyn ws_core::builder::ChunkSink,
) -> Result<(ObjectId, ws_core::Manifest)> {
    if files.is_empty() {
        return Err(Error::Store("no files to register".into()));
    }
    let sources: Vec<(String, Box<dyn FileSource>)> = files
        .into_iter()
        .map(|(rel, abs)| (rel, local_file(abs)))
        .collect();
    let r = import_sources(&sources, opts, sink)?;
    let root = store.save_envelope(&Envelope::unsigned(r.manifest.clone()))?;
    store.save_link(&LinkRecord {
        manifest: root,
        base: std::path::PathBuf::new(),
        files: r
            .files
            .iter()
            .map(|f| LinkFile {
                path: f.rel.clone(),
                size: f.size,
                mtime_ns: f.mtime_ns,
                at: Some(f.abs.clone()),
            })
            .collect(),
    })?;
    Ok((root, r.manifest))
}

/// Parts read and compared at every look.
const PARTS: usize = 8;

/// Looks at one registered model. A file whose time changed is read completely; if its content is the same, the record is brought up
/// to date.
fn look(store: &ObjectStore, rec: &mut LinkRecord, turn: u64) -> Result<(FileState, u64)> {
    let m = store.load_envelope(&rec.manifest)?.manifest;
    let mut updated = false;
    let paths: Vec<std::path::PathBuf> = rec.files.iter().map(|f| rec.path_of(f)).collect();
    for (f, path) in rec.files.iter_mut().zip(&paths) {
        let Ok(meta) = std::fs::metadata(path) else {
            return Ok((FileState::Away(f.path.clone()), 0));
        };
        let time = ws_core::builder::mtime_ns(&meta);
        if meta.len() == f.size && (f.mtime_ns.is_none() || time == f.mtime_ns) {
            continue;
        }
        let want = m.files.iter().find(|e| e.path == f.path).map(|e| e.blake3);
        let same = meta.len() == f.size && {
            let mut h = blake3::Hasher::new();
            std::io::copy(&mut std::fs::File::open(path)?, &mut h)?;
            Some(ObjectId::from(h.finalize())) == want
        };
        if !same {
            return Ok((FileState::Changed(f.path.clone()), 0));
        }
        f.mtime_ns = time;
        updated = true;
    }
    if updated {
        store.save_link(rec)?;
    }
    let index = LinkIndex::new();
    index.add(&m, rec);
    let ids: Vec<ObjectId> = m.chunk_ids().map(|c| c.id).collect();
    let mut n = 0;
    for i in 0..PARTS.min(ids.len()) {
        // walks through the whole model in the course of time
        let id = ids[(turn as usize * PARTS + i) % ids.len()];
        if index.read(&id)?.is_none_or(|d| ObjectId::of(&d) != id) {
            return Ok((
                FileState::Changed("a part no longer has its content".into()),
                n,
            ));
        }
        n += 1;
    }
    Ok((FileState::Here, n))
}

/// Another package that is, or is said to be, the same model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Version {
    pub root: ObjectId,
    /// Commit or revision, and where it is known from.
    pub version: String,
    pub said_by: usize,
    pub label: String,
    /// Said to be the very same version as this one, and yet different.
    pub conflict: bool,
}

type Files = BTreeMap<String, String>;

fn is_weights(p: &str) -> bool {
    [".safetensors", ".gguf", ".bin", ".pt", ".pth"]
        .iter()
        .any(|e| p.ends_with(e))
}

/// How two packages differ, by the hashes of their files.
pub fn difference(mine: &Files, theirs: &Files) -> String {
    let hashes = |f: &Files, w: bool| -> BTreeSet<String> {
        f.iter()
            .filter(|(p, _)| is_weights(p) == w)
            .map(|(_, h)| h.to_ascii_lowercase())
            .collect()
    };
    let (a, b) = (hashes(mine, true), hashes(theirs, true));
    let both = a.intersection(&b).count();
    if both > 0 && both == a.len() && both == b.len() {
        let other: Vec<&str> = mine
            .iter()
            .filter(|(p, h)| {
                !is_weights(p) && theirs.get(*p).is_none_or(|t| !t.eq_ignore_ascii_case(h))
            })
            .map(|(p, _)| p.as_str())
            .chain(
                theirs
                    .keys()
                    .filter(|p| !is_weights(p) && !mine.contains_key(*p))
                    .map(String::as_str),
            )
            .collect();
        return if other.is_empty() {
            "the same files".into()
        } else {
            format!("the same weights; other {}", other.join(", "))
        };
    }
    if both > 0 {
        return format!("{both} of {} weight files the same", b.len());
    }
    "other weights".into()
}

impl Swarm {
    /// Looks at every registered model once and brings what the network is told in line with it. Changed files are registered anew as a
    /// version of their own, under the same name, for this machine only.
    pub async fn heartbeat_once(&self, key: &Keypair) -> Result<Beats> {
        let mut beats = load_beats(&self.store);
        let links = self.store.load_links()?;
        beats.retain(|r, _| links.iter().any(|l| l.manifest == *r));
        for mut rec in links {
            let root = rec.manifest;
            let Ok(env) = self.store.load_envelope(&root) else {
                continue;
            };
            let before = beats.get(&root).cloned();
            let turn = before
                .as_ref()
                .map_or(0, |b| b.parts_checked / PARTS as u64);
            let store = self.store.clone();
            let (state, n, rec) = tokio::task::spawn_blocking(move || {
                look(&store, &mut rec, turn).map(|(s, n)| (s, n, rec))
            })
            .await
            .map_err(|e| Error::Store(e.to_string()))??;
            let beat = Beat {
                name: env.manifest.name.clone(),
                checked_unix: now_unix(),
                state: state.clone(),
                parts_checked: before.as_ref().map_or(0, |b| b.parts_checked) + n,
            };
            beats.insert(root, beat);
            let was_here = before.is_none_or(|b| b.state == FileState::Here);
            match &state {
                FileState::Here if !was_here => {
                    tracing::info!(model = env.manifest.name, "registered files are back");
                    self.service.reload_local()?;
                    self.announce_model(&root).await?;
                }
                FileState::Here => {}
                FileState::Away(f) if was_here => {
                    tracing::warn!(
                        model = env.manifest.name,
                        file = f,
                        "registered file is away: not offered until it is back"
                    );
                    self.withdraw_model(&root, &env.manifest).await;
                }
                FileState::Away(_) => {}
                FileState::Changed(f) => {
                    tracing::warn!(
                        model = env.manifest.name,
                        file = f,
                        "registered file has changed: it is another version now, private until it is registered again by hand"
                    );
                    self.withdraw_model(&root, &env.manifest).await;
                    let new = self.register_again(&rec, &env.manifest, key).await?;
                    beats.remove(&root);
                    let beat = Beat {
                        name: env.manifest.name.clone(),
                        checked_unix: now_unix(),
                        state: FileState::Here,
                        parts_checked: 0,
                    };
                    beats.insert(new, beat);
                    self.service.reload_local()?;
                    if new == root {
                        self.announce_model(&new).await?;
                    }
                }
            }
        }
        save_beats(&self.store, &beats)?;
        Ok(beats)
    }

    /// Takes back the announcement of a model's parts, except those that are here in another way.
    async fn withdraw_model(&self, root: &ObjectId, m: &ws_core::Manifest) {
        let _ = self.service.reload_local();
        let here = self.service.local();
        let gone: Vec<ObjectId> = m
            .unique_chunk_ids()
            .into_iter()
            .filter(|id| !here.iter().any(|s| s.contains(id)))
            .collect();
        self.withdraw(&[*root]).await;
        self.withdraw(&gone).await;
    }

    async fn register_again(
        &self,
        rec: &LinkRecord,
        was: &ws_core::Manifest,
        key: &Keypair,
    ) -> Result<ObjectId> {
        let old = rec.manifest;
        let files: Vec<_> = rec
            .files
            .iter()
            .map(|f| (f.path.clone(), rec.path_of(f)))
            .collect();
        let opts = ImportOptions {
            name: was.name.clone(),
            revision: format!("changed-{}", now_unix()),
            license: was.license.clone(),
            source: None,
            created_unix: now_unix(),
            base: None,
        };
        let store = self.store.clone();
        let (new, _) =
            tokio::task::spawn_blocking(move || register(&store, files, &opts, &mut NullSink))
                .await
                .map_err(|e| Error::Store(e.to_string()))??;
        if new == old {
            return Ok(new); // the time changed back and forth, nothing else
        }
        self.store.set_private(&new, true)?;
        self.store.remove_link(&old)?;
        let claims = [Claim::MadeFrom {
            base: old,
            how: "changed on its owner's computer".into(),
        }];
        for claim in claims {
            let s = Signed::new(
                Statement {
                    subject: new,
                    claim,
                },
                key,
            )?;
            self.store.add_statements(&new, [s])?;
        }
        Ok(new)
    }

    /// Repeats [`Self::heartbeat_once`] until the task is dropped.
    pub fn start_heartbeat(
        self: &std::sync::Arc<Self>,
        key: Keypair,
        every: std::time::Duration,
    ) -> tokio::task::JoinHandle<()> {
        let this = self.clone();
        tokio::spawn(async move {
            loop {
                if let Err(e) = this.heartbeat_once(&key).await {
                    tracing::warn!("heartbeat: {e}");
                }
                tokio::time::sleep(every).await;
            }
        })
    }

    /// Compares a stored model with what others in the network have of it: the same version elsewhere, other versions from the same
    /// place, and packages that hold one of its files.
    pub async fn versions(&self, root: &ObjectId) -> Result<Vec<Version>> {
        let own = self.store.statements(root);
        let c = ws_store::places::Settings::load(&self.store)?.confidence();
        let mut mine = Files::new();
        let mut places: Vec<(OriginKind, String, String)> = Vec::new();
        for s in own.all() {
            match &s.statement.claim {
                Claim::At(o) => {
                    mine.extend(o.sha256.clone());
                    places.push((o.kind, o.place.to_ascii_lowercase(), o.version.clone()));
                }
                Claim::Files { sha256 } => mine.extend(sha256.clone()),
                _ => {}
            }
        }
        let mut keys: BTreeSet<ObjectId> = places
            .iter()
            .map(|(k, p, _)| place_id(*k, p, "*"))
            .collect();
        keys.extend(
            mine.iter()
                .filter(|(p, _)| is_weights(p))
                .take(4)
                .map(|(_, h)| sha256_id(h)),
        );
        let mut found: BTreeMap<ObjectId, (String, usize, Files, bool)> = BTreeMap::new();
        for k in keys {
            for s in self.find_statements(&k).await.all() {
                let (version, files, same_version) = match &s.statement.claim {
                    Claim::At(o) => {
                        let v = (o.kind, o.place.to_ascii_lowercase(), o.version.clone());
                        (o.show(), &o.sha256, places.contains(&v))
                    }
                    Claim::Files { sha256 } => ("somebody's own files".to_string(), sha256, false),
                    _ => continue,
                };
                let n = s.signers().unwrap_or_default().len();
                let e = found.entry(s.statement.subject).or_default();
                if n >= e.1 {
                    (e.0, e.1, e.2) = (version, n, files.clone());
                }
                // one stranger's word is no reason to doubt what is here
                e.3 |= same_version && c.accepts(&s.signers().unwrap_or_default());
            }
        }
        let mut out: Vec<Version> = found
            .into_iter()
            .map(|(r, (version, said_by, files, same))| {
                let shared = files
                    .iter()
                    .filter_map(|(p, h)| mine.get(p).map(|m| m.eq_ignore_ascii_case(h)));
                let clash = shared.clone().any(|same| !same);
                Version {
                    label: if r == *root {
                        "this package".into()
                    } else {
                        difference(&mine, &files)
                    },
                    conflict: r != *root && same && clash,
                    root: r,
                    version,
                    said_by,
                }
            })
            .collect();
        out.sort_by_key(|v| (v.root != *root, std::cmp::Reverse(v.said_by)));
        Ok(out)
    }

    /// Adds the other names of a package that others use, so that it is found under them here too.
    pub fn learn_names(&self, root: &ObjectId) -> Result<()> {
        let c = ws_store::places::Settings::load(&self.store)?.confidence();
        let own = self.store.load_envelope(root)?.manifest;
        for s in self.store.statements(root).all() {
            if let Claim::Named { name, revision, .. } = &s.statement.claim
                && *name != own.name
                && c.accepts(&s.signers()?)
            {
                self.store.add_name(
                    root,
                    Alias {
                        name: name.clone(),
                        revision: revision.clone(),
                    },
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differences_are_named() {
        let f = |l: &[(&str, &str)]| -> Files {
            l.iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect()
        };
        let a = f(&[
            ("m.safetensors", "aa"),
            ("README.md", "01"),
            ("config.json", "02"),
        ]);
        assert_eq!(difference(&a, &a), "the same files");
        let b = f(&[
            ("other-name.safetensors", "AA"),
            ("README.md", "09"),
            ("config.json", "02"),
        ]);
        assert_eq!(difference(&a, &b), "the same weights; other README.md");
        let c = f(&[("m.safetensors", "aa"), ("n.safetensors", "bb")]);
        assert_eq!(difference(&a, &c), "1 of 2 weight files the same");
        assert_eq!(
            difference(&a, &f(&[("m.safetensors", "ff")])),
            "other weights"
        );
    }
}
