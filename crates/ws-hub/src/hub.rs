//! Hugging Face and ModelScope: what a repository holds at a fixed commit.

use serde::Deserialize;
use ws_core::Result;
use ws_core::origin::OriginKind;
use ws_store::places::{endpoint, escape, token_env};
use ws_store::web::WebClient;

use crate::{Listing, RemoteFile, err};

const MAX_ANSWER: u64 = 64 << 20;

pub struct Hub {
    kind: OriginKind,
    endpoint: String,
    client: WebClient,
}

#[derive(Deserialize)]
struct HfModel {
    sha: Option<String>,
    #[serde(default)]
    gated: serde_json::Value,
    #[serde(default, rename = "cardData")]
    card: serde_json::Value,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    siblings: Vec<HfFile>,
}

#[derive(Deserialize)]
struct HfFile {
    rfilename: String,
    size: Option<u64>,
    #[serde(rename = "blobId")]
    blob: Option<String>,
    lfs: Option<HfLfs>,
}

#[derive(Deserialize)]
struct HfLfs {
    sha256: Option<String>,
    size: Option<u64>,
}

/// A name in a repository's own words, as far as it says how the weights were changed.
fn modification(repo: &str, tags: &[String]) -> Option<&'static str> {
    let text = format!("{repo} {}", tags.join(" ")).to_ascii_lowercase();
    for (word, how) in [
        ("abliterat", "abliterated"),
        ("heretic", "abliterated"),
        ("derestrict", "abliterated"),
        ("uncensor", "uncensored"),
    ] {
        if text.contains(word) {
            return Some(how);
        }
    }
    None
}

fn strings(v: &serde_json::Value) -> Vec<String> {
    match v {
        serde_json::Value::String(s) => vec![s.clone()],
        serde_json::Value::Array(a) => a
            .iter()
            .filter_map(|x| x.as_str())
            .map(str::to_string)
            .collect(),
        _ => vec![],
    }
}

impl Hub {
    /// Hugging Face, or the mirror `HF_ENDPOINT` names. A token is taken from `HF_TOKEN` for models that need one.
    pub fn hugging_face() -> Hub {
        Hub {
            kind: OriginKind::HuggingFace,
            endpoint: endpoint(OriginKind::HuggingFace),
            client: WebClient::new(token_env(OriginKind::HuggingFace)),
        }
    }

    pub fn model_scope() -> Hub {
        Hub {
            kind: OriginKind::ModelScope,
            endpoint: endpoint(OriginKind::ModelScope),
            client: WebClient::new(token_env(OriginKind::ModelScope)),
        }
    }

    pub fn listing(&self, repo: &str, version: Option<&str>) -> Result<Listing> {
        match self.kind {
            OriginKind::ModelScope => self.model_scope_listing(repo, version.unwrap_or("master")),
            _ => self.hugging_face_listing(repo, version.unwrap_or("main")),
        }
    }

    fn hugging_face_listing(&self, repo: &str, rev: &str) -> Result<Listing> {
        let url = format!(
            "{}/api/models/{repo}/revision/{}?blobs=true",
            self.endpoint,
            escape(rev)
        );
        let (body, _) = self.client.get_all(&url, MAX_ANSWER)?;
        let m: HfModel = serde_json::from_slice(&body)?;
        let commit = m
            .sha
            .ok_or_else(|| err(format!("{repo}: the answer names no commit")))?;
        let mut license = strings(&m.card["license"]).into_iter().next();
        // "other" says nothing; the name beside it does
        if license.as_deref() == Some("other")
            && let Some(name) = m.card["license_name"].as_str()
        {
            license = Some(name.to_string());
        }
        let how_of = |base: &str| {
            let tag = m.tags.iter().find_map(|t| {
                let (how, b) = t.strip_prefix("base_model:")?.split_once(':')?;
                (b == base).then(|| how.to_string())
            });
            let changed = modification(repo, &m.tags).filter(|_| modification(base, &[]).is_none());
            match (tag, changed) {
                (Some(t), Some(c)) => format!("{t}, {c}"),
                (Some(t), None) => t,
                (None, Some(c)) => c.to_string(),
                (None, None) => "derived".to_string(),
            }
        };
        Ok(Listing {
            kind: self.kind,
            place: repo.to_string(),
            version: commit,
            files: m
                .siblings
                .into_iter()
                .map(|f| {
                    let lfs = f.lfs.as_ref();
                    RemoteFile {
                        size: lfs.and_then(|l| l.size).or(f.size),
                        sha256: lfs.and_then(|l| l.sha256.clone()),
                        // for a large file this would be the hash of the pointer, not of the file
                        git_sha1: f.blob.filter(|_| f.lfs.is_none()),
                        path: f.rfilename,
                    }
                })
                .collect(),
            license,
            gated: !matches!(
                m.gated,
                serde_json::Value::Null | serde_json::Value::Bool(false)
            ),
            made_from: strings(&m.card["base_model"])
                .into_iter()
                .map(|b| (b.clone(), how_of(&b)))
                .collect(),
            infohash: None,
        })
    }

    fn model_scope_listing(&self, repo: &str, rev: &str) -> Result<Listing> {
        let api = format!("{}/api/v1/models/{repo}", self.endpoint);
        let get = |url: &str| -> Result<serde_json::Value> {
            Ok(serde_json::from_slice(
                &self.client.get_all(url, MAX_ANSWER)?.0,
            )?)
        };
        let version = if rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit()) {
            rev.to_string()
        } else {
            let known = get(&format!("{api}/revisions"))?;
            let map = &known["Data"]["RevisionMap"];
            ["Branches", "Tags"]
                .iter()
                .filter_map(|k| map[k].as_array())
                .flatten()
                .find(|b| b["Revision"] == rev)
                .and_then(|b| b["Sha"].as_str())
                .ok_or_else(|| err(format!("{repo} has no revision '{rev}' at ModelScope")))?
                .to_string()
        };
        let url = format!("{api}/repo/files?Revision={version}&Recursive=true");
        let v = get(&url)?;
        let files = v["Data"]["Files"]
            .as_array()
            .ok_or_else(|| err(format!("{repo}: unexpected answer from ModelScope")))?;
        let about = get(&api).unwrap_or_default();
        let license = about["Data"]["License"].as_str().filter(|s| !s.is_empty());
        let text = |f: &serde_json::Value, k: &str| {
            f[k].as_str().filter(|s| !s.is_empty()).map(str::to_string)
        };
        Ok(Listing {
            kind: self.kind,
            place: repo.to_string(),
            version,
            files: files
                .iter()
                .filter(|f| f["Type"] == "blob")
                .filter_map(|f| {
                    Some(RemoteFile {
                        path: text(f, "Path")?,
                        size: f["Size"].as_u64(),
                        sha256: text(f, "Sha256"),
                        git_sha1: None,
                    })
                })
                .collect(),
            license: license.map(|l| l.trim().to_ascii_lowercase()),
            gated: false,
            made_from: vec![],
            infohash: None,
        })
    }
}
