//! Pirate Face: torrents of open models at a fixed commit, and which of them need another copy.

use serde::Deserialize;
use ws_core::Result;
use ws_core::origin::OriginKind;
use ws_store::places::{endpoint, escape, token_env};
use ws_store::web::WebClient;

use crate::metainfo::Metainfo;
use crate::{Listing, RemoteFile, err};

const MAX_ANSWER: u64 = 64 << 20;

pub struct PirateFace {
    base: String,
    client: WebClient,
    /// Conditions of a licence its user has read and accepts.
    accept_terms: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Answer {
    repo_id: Option<String>,
    revision: Option<String>,
    #[serde(default)]
    files: Vec<AnswerFile>,
    #[serde(default)]
    seeders: u32,
    #[serde(default)]
    leechers: u32,
    hf: Option<bool>,
    infohash: Option<String>,
    #[serde(default)]
    access_disabled: bool,
    access_disabled_reason: Option<String>,
    terms: Option<serde_json::Value>,
    error: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct AnswerFile {
    path: String,
    sha256: Option<String>,
}

/// What Pirate Face says about one repository.
#[derive(Clone, Debug)]
pub struct Entry {
    pub repo: String,
    pub commit: String,
    pub files: Vec<RemoteFile>,
    pub seeders: u32,
    pub leechers: u32,
    /// Whether it is still at Hugging Face, as far as they know.
    pub at_hugging_face: Option<bool>,
    pub torrent: Metainfo,
}

impl Entry {
    pub fn listing(&self) -> Listing {
        Listing {
            kind: OriginKind::PirateFace,
            place: self.repo.clone(),
            version: self.commit.clone(),
            files: self.files.clone(),
            license: None,
            gated: false,
            made_from: vec![],
            infohash: Some(self.torrent.infohash.clone()),
        }
    }
}

/// One model of the plan the site makes for a seeder.
#[derive(Clone, Debug, Deserialize)]
pub struct Wanted {
    pub repo_id: String,
    pub infohash: String,
    #[serde(default)]
    pub selected_bytes: u64,
    #[serde(default)]
    pub min_seeders: u32,
    #[serde(default)]
    pub leechers: u32,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub files: Vec<WantedFile>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct WantedFile {
    pub path: String,
    #[serde(default)]
    pub file_root: String,
    pub size_bytes: u64,
    #[serde(default)]
    pub seeders: u32,
}

#[derive(Debug, Deserialize)]
struct Plan {
    #[serde(default)]
    models: Vec<Wanted>,
}

impl Default for PirateFace {
    fn default() -> Self {
        Self::new()
    }
}

impl PirateFace {
    /// The account key, needed only where a licence must be accepted first, is read from `PIRATEFACE_KEY`.
    pub fn new() -> PirateFace {
        PirateFace {
            base: endpoint(OriginKind::PirateFace),
            client: WebClient::new(token_env(OriginKind::PirateFace)),
            accept_terms: None,
        }
    }

    pub fn accepting(mut self, terms: Option<String>) -> PirateFace {
        self.accept_terms = terms;
        self
    }

    /// The listing and torrent of a repository. `part` takes the torrent as it is when the listing names files it does not carry.
    pub fn torrent(&self, repo: &str, commit: Option<&str>, part: bool) -> Result<Entry> {
        let mut url = format!("{}/api/torrents?repo={}", self.base, escape(repo));
        if let Some(t) = &self.accept_terms {
            url.push_str(&format!("&accept_terms={}", escape(t)));
        }
        let (body, _) = self.client.get_all(&url, MAX_ANSWER).map_err(|e| {
            if e.to_string().contains("HTTP 404") {
                err(format!("{repo} is not listed at Pirate Face"))
            } else {
                e
            }
        })?;
        let a: Answer = serde_json::from_slice(&body)?;
        if a.access_disabled {
            let why = a.access_disabled_reason.unwrap_or_default();
            return Err(err(format!(
                "Pirate Face has disabled access to {repo} {why}"
            )));
        }
        let Some(infohash) = a.infohash.filter(|h| h.len() == 40) else {
            let id = a
                .terms
                .as_ref()
                .and_then(|t| t["id"].as_str())
                .unwrap_or("ID");
            let what = a
                .error
                .unwrap_or_else(|| "its licence must be accepted first".into());
            return Err(err(format!(
                "{repo} at Pirate Face: {what}. Read the terms at {}/{repo}; then set PIRATEFACE_KEY and add --accept-terms {id}",
                self.base
            )));
        };
        let have = a
            .revision
            .ok_or_else(|| err(format!("{repo}: the listing names no commit")))?;
        if let Some(want) = commit
            && !have.starts_with(want)
        {
            return Err(err(format!(
                "Pirate Face has {repo} at commit {have}, not {want}"
            )));
        }
        let torrent = self.torrent_file(&infohash)?;
        let mut files = Vec::new();
        for f in a.files {
            match torrent.file(&f.path) {
                Some(t) => files.push(RemoteFile {
                    path: f.path,
                    size: Some(t.size),
                    sha256: f.sha256,
                    git_sha1: None,
                }),
                None if part => {}
                None => {
                    return Err(err(format!(
                        "{repo}: its torrent does not carry {}",
                        f.path
                    )));
                }
            }
        }
        Ok(Entry {
            repo: a.repo_id.unwrap_or_else(|| repo.to_string()),
            commit: have,
            files,
            seeders: a.seeders,
            leechers: a.leechers,
            at_hugging_face: a.hf,
            torrent,
        })
    }

    /// The torrent file with this info hash. What the site sends must have it.
    pub fn torrent_file(&self, infohash: &str) -> Result<Metainfo> {
        let url = format!("{}/api/torrents/{infohash}.torrent", self.base);
        let m = Metainfo::parse(&self.client.get_all(&url, MAX_ANSWER)?.0)?;
        if !m.infohash.eq_ignore_ascii_case(infohash) {
            return Err(err(format!(
                "asked for torrent {infohash}, got {}",
                m.infohash
            )));
        }
        Ok(m)
    }

    /// What the site would have a seeder with `budget` bytes hold, given the files (by v2 hash) it holds already.
    pub fn plan(&self, budget: u64, holding: &[String]) -> Result<Vec<Wanted>> {
        let body = serde_json::json!({"budget_bytes": budget, "holding": holding});
        let url = format!("{}/api/smart-seed/plan", self.base);
        let p: Plan =
            serde_json::from_slice(&self.client.post_json(&url, &body.to_string(), MAX_ANSWER)?)?;
        Ok(p.models)
    }

    /// Listed repositories that hold files with these SHA-256 hashes: (hash, repository). Files under 1 MiB are not indexed there.
    pub fn by_sha256(&self, hashes: &[String]) -> Result<Vec<(String, String)>> {
        let mut out = Vec::new();
        let url = format!("{}/api/files/by-sha256", self.base);
        for part in hashes.chunks(100) {
            let body = serde_json::json!({ "hashes": part }).to_string();
            let v: serde_json::Value =
                serde_json::from_slice(&self.client.post_json(&url, &body, MAX_ANSWER)?)?;
            collect_matches(&v, &mut out);
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// Asks the site to take a model in before it disappears.
    pub fn request_rescue(&self, repo: &str) -> Result<String> {
        let body = serde_json::json!({ "repoId": repo }).to_string();
        let b = self
            .client
            .post_json(&format!("{}/api/rescue", self.base), &body, 1 << 20)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
}

fn collect_matches(v: &serde_json::Value, out: &mut Vec<(String, String)>) {
    match v {
        serde_json::Value::Array(a) => a.iter().for_each(|x| collect_matches(x, out)),
        serde_json::Value::Object(o) => {
            let text = |k: &str| o.get(k).and_then(|x| x.as_str());
            if let (Some(h), Some(r)) = (
                text("sha256"),
                text("repoId").or(text("repo_id")).or(text("repo")),
            ) {
                out.push((h.to_ascii_lowercase(), r.to_string()));
            }
            o.values().for_each(|x| collect_matches(x, out));
        }
        _ => {}
    }
}
