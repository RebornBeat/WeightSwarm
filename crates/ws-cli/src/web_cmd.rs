//! `import-url` / `import-hf`: register a model that lives behind HTTPS without keeping a copy.

use std::collections::BTreeMap;
use ws_core::builder::{FileSource, ImportOptions, NullSink, import_sources};
use ws_core::signing::Envelope;
use ws_core::{Error, ObjectId, Result};
use ws_store::web::{WebClient, WebFile, WebSeed, save_seed};
use ws_store::{ObjectStore, StoreSink};

fn err(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

/// `name=url` or a bare URL (the last path segment names the file).
pub fn parse_file_arg(a: &str) -> Result<(String, String)> {
    let (name, url) = match a.split_once('=') {
        Some((n, u)) if u.starts_with("http") => (n.to_string(), u.to_string()),
        _ => (
            a.rsplit('/')
                .next()
                .unwrap_or("")
                .split('?')
                .next()
                .unwrap_or("")
                .to_string(),
            a.to_string(),
        ),
    };
    if name.is_empty() || !(url.starts_with("https://") || url.starts_with("http://")) {
        return Err(err(format!("'{a}' is not NAME=URL or an http(s) URL")));
    }
    Ok((name, url))
}

pub struct WebImport {
    pub files: Vec<(String, String)>,
    pub name: String,
    pub revision: String,
    pub license: Option<String>,
    pub token_env: Option<String>,
    /// Keep imported chunks on disk as they are read (otherwise only the manifest and the seed are stored).
    pub copy: bool,
    pub created_unix: u64,
}

pub struct Imported {
    pub root: ObjectId,
    pub manifest: ws_core::manifest::Manifest,
}

pub fn import(store: &ObjectStore, a: WebImport) -> Result<Imported> {
    let client = WebClient::new(a.token_env.clone());
    let mut sources: Vec<(String, Box<dyn FileSource>)> = Vec::new();
    for (name, url) in &a.files {
        sources.push((name.clone(), Box::new(WebFile::open(client.clone(), url)?)));
    }
    let origin = a.files.first().map(|f| f.1.clone());
    let opts = ImportOptions {
        name: a.name,
        revision: a.revision,
        license: a.license,
        source: origin,
        created_unix: a.created_unix,
        base: None,
    };
    let result = if a.copy {
        import_sources(&sources, &opts, &mut StoreSink(store))?
    } else {
        import_sources(&sources, &opts, &mut NullSink)?
    };
    let root = store.save_envelope(&Envelope::unsigned(result.manifest.clone()))?;
    let seed = WebSeed {
        files: a.files.into_iter().collect::<BTreeMap<_, _>>(),
        auth_env: a.token_env,
        cache: a.copy,
    };
    save_seed(store, &root, &seed)?;
    if a.copy {
        store.pin(&root)?;
    }
    Ok(Imported {
        root,
        manifest: result.manifest,
    })
}

/// The files of a Hugging Face repository matching `include` (suffix `*.ext`, exact name, or `*` for all).
pub fn hf_files(
    repo: &str,
    revision: &str,
    include: &[String],
    token_env: Option<&str>,
) -> Result<Vec<(String, String)>> {
    let token = token_env
        .and_then(|v| std::env::var(v).ok())
        .filter(|t| !t.is_empty());
    let url = format!("https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=1");
    let mut req = ureq::get(&url).timeout(std::time::Duration::from_secs(60));
    if let Some(t) = &token {
        req = req.set("Authorization", &format!("Bearer {t}"));
    }
    let body: serde_json::Value = req
        .call()
        .map_err(|e| err(format!("listing {repo}: {e}")))?
        .into_string()
        .map_err(err)
        .and_then(|t| serde_json::from_str(&t).map_err(err))?;
    let matches = |path: &str| {
        include.is_empty()
            || include.iter().any(|p| {
                p == "*" || p == path || p.strip_prefix('*').is_some_and(|suf| path.ends_with(suf))
            })
    };
    let mut out: Vec<(String, String)> = body
        .as_array()
        .ok_or_else(|| err(format!("unexpected answer listing {repo}")))?
        .iter()
        .filter(|f| f.get("type").and_then(|t| t.as_str()) == Some("file"))
        .filter_map(|f| f.get("path").and_then(|p| p.as_str()))
        .filter(|p| matches(p))
        .map(|p| {
            (
                p.to_string(),
                format!("https://huggingface.co/{repo}/resolve/{revision}/{p}"),
            )
        })
        .collect();
    out.sort();
    if out.is_empty() {
        return Err(err(format!("no files of {repo} match {include:?}")));
    }
    Ok(out)
}
