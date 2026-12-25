//! `import-url`: register a model that lives behind HTTPS without keeping a copy.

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
    let _mark = a.copy.then(|| store.importing()).transpose()?;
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
