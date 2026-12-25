//! Models other programs on this computer already have, and giving models to those programs, with one copy on disk for all.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use ws_core::origin::OriginKind;
use ws_core::{Error, ObjectId, Result};
use ws_store::{LinkFile, LinkIndex, LinkRecord, ObjectStore, PackageReader};

fn err(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

/// A model as another program keeps it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppModel {
    pub app: &'static str,
    pub name: String,
    pub revision: String,
    /// Name in the package → the file.
    pub files: Vec<(String, PathBuf)>,
    /// Where the program got it, with the commit if it keeps that.
    pub place: Option<(OriginKind, String, Option<String>)>,
    pub license: Option<String>,
}

impl AppModel {
    pub fn bytes(&self) -> u64 {
        self.files
            .iter()
            .filter_map(|f| std::fs::metadata(&f.1).ok())
            .map(|m| m.len())
            .sum()
    }
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_default()
}

fn var(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// The names `--app` and `use --in` take, with the folders looked in.
pub fn folders(app: &str) -> Vec<PathBuf> {
    let h = home();
    let list = match app {
        "ollama" => vec![
            var("OLLAMA_MODELS"),
            Some(h.join(".ollama/models")),
            Some("/usr/share/ollama/.ollama/models".into()),
            Some("/var/lib/ollama/models".into()),
        ],
        "huggingface" => vec![
            var("HF_HUB_CACHE"),
            var("HF_HOME").map(|p| p.join("hub")),
            Some(h.join(".cache/huggingface/hub")),
        ],
        "lmstudio" => vec![
            Some(h.join(".lmstudio/models")),
            Some(h.join(".cache/lm-studio/models")),
        ],
        "llama.cpp" => vec![
            var("LLAMA_CACHE"),
            Some(h.join(".cache/llama.cpp")),
            Some(h.join("Library/Caches/llama.cpp")),
        ],
        "gpt4all" => vec![
            Some(h.join(".local/share/nomic.ai/GPT4All")),
            Some(h.join("Library/Application Support/nomic.ai/GPT4All")),
            var("LOCALAPPDATA").map(|p| p.join("nomic.ai/GPT4All")),
        ],
        "jan" => vec![
            Some(h.join(".local/share/Jan/data/llamacpp/models")),
            Some(h.join("Library/Application Support/Jan/data/llamacpp/models")),
            var("APPDATA").map(|p| p.join("Jan/data/llamacpp/models")),
            Some(h.join("jan/models")),
        ],
        _ => vec![],
    };
    let mut out: Vec<PathBuf> = Vec::new();
    for p in list.into_iter().flatten() {
        if p.is_dir() && !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

pub const APPS: [&str; 6] = [
    "ollama",
    "huggingface",
    "lmstudio",
    "llama.cpp",
    "gpt4all",
    "jan",
];

/// Everything found, one entry per model.
pub fn scan(apps: &[&str]) -> Vec<AppModel> {
    let mut out = Vec::new();
    for app in apps {
        for dir in folders(app) {
            match *app {
                "ollama" => ollama(&dir, &mut out),
                "huggingface" => hugging_face(&dir, &mut out),
                "lmstudio" => lm_studio(&dir, &mut out),
                "jan" => loose_ggufs("jan", &dir, 3, &mut out),
                "llama.cpp" => loose_ggufs("llama.cpp", &dir, 1, &mut out),
                "gpt4all" => loose_ggufs("gpt4all", &dir, 1, &mut out),
                _ => {}
            }
        }
    }
    out
}

fn entries(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    v.sort();
    v
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Every file below `dir`, with its path from there.
pub fn files_below(dir: &Path, depth: usize) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for p in entries(dir) {
        let name = file_name(&p);
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            if depth > 1 {
                out.extend(
                    files_below(&p, depth - 1)
                        .into_iter()
                        .map(|(r, a)| (format!("{name}/{r}"), a)),
                );
            }
        } else if p.is_file() {
            out.push((name, p));
        }
    }
    out
}

#[derive(Deserialize)]
struct OllamaManifest {
    #[serde(default)]
    layers: Vec<OllamaLayer>,
}

#[derive(Deserialize)]
struct OllamaLayer {
    #[serde(rename = "mediaType")]
    media: String,
    digest: String,
}

fn ollama(models: &Path, out: &mut Vec<AppModel>) {
    // manifests/<registry>/<namespace>/<model>/<tag>
    for (rel, path) in files_below(&models.join("manifests"), 6) {
        let parts: Vec<&str> = rel.split('/').collect();
        let [registry, space, model, tag] = parts[..] else {
            continue;
        };
        let Some(m) = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<OllamaManifest>(&b).ok())
        else {
            continue;
        };
        let blob = |digest: &str| models.join("blobs").join(digest.replace(':', "-"));
        let mut files = Vec::new();
        let mut license = None;
        for l in &m.layers {
            let name = match l.media.rsplit('.').next() {
                Some("model") => "model.gguf",
                Some("projector") => "mmproj.gguf",
                Some("template") => "template",
                Some("params") => "params.json",
                Some("system") => "system",
                Some("license") => {
                    let text = std::fs::read(blob(&l.digest)).unwrap_or_default();
                    license = license.or_else(|| license_of_text(&String::from_utf8_lossy(&text)));
                    continue;
                }
                _ => continue,
            };
            // models in several parts repeat the kind
            if !files.iter().any(|(n, _)| n == name) && blob(&l.digest).is_file() {
                files.push((name.to_string(), blob(&l.digest)));
            }
        }
        if !files.iter().any(|(n, _)| n == "model.gguf") {
            continue;
        }
        let from_hub = matches!(registry, "hf.co" | "huggingface.co");
        out.push(AppModel {
            app: "ollama",
            name: if space == "library" {
                model.to_string()
            } else {
                format!("{space}/{model}")
            },
            revision: tag.to_string(),
            files,
            place: from_hub.then(|| (OriginKind::HuggingFace, format!("{space}/{model}"), None)),
            license,
        });
    }
}

fn hugging_face(hub: &Path, out: &mut Vec<AppModel>) {
    for dir in entries(hub) {
        let Some(repo) = file_name(&dir)
            .strip_prefix("models--")
            .map(|r| r.replacen("--", "/", 1))
        else {
            continue;
        };
        for snap in entries(&dir.join("snapshots")) {
            let commit = file_name(&snap);
            let files = files_below(&snap, 5);
            let weights = |p: &str| {
                p.ends_with(".safetensors") || p.ends_with(".gguf") || p.ends_with(".bin")
            };
            if !files.iter().any(|(p, _)| weights(p)) {
                continue;
            }
            // links lead to the blobs, which are what must not change
            let files = files
                .into_iter()
                .filter_map(|(p, a)| Some((p, a.canonicalize().ok()?)))
                .collect();
            out.push(AppModel {
                app: "huggingface",
                name: repo.clone(),
                revision: commit.chars().take(12).collect(),
                files,
                place: Some((OriginKind::HuggingFace, repo.clone(), Some(commit))),
                license: None,
            });
        }
    }
}

fn lm_studio(models: &Path, out: &mut Vec<AppModel>) {
    for org in entries(models).into_iter().filter(|p| p.is_dir()) {
        for repo in entries(&org).into_iter().filter(|p| p.is_dir()) {
            let name = format!("{}/{}", file_name(&org), file_name(&repo));
            let files = files_below(&repo, 3);
            let place = Some((OriginKind::HuggingFace, name.clone(), None));
            if files.iter().any(|f| f.0.ends_with(".safetensors")) {
                out.push(AppModel {
                    app: "lmstudio",
                    name,
                    revision: "local".into(),
                    files,
                    place,
                    license: None,
                });
            } else {
                ggufs("lmstudio", files, Some((name, place)), out);
            }
        }
    }
}

fn loose_ggufs(app: &'static str, dir: &Path, depth: usize, out: &mut Vec<AppModel>) {
    ggufs(app, files_below(dir, depth), None, out);
}

pub type Named = (String, Option<(OriginKind, String, Option<String>)>);

/// One model for every GGUF; the parts of a split one belong together, and a picture encoder goes with each.
pub fn ggufs(
    app: &'static str,
    files: Vec<(String, PathBuf)>,
    of: Option<Named>,
    out: &mut Vec<AppModel>,
) {
    let mut models: BTreeMap<String, Vec<(String, PathBuf)>> = BTreeMap::new();
    let (eyes, rest): (Vec<_>, Vec<_>) = files
        .into_iter()
        .filter(|f| f.0.ends_with(".gguf"))
        .partition(|f| f.0.to_ascii_lowercase().contains("mmproj"));
    for f in rest {
        models
            .entry(ws_hub::gguf_name(&f.0).to_string())
            .or_default()
            .push(f);
    }
    for (stem, mut files) in models {
        files.extend(eyes.iter().cloned());
        let (name, place) = match &of {
            Some((repo, place)) => (repo.clone(), place.clone()),
            None => {
                // jan and others name the folder, not the file
                let own = stem.rsplit('/').next().unwrap_or(&stem);
                let folder = stem.rsplit('/').nth(1);
                (
                    if own == "model" {
                        folder.unwrap_or(own)
                    } else {
                        own
                    }
                    .to_string(),
                    None,
                )
            }
        };
        out.push(AppModel {
            app,
            name,
            revision: stem.rsplit('/').next().unwrap_or("local").to_string(),
            files,
            place,
            license: None,
        });
    }
}

/// The usual short name of a licence, from its text.
pub fn license_of_text(t: &str) -> Option<String> {
    let head: String = t
        .chars()
        .take(3000)
        .collect::<String>()
        .to_ascii_lowercase();
    let squeezed = head.split_whitespace().collect::<Vec<_>>().join(" ");
    for (words, id) in [
        ("apache license version 2.0", "apache-2.0"),
        ("mit license", "mit"),
        ("permission is hereby granted, free of charge", "mit"),
        ("llama 3.3 community license", "llama3.3"),
        ("llama 3.2 community license", "llama3.2"),
        ("llama 3.1 community license", "llama3.1"),
        ("meta llama 3 community license", "llama3"),
        ("llama 2 community license", "llama2"),
        ("gemma terms of use", "gemma"),
    ] {
        if squeezed.contains(words) {
            return Some(id.into());
        }
    }
    None
}

/// After another program has the files of a package: serve them from there and drop this store's own chunks. Files at `at` are
/// compared with the package first.
pub fn adopt(store: &ObjectStore, root: &ObjectId, at: &BTreeMap<String, PathBuf>) -> Result<u64> {
    let m = store.load_envelope(root)?.manifest;
    let mut files = Vec::new();
    for f in &m.files {
        let Some(path) = at.get(&f.path) else {
            continue;
        };
        let mut h = blake3::Hasher::new();
        std::io::copy(&mut std::fs::File::open(path)?, &mut h)?;
        if ObjectId::from(h.finalize()) != f.blake3 {
            return Err(err(format!(
                "{} is not the file of this package",
                path.display()
            )));
        }
        files.push(LinkFile {
            path: f.path.clone(),
            size: f.size,
            mtime_ns: ws_core::builder::mtime_ns(&std::fs::metadata(path)?),
            at: Some(path.clone()),
        });
    }
    if files.is_empty() {
        return Ok(0);
    }
    let rec = LinkRecord {
        manifest: *root,
        base: PathBuf::new(),
        files,
    };
    // files linked before stay linked where they are
    let mut rec = rec;
    for old in store
        .load_links()?
        .into_iter()
        .filter(|l| l.manifest == *root)
    {
        for f in &old.files {
            if !rec.files.iter().any(|n| n.path == f.path) {
                let mut f = f.clone();
                f.at = Some(old.path_of(&f));
                rec.files.push(f);
            }
        }
    }
    store.save_link(&rec)?;
    let links = LinkIndex::new();
    links.add(&m, &rec);
    let mut freed = 0;
    for id in m.unique_chunk_ids() {
        if store.contains(&id) && links.contains(&id) {
            freed += std::fs::metadata(store.object_path(&id)).map_or(0, |m| m.len());
            store.remove(&id)?;
        }
    }
    Ok(freed)
}

/// Writes one file of a package, or links to where it lies already.
pub fn place_file(
    r: &PackageReader,
    n: usize,
    existing: Option<&Path>,
    to: &Path,
) -> Result<&'static str> {
    if let Some(d) = to.parent() {
        std::fs::create_dir_all(d)?;
    }
    if to.exists() {
        return Ok("there already");
    }
    if let Some(from) = existing {
        if std::fs::hard_link(from, to).is_ok() {
            return Ok("linked, no copy");
        }
        #[cfg(unix)]
        if std::os::unix::fs::symlink(from, to).is_ok() {
            return Ok("linked, no copy");
        }
    }
    let tmp = to.with_extension("partial");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    let mut failed = None;
    r.for_file(n, |d| {
        if failed.is_none() {
            failed = std::io::Write::write_all(&mut f, d).err();
        }
    })?;
    if let Some(e) = failed {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    std::io::Write::flush(&mut f)?;
    std::fs::rename(&tmp, to)?;
    Ok("written")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(p: PathBuf, d: &str) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, d).unwrap();
    }

    #[test]
    fn the_libraries_of_other_programs_are_read() {
        let d = tempfile::tempdir().unwrap();
        let (o, h, l, j) = (
            d.path().join("o"),
            d.path().join("h"),
            d.path().join("l"),
            d.path().join("j"),
        );
        let layer = |k: &str, x: &str| {
            format!(r#"{{"mediaType":"application/vnd.ollama.image.{k}","digest":"sha256:{x}"}}"#)
        };
        let m = format!(
            r#"{{"layers":[{},{},{}]}}"#,
            layer("model", "aa"),
            layer("license", "bb"),
            layer("template", "cc")
        );
        write(o.join("manifests/registry.ollama.ai/library/tiny/1b"), &m);
        write(o.join("manifests/hf.co/org/repo/Q4"), &m);
        write(o.join("manifests/registry.ollama.ai/library/broken/x"), "{");
        for (n, t) in [
            ("aa", "GGUF"),
            ("bb", "  Apache License\n   Version 2.0, January"),
            ("cc", "t"),
        ] {
            write(o.join(format!("blobs/sha256-{n}")), t);
        }
        let mut got = Vec::new();
        ollama(&o, &mut got);
        assert_eq!(got.len(), 2);
        assert_eq!(
            (got[1].name.as_str(), got[1].revision.as_str()),
            ("tiny", "1b")
        );
        assert_eq!(got[1].license.as_deref(), Some("apache-2.0"));
        assert_eq!(
            got[0].place,
            Some((OriginKind::HuggingFace, "org/repo".into(), None))
        );
        assert_eq!(got[1].files.len(), 2);

        write(
            h.join("models--org--a--b/snapshots/abc/model.safetensors"),
            "w",
        );
        write(
            h.join("models--org--only-config/snapshots/abc/config.json"),
            "{}",
        );
        got.clear();
        hugging_face(&h, &mut got);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].name, "org/a--b");

        for f in [
            "m-Q4-00001-of-00002.gguf",
            "m-Q4-00002-of-00002.gguf",
            "m-Q8.gguf",
            "mmproj-x.gguf",
        ] {
            write(l.join("org/repo").join(f), "g");
        }
        got.clear();
        lm_studio(&l, &mut got);
        assert_eq!(
            got.iter()
                .map(|m| (m.revision.as_str(), m.files.len()))
                .collect::<Vec<_>>(),
            [("m-Q4", 3), ("m-Q8", 2)]
        );

        write(j.join("some-model/model.gguf"), "g");
        got.clear();
        loose_ggufs("jan", &j, 3, &mut got);
        assert_eq!(got[0].name, "some-model");
    }
}
