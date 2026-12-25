//! The places models come from, and how what they send is checked.
//!
//! Every place is asked for a [`Listing`]: the files of one fixed version with the hashes the place publishes. Reading them, by
//! whatever way, passes through [`Checked`], which compares those hashes and stops at the first file that differs. What comes out
//! is an ordinary package, the same one whichever place it was read from.

pub mod check;
pub mod hub;
pub mod import;
pub mod metainfo;
pub mod pirateface;
pub mod torrent;

pub use check::Checked;
pub use hub::Hub;
pub use import::{Fetched, fetch, seed_of, verify_stored};

use std::collections::BTreeMap;

use ws_core::origin::{Origin, OriginKind};
use ws_core::{Error, Result};

pub(crate) fn err(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

/// A file at a place, as the place describes it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemoteFile {
    pub path: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
    /// Git's own hash (SHA-1 over a header and the content), which Hugging Face gives for small files.
    pub git_sha1: Option<String>,
}

/// One fixed version of a model at a place.
#[derive(Clone, Debug)]
pub struct Listing {
    pub kind: OriginKind,
    pub place: String,
    /// The commit.
    pub version: String,
    pub files: Vec<RemoteFile>,
    pub license: Option<String>,
    /// Needs an account that accepted conditions.
    pub gated: bool,
    /// Repositories it says it was made from, with how.
    pub made_from: Vec<(String, String)>,
    pub infohash: Option<String>,
}

impl Listing {
    /// Files on this machine, to choose from them by the same rule.
    pub fn local(paths: impl IntoIterator<Item = String>) -> Listing {
        let file = |path| RemoteFile {
            path,
            ..Default::default()
        };
        Listing {
            kind: OriginKind::Https,
            place: String::new(),
            version: String::new(),
            files: paths.into_iter().map(file).collect(),
            license: None,
            gated: false,
            made_from: vec![],
            infohash: None,
        }
    }

    /// Keeps the files a package takes: `include` (names, in which `*` stands for anything), or everything when `all`, or else the
    /// model itself without conversions, checkpoints and logs that lie beside it.
    pub fn select(&mut self, include: &[String], all: bool) -> Result<()> {
        if include.is_empty() && !all {
            let keep = standard(&self.files)?;
            self.files = keep;
        } else if !include.is_empty() {
            let there: Vec<String> = self.files.iter().map(|f| f.path.clone()).collect();
            self.files
                .retain(|f| include.iter().any(|p| fits(p, &f.path)));
            if self.files.is_empty() {
                let some = there
                    .iter()
                    .take(12)
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                let more = if there.len() > 12 { ", ..." } else { "" };
                return Err(Error::NothingChosen(format!(
                    "{} has no file that fits {}. It has {some}{more}",
                    self.place,
                    include.join(" or ")
                )));
            }
        }
        if self.files.is_empty() {
            return Err(err(format!("no files of {} match", self.place)));
        }
        self.files
            .sort_by(|a, b| a.path.as_bytes().cmp(b.path.as_bytes()));
        Ok(())
    }

    pub fn total_size(&self) -> u64 {
        self.files.iter().filter_map(|f| f.size).sum()
    }

    /// The record of this place for a package whose files hash to `sha256`.
    pub fn origin(&self, sha256: BTreeMap<String, String>) -> Origin {
        Origin {
            kind: self.kind,
            place: self.place.clone(),
            version: self.version.clone(),
            renamed: BTreeMap::new(),
            sha256,
            infohash: self.infohash.clone(),
        }
    }
}

/// Whether `name` is what `pattern` describes; `*` stands for anything, also for nothing.
fn fits(pattern: &str, name: &str) -> bool {
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or("");
    let Some(mut rest) = name.strip_prefix(first) else {
        return false;
    };
    let Some(last) = parts.next_back() else {
        return rest.is_empty(); // no star at all
    };
    for p in parts {
        let Some(at) = rest.find(p) else {
            return false;
        };
        rest = &rest[at + p.len()..];
    }
    rest.ends_with(last)
}

/// `x-Q4_K_M-00001-of-00003.gguf` → `x-Q4_K_M`: the parts of one split file share a name.
pub fn gguf_name(path: &str) -> &str {
    let stem = path.strip_suffix(".gguf").unwrap_or(path);
    let mut it = stem.rsplitn(4, '-');
    match (it.next(), it.next(), it.next(), it.next()) {
        (Some(n), Some("of"), Some(i), Some(name))
            if n.len() == 5
                && i.len() == 5
                && (n.to_owned() + i).bytes().all(|b| b.is_ascii_digit()) =>
        {
            name
        }
        _ => stem,
    }
}

/// The files that make up the model. The same rule for every place, so that everybody's package of a repository is the same one.
fn standard(files: &[RemoteFile]) -> Result<Vec<RemoteFile>> {
    let ends = |p: &str, e: &[&str]| e.iter().any(|e| p.to_ascii_lowercase().ends_with(e));
    let has_st = files
        .iter()
        .any(|f| ends(&f.path, &[".safetensors"]) && !in_side_dir(&f.path));
    let has_shards = files
        .iter()
        .any(|f| f.path.starts_with("model") && ends(&f.path, &[".safetensors"]));
    let ggufs: std::collections::BTreeSet<&str> = files
        .iter()
        .filter(|f| ends(&f.path, &[".gguf"]) && !f.path.to_ascii_lowercase().contains("mmproj"))
        .map(|f| gguf_name(&f.path))
        .collect();
    if !has_st && ggufs.len() > 1 {
        let names: Vec<&str> = ggufs.into_iter().collect();
        return Err(err(format!(
            "this repository holds {} different files of the model; choose with --include, for example --include '{}*':\n  {}",
            names.len(),
            names[0],
            names.join("\n  ")
        )));
    }
    let keep = |f: &&RemoteFile| {
        let p = &f.path;
        if p.split('/').any(|s| s.starts_with('.')) || in_side_dir(p) {
            return false;
        }
        if p == "configuration.json" {
            return false; // ModelScope adds this to repositories it mirrors
        }
        const OTHER: [&str; 12] = [
            ".bin",
            ".pt",
            ".pth",
            ".ckpt",
            ".h5",
            ".msgpack",
            ".ot",
            ".tflite",
            ".onnx",
            ".onnx_data",
            ".mlmodel",
            ".gguf",
        ];
        if has_st && ends(p, &OTHER) {
            return false;
        }
        // Mistral ships the same weights a second time under this name
        !(has_shards && p.starts_with("consolidated"))
    };
    Ok(files.iter().filter(keep).cloned().collect())
}

fn in_side_dir(p: &str) -> bool {
    const SIDE: [&str; 8] = [
        "onnx",
        "openvino",
        "original",
        "runs",
        "coreml",
        "logs",
        "checkpoints",
        "tflite",
    ];
    p.split_once('/')
        .is_some_and(|(d, _)| SIDE.contains(&d) || d.starts_with("checkpoint-"))
}

/// `hf:org/name@rev`, `ms:…`, `pf:…`, `bt:<info hash>` or an address, as written on a command line. Without a prefix, `org/name`
/// means Hugging Face.
pub fn parse_place(s: &str) -> Result<(OriginKind, String, Option<String>)> {
    let bad = || {
        err(format!(
            "'{s}' does not name a place: use hf:org/name, ms:org/name or pf:org/name (each with @revision if wanted), or an https address"
        ))
    };
    for (host, kind) in [
        ("https://huggingface.co/", OriginKind::HuggingFace),
        ("https://hf.co/", OriginKind::HuggingFace),
        ("https://modelscope.cn/models/", OriginKind::ModelScope),
        ("https://www.modelscope.cn/models/", OriginKind::ModelScope),
        ("https://pirateface.co/", OriginKind::PirateFace),
    ] {
        if let Some(rest) = s.strip_prefix(host) {
            let rest = rest.strip_prefix("models/").unwrap_or(rest);
            let parts: Vec<&str> = rest
                .split(['?', '#'])
                .next()
                .unwrap_or("")
                .split('/')
                .collect();
            if parts.len() < 2 || parts[..2].contains(&"") {
                return Err(bad());
            }
            let rev = match parts.get(2..4) {
                Some(["tree" | "resolve" | "blob", r]) => Some(r.to_string()),
                _ => None,
            };
            return Ok((kind, parts[..2].join("/"), rev));
        }
    }
    if s.starts_with("https://") || s.starts_with("http://") {
        return Ok((OriginKind::Https, s.to_string(), None));
    }
    let (kind, rest) = match s.split_once(':') {
        None => (OriginKind::HuggingFace, s),
        Some((tag, rest)) => {
            let kind = OriginKind::ALL.into_iter().find(|k| k.tag() == tag);
            (kind.ok_or_else(bad)?, rest)
        }
    };
    let (place, rev) = match rest.split_once('@') {
        Some((p, r)) => (p, Some(r.to_string())),
        None => (rest, None),
    };
    if place.is_empty()
        || rev.as_deref() == Some("")
        || (kind != OriginKind::Torrent && place.split('/').count() > 2)
    {
        return Err(bad());
    }
    Ok((kind, place.to_string(), rev))
}

/// The files of one fixed version at a hub. Not for torrents and plain addresses, which have no listing.
pub fn listing(kind: OriginKind, place: &str, version: Option<&str>) -> Result<Listing> {
    match kind {
        OriginKind::HuggingFace => Hub::hugging_face().listing(place, version),
        OriginKind::ModelScope => Hub::model_scope().listing(place, version),
        OriginKind::PirateFace => Ok(pirateface::PirateFace::new()
            .torrent(place, version, false)?
            .listing()),
        _ => Err(err("this kind of place has no listing")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(paths: &[&str]) -> Listing {
        Listing {
            kind: OriginKind::HuggingFace,
            place: "a/b".into(),
            version: "0".repeat(40),
            files: paths
                .iter()
                .map(|p| RemoteFile {
                    path: p.to_string(),
                    ..Default::default()
                })
                .collect(),
            license: None,
            gated: false,
            made_from: vec![],
            infohash: None,
        }
    }

    fn names(l: &Listing) -> Vec<&str> {
        l.files.iter().map(|f| f.path.as_str()).collect()
    }

    #[test]
    fn a_star_stands_for_anything() {
        for (p, n, want) in [
            ("a.gguf", "a.gguf", true),
            ("a.gguf", "ba.gguf", false),
            ("*", "x/y", true),
            ("*.gguf", "a.gguf", true),
            ("onnx/*", "onnx/m", true),
            ("*Q4_K_M*", "m-Q4_K_M-00001-of-00002.gguf", true),
            ("*Q4_K_M*", "m-Q4_K_S.gguf", false),
            ("m-*-*.gguf", "m-a-b.gguf", true),
            ("m-*-*.gguf", "m-a.gguf", false),
            ("ab*ba", "aba", false),
            ("", "", true),
        ] {
            assert_eq!(fits(p, n), want, "{p} {n}");
        }
    }

    #[test]
    fn a_package_takes_the_model_and_not_what_lies_beside_it() {
        let mut l = list(&[
            ".gitattributes",
            "README.md",
            "LICENSE",
            "config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "consolidated.safetensors",
            "pytorch_model.bin",
            "onnx/model.onnx",
            "runs/x/events",
            "original/params.json",
            "tokenizer.model",
            "text_encoder/model.safetensors",
        ]);
        let mut all = l.clone();
        l.select(&[], false).unwrap();
        assert_eq!(
            names(&l),
            [
                "LICENSE",
                "README.md",
                "config.json",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json",
                "text_encoder/model.safetensors",
                "tokenizer.model"
            ]
        );
        all.select(&[], true).unwrap();
        assert_eq!(all.files.len(), 14);
        // weights in an older format are taken when there are no others
        let mut old = list(&["config.json", "pytorch_model.bin"]);
        old.select(&[], false).unwrap();
        assert_eq!(old.files.len(), 2);
    }

    #[test]
    fn a_repository_of_many_quantizations_asks_which_one() {
        let paths = [
            "README.md",
            "m-Q4_K_M-00001-of-00002.gguf",
            "m-Q4_K_M-00002-of-00002.gguf",
            "m-Q8_0.gguf",
            "mmproj-f16.gguf",
        ];
        let e = list(&paths).select(&[], false).unwrap_err().to_string();
        assert!(e.contains("2 different") && e.contains("m-Q4_K_M\n"), "{e}");
        let mut l = list(&paths);
        l.select(&["m-Q4_K_M*".into(), "*.md".into()], false)
            .unwrap();
        assert_eq!(l.files.len(), 3);
        let mut one = list(&paths[..3]);
        one.select(&[], false).unwrap();
        assert_eq!(one.files.len(), 3);
        assert!(list(&paths).select(&["nothing".into()], false).is_err());
    }

    #[test]
    fn places_are_read_as_written() {
        use OriginKind::*;
        for (s, want) in [
            ("org/name", (HuggingFace, "org/name", None)),
            ("hf:org/name@abc", (HuggingFace, "org/name", Some("abc"))),
            ("pf:org/name", (PirateFace, "org/name", None)),
            (
                "https://huggingface.co/org/name/tree/v2",
                (HuggingFace, "org/name", Some("v2")),
            ),
            (
                "https://pirateface.co/models/org/name",
                (PirateFace, "org/name", None),
            ),
            (
                "https://example.org/m/",
                (Https, "https://example.org/m/", None),
            ),
        ] {
            let (k, p, r) = parse_place(s).unwrap();
            assert_eq!((k, p.as_str(), r.as_deref()), want, "{s}");
        }
        for s in ["", "xx:a/b", "a/b/c", "https://huggingface.co/org"] {
            assert!(parse_place(s).is_err(), "{s}");
        }
    }
}
