//! Where a package can be had, and other things people say about packages.
//!
//! A package has one id, made from its content alone. Everything else is a [`Statement`] about that id: "Hugging Face has these files
//! as org/name at this commit", "that repository is gone", "this was made from that". Statements are signed, kept in any number,
//! and merged: two people who say the same leave one entry with two signers.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::manifest::{Manifest, validate_rel_path};
use crate::signing::{Keypair, PublicKey, SignatureEntry, sign_digest, valid_signers_of};

const DOMAIN: &[u8] = b"weightswarm.statement.v1\0";
/// Longest text of any kind in a statement.
const MAX_TEXT: usize = 512;
const MAX_FILES: usize = 4096;
/// Statements kept about one subject, and signatures on one of them.
pub const MAX_STATEMENTS: usize = 64;
const MAX_SIGNERS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OriginKind {
    HuggingFace,
    ModelScope,
    /// A torrent listed by Pirate Face; `place` is the repository it mirrors, `version` its commit.
    PirateFace,
    /// Any torrent; `place` is the info hash.
    Torrent,
    /// Plain HTTPS; `place` is the address the files' paths are relative to.
    Https,
}

impl OriginKind {
    pub const ALL: [OriginKind; 5] = [
        OriginKind::HuggingFace,
        OriginKind::ModelScope,
        OriginKind::PirateFace,
        OriginKind::Torrent,
        OriginKind::Https,
    ];

    /// The prefix that names the kind on the command line.
    pub fn tag(self) -> &'static str {
        match self {
            OriginKind::HuggingFace => "hf",
            OriginKind::ModelScope => "ms",
            OriginKind::PirateFace => "pf",
            OriginKind::Torrent => "bt",
            OriginKind::Https => "https",
        }
    }
}

/// One place that has a package's files, at one fixed version.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Origin {
    pub kind: OriginKind,
    pub place: String,
    /// A commit or an info hash, never a branch: a branch can come to mean something else.
    pub version: String,
    /// Path in the package → path at the place, where they differ.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub renamed: BTreeMap<String, String>,
    /// Path in the package → SHA-256 the place itself publishes for it.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sha256: BTreeMap<String, String>,
    /// Torrent info hash (v1, hex) where the place offers one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infohash: Option<String>,
}

impl Origin {
    /// Two records about the same place and version are one record.
    pub fn key(&self) -> (OriginKind, String, String) {
        (self.kind, self.place.clone(), self.version.clone())
    }

    /// Where statements about a place are looked for in the network before the package's id is known.
    pub fn place_id(&self) -> ObjectId {
        place_id(self.kind, &self.place, &self.version)
    }

    pub fn show(&self) -> String {
        let short = if self.version.len() > 12 && self.version.is_ascii() {
            &self.version[..12]
        } else {
            &self.version
        };
        format!("{}:{}@{short}", self.kind.tag(), self.place)
    }

    fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(Error::InvalidManifest(format!("origin: {m}")));
        let plain = |s: &str| {
            !s.is_empty()
                && s.len() <= MAX_TEXT
                && !s.chars().any(|c| c.is_control() || c.is_whitespace())
        };
        let hex = |s: &str, n: usize| s.len() == n && s.bytes().all(|b| b.is_ascii_hexdigit());
        if !plain(&self.place) || !plain(&self.version) {
            return bad("the place or version is empty, too long or has spaces");
        }
        match self.kind {
            OriginKind::HuggingFace | OriginKind::ModelScope | OriginKind::PirateFace => {
                let parts: Vec<&str> = self.place.split('/').collect();
                let word = |p: &&str| {
                    !p.is_empty()
                        && !p.starts_with('.')
                        && p.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
                };
                if !(1..=2).contains(&parts.len()) || !parts.iter().all(word) {
                    return bad("not a repository name");
                }
                if !hex(&self.version, 40) {
                    return bad("the version is not a commit");
                }
            }
            OriginKind::Torrent => {
                if !hex(&self.place, 40) {
                    return bad("not an info hash");
                }
            }
            OriginKind::Https => {
                // never spread an address with a login, a token or a signature in it
                if !self.place.starts_with("https://") || self.place.contains(['@', '?', '#']) {
                    return bad("only plain https addresses without logins or parameters");
                }
            }
        }
        if self.infohash.as_ref().is_some_and(|h| !hex(h, 40)) {
            return bad("a bad info hash");
        }
        if self.renamed.len() > MAX_FILES || self.sha256.len() > MAX_FILES {
            return bad("too many files");
        }
        for (a, b) in &self.renamed {
            validate_rel_path(a)?;
            validate_rel_path(b)?;
        }
        for (p, h) in &self.sha256 {
            validate_rel_path(p)?;
            if !hex(h, 64) {
                return bad("a bad SHA-256");
            }
        }
        Ok(())
    }
}

pub fn place_id(kind: OriginKind, place: &str, version: &str) -> ObjectId {
    // hubs do not tell capitals apart in names
    let place = if kind == OriginKind::Https {
        place.to_string()
    } else {
        place.to_ascii_lowercase()
    };
    ObjectId::of(format!("weightswarm place\n{}\n{place}\n{version}", kind.tag()).as_bytes())
}

impl Statement {
    /// The keys under which the network keeps this statement: its package, and for a place, the place at that version, at any
    /// version, and the files there by their SHA-256.
    pub fn keys(&self) -> Vec<ObjectId> {
        let mut out = vec![self.subject];
        let mut place =
            |k: OriginKind, p: &str, v: &str| out.extend([place_id(k, p, v), place_id(k, p, "*")]);
        match &self.claim {
            Claim::At(o) => {
                place(o.kind, &o.place, &o.version);
                out.extend(file_keys(&o.sha256));
            }
            Claim::Files { sha256 } => out.extend(file_keys(sha256)),
            Claim::Gone(k, p, v) => place(*k, p, v),
            _ => {}
        }
        out
    }

    /// Whether it may be sent to others. An address on a private network means nothing to them and says something about this one.
    pub fn is_public(&self) -> bool {
        let (Claim::At(Origin { kind, place, .. }) | Claim::Gone(kind, place, _)) = &self.claim
        else {
            return true;
        };
        if *kind != OriginKind::Https {
            return true;
        }
        let host = place
            .strip_prefix("https://")
            .and_then(|r| r.split(['/', ':']).next())
            .unwrap_or("");
        let private = [
            ".local",
            ".lan",
            ".internal",
            ".home",
            ".corp",
            ".localhost",
            ".arpa",
        ];
        host.contains('.')
            && !private.iter().any(|p| host.ends_with(p))
            && !host.bytes().all(|b| b.is_ascii_digit() || b == b'.')
    }
}

fn file_keys(sha256: &BTreeMap<String, String>) -> Vec<ObjectId> {
    let weights = |p: &str| {
        [".safetensors", ".gguf", ".bin"]
            .iter()
            .any(|e| p.ends_with(e))
    };
    let files = sha256.iter().filter(|(p, _)| weights(p));
    files
        .take(MAX_FILE_KEYS)
        .map(|(_, h)| sha256_id(h))
        .collect()
}

/// Files of one place that can be found by their hash.
const MAX_FILE_KEYS: usize = 32;

/// Where the network keeps which package holds a file with this SHA-256.
pub fn sha256_id(hex: &str) -> ObjectId {
    ObjectId::of(format!("weightswarm sha256\n{}", hex.to_ascii_lowercase()).as_bytes())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Claim {
    /// "I read every file there, it matched what the place publishes, and it is this package."
    At(Origin),
    /// "The place no longer has it."
    Gone(OriginKind, String, String),
    /// "This was made from that", with the maker's own word for how: quantized, fine-tuned, uncensored, merged.
    MadeFrom { base: ObjectId, how: String },
    /// "It is distributed under this name and licence."
    Named {
        name: String,
        revision: String,
        license: Option<String>,
    },
    /// "Its files have these SHA-256 hashes": how a package from somebody's own disk is found by whoever knows a file of it.
    Files { sha256: BTreeMap<String, String> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Statement {
    pub subject: ObjectId,
    pub claim: Claim,
}

impl Statement {
    pub fn digest(&self) -> Result<ObjectId> {
        Ok(ObjectId::of(&serde_json::to_vec(self)?))
    }

    pub fn validate(&self) -> Result<()> {
        let text = |s: &str| {
            if s.is_empty() || s.len() > MAX_TEXT || s.chars().any(char::is_control) {
                return Err(Error::InvalidManifest(
                    "statement text out of bounds".into(),
                ));
            }
            Ok(())
        };
        match &self.claim {
            Claim::At(o) => o.validate(),
            Claim::Gone(kind, place, version) => Origin {
                kind: *kind,
                place: place.clone(),
                version: version.clone(),
                renamed: BTreeMap::new(),
                sha256: BTreeMap::new(),
                infohash: None,
            }
            .validate(),
            Claim::Files { sha256 } => {
                let hex = |h: &str| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit());
                if sha256.is_empty() || sha256.len() > MAX_FILES || !sha256.values().all(|h| hex(h))
                {
                    return Err(Error::InvalidManifest("a bad list of file hashes".into()));
                }
                sha256.keys().try_for_each(|p| validate_rel_path(p))
            }
            Claim::MadeFrom { base, how } => {
                if *base == self.subject {
                    return Err(Error::InvalidManifest(
                        "a package cannot be made from itself".into(),
                    ));
                }
                text(how)
            }
            Claim::Named {
                name,
                revision,
                license,
            } => {
                text(name)?;
                text(revision)?;
                license.as_deref().map_or(Ok(()), text)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Signed {
    pub statement: Statement,
    pub signatures: Vec<SignatureEntry>,
}

impl Signed {
    pub fn new(statement: Statement, key: &Keypair) -> Result<Signed> {
        statement.validate()?;
        let d = statement.digest()?;
        Ok(Signed {
            statement,
            signatures: vec![sign_digest(key, DOMAIN, &d)],
        })
    }

    pub fn signers(&self) -> Result<BTreeSet<PublicKey>> {
        Ok(valid_signers_of(
            DOMAIN,
            &self.statement.digest()?,
            &self.signatures,
        ))
    }
}

/// Whose word counts: one of the trusted keys, or this many others who agree.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Confidence {
    pub trusted: Vec<PublicKey>,
    pub strangers: usize,
}

impl Default for Confidence {
    fn default() -> Self {
        Confidence {
            trusted: Vec::new(),
            strangers: 3,
        }
    }
}

impl Confidence {
    pub fn accepts(&self, signers: &BTreeSet<PublicKey>) -> bool {
        signers.iter().any(|s| self.trusted.contains(s))
            || (self.strangers > 0 && signers.len() >= self.strangers)
    }
}

/// Everything known about one subject.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Statements(Vec<Signed>);

impl Statements {
    /// Adds a statement or its signatures to the same statement made before. Returns whether anything was new. Invalid ones and
    /// ones nobody validly signed are refused.
    pub fn add(&mut self, s: Signed) -> Result<bool> {
        s.statement.validate()?;
        let good = s.signers()?;
        if good.is_empty() {
            return Err(Error::Signature("nobody signed this statement".into()));
        }
        let new = s.signatures.into_iter().filter(|e| good.contains(&e.key));
        if let Some(have) = self.0.iter_mut().find(|h| h.statement == s.statement) {
            let before = have.signatures.len();
            for e in new {
                if have.signatures.len() < MAX_SIGNERS
                    && !have.signatures.iter().any(|h| h.key == e.key)
                {
                    have.signatures.push(e);
                }
            }
            return Ok(have.signatures.len() > before);
        }
        let mut entry = Signed {
            statement: s.statement,
            signatures: Vec::new(),
        };
        for e in new.take(MAX_SIGNERS) {
            if !entry.signatures.iter().any(|h| h.key == e.key) {
                entry.signatures.push(e);
            }
        }
        if self.0.len() >= MAX_STATEMENTS {
            // the least supported gives way, so that a crowd of made-up statements cannot shut out what several agree on
            let (i, least) = self
                .0
                .iter()
                .enumerate()
                .min_by_key(|(_, h)| h.signatures.len())
                .map(|(i, h)| (i, h.signatures.len()))
                .expect("not empty");
            if least > entry.signatures.len() {
                return Ok(false);
            }
            self.0.swap_remove(i);
        }
        self.0.push(entry);
        Ok(true)
    }

    /// Takes back what `key` signed. Returns whether it had.
    pub fn retract(&mut self, claim: &Claim, key: &PublicKey) -> bool {
        let mut had = false;
        for s in self.0.iter_mut().filter(|s| s.statement.claim == *claim) {
            let before = s.signatures.len();
            s.signatures.retain(|e| e.key != *key);
            had |= s.signatures.len() < before;
        }
        self.0.retain(|s| !s.signatures.is_empty());
        had
    }

    pub fn all(&self) -> &[Signed] {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// One entry per place and version with everybody who vouches for it, best supported first; places somebody credible calls gone
    /// are marked.
    pub fn origins(&self, c: &Confidence) -> Vec<Known> {
        let mut out: BTreeMap<_, Known> = BTreeMap::new();
        for s in &self.0 {
            let Claim::At(o) = &s.statement.claim else {
                continue;
            };
            let signers = s.signers().unwrap_or_default();
            let e = out.entry(o.key()).or_insert_with(|| Known {
                origin: o.clone(),
                signers: BTreeSet::new(),
                accepted: false,
                gone: false,
            });
            // the same place described differently: the description more people stand behind
            if signers.len() > e.signers.len() {
                e.origin = o.clone();
            }
            e.accepted |= c.accepts(&signers);
            e.signers.extend(signers);
        }
        for s in &self.0 {
            if let Claim::Gone(k, p, v) = &s.statement.claim
                && let Some(e) = out.get_mut(&(*k, p.clone(), v.clone()))
            {
                e.gone |= c.accepts(&s.signers().unwrap_or_default());
            }
        }
        let mut v: Vec<Known> = out.into_values().collect();
        v.sort_by_key(|k| {
            (
                k.gone,
                !k.accepted,
                k.origin.kind,
                std::cmp::Reverse(k.signers.len()),
            )
        });
        v
    }

    /// What it was made from, as far as anybody credible says, with the word for how.
    pub fn made_from(&self, c: &Confidence) -> Option<(ObjectId, String)> {
        let mut best: Option<(usize, ObjectId, String)> = None;
        for s in &self.0 {
            if let Claim::MadeFrom { base, how } = &s.statement.claim {
                let signers = s.signers().unwrap_or_default();
                if c.accepts(&signers) && best.as_ref().is_none_or(|b| signers.len() > b.0) {
                    best = Some((signers.len(), *base, how.clone()));
                }
            }
        }
        best.map(|b| (b.1, b.2))
    }
}

/// A place that is said to have the package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Known {
    pub origin: Origin,
    pub signers: BTreeSet<PublicKey>,
    /// Whether enough of them count ([`Confidence`]).
    pub accepted: bool,
    pub gone: bool,
}

/// How much of `m`'s data another package has too, by bytes. Tells that two packages are related, not which way round or how the
/// weights were changed.
pub fn shared_fraction(m: &Manifest, other: &Manifest) -> f64 {
    let theirs = other.unique_chunk_ids();
    let mut mine: BTreeMap<ObjectId, u64> = BTreeMap::new();
    for t in &m.tensors {
        let Some(f) = m.files.get(t.file as usize) else {
            continue;
        };
        let mut at = 0u64;
        for c in &f.chunks {
            if at >= t.offset && at < t.offset + t.len {
                mine.insert(c.id, u64::from(c.len));
            }
            at += u64::from(c.len);
        }
    }
    let all: u64 = mine.values().sum();
    let both: u64 = mine
        .iter()
        .filter(|(id, _)| theirs.contains(id))
        .map(|(_, n)| n)
        .sum();
    if all == 0 {
        0.0
    } else {
        both as f64 / all as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn origin(place: &str) -> Origin {
        Origin {
            kind: OriginKind::HuggingFace,
            place: place.into(),
            version: "12fd25f77366fa6b3b4b768ec3050bf629380bac".into(),
            renamed: BTreeMap::new(),
            sha256: BTreeMap::new(),
            infohash: None,
        }
    }

    fn at(o: Origin) -> Statement {
        Statement {
            subject: ObjectId::of(b"package"),
            claim: Claim::At(o),
        }
    }

    #[test]
    fn the_same_statement_from_several_people_is_one_with_several_signers() {
        let keys: Vec<Keypair> = (0..4).map(|_| Keypair::generate()).collect();
        let mut s = Statements::default();
        let c = Confidence::default();
        for (i, k) in keys.iter().take(3).enumerate() {
            assert!(
                !s.origins(&c).iter().any(|o| o.accepted),
                "{i} strangers are too few"
            );
            assert!(s.add(Signed::new(at(origin("a/b")), k).unwrap()).unwrap());
        }
        assert!(
            !s.add(Signed::new(at(origin("a/b")), &keys[0]).unwrap())
                .unwrap()
        );
        let o = s.origins(&c);
        assert_eq!((o.len(), o[0].signers.len(), o[0].accepted), (1, 3, true));
        // one trusted key is enough
        let trusting = Confidence {
            trusted: vec![keys[3].public()],
            strangers: 3,
        };
        s.add(Signed::new(at(origin("c/d")), &keys[3]).unwrap())
            .unwrap();
        let mine = s.origins(&trusting);
        assert!(
            mine.iter()
                .find(|k| k.origin.place == "c/d")
                .unwrap()
                .accepted
        );
        // and only a credible voice declares a place gone
        let gone = |p: &str| Statement {
            subject: ObjectId::of(b"package"),
            claim: Claim::Gone(OriginKind::HuggingFace, p.into(), origin(p).version),
        };
        s.add(Signed::new(gone("a/b"), &keys[0]).unwrap()).unwrap();
        s.add(Signed::new(gone("c/d"), &keys[3]).unwrap()).unwrap();
        let o = s.origins(&trusting);
        assert_eq!(
            o.iter()
                .map(|k| (k.origin.place.as_str(), k.gone))
                .collect::<Vec<_>>(),
            [("a/b", false), ("c/d", true)]
        );
    }

    #[test]
    fn altered_unsigned_and_unsafe_statements_are_refused() {
        let k = Keypair::generate();
        let mut s = Statements::default();
        let mut forged = Signed::new(at(origin("a/b")), &k).unwrap();
        forged.statement = at(origin("a/c"));
        assert!(s.add(forged).is_err());
        for (kind, place, version) in [
            (
                OriginKind::HuggingFace,
                "a/b/c",
                "12fd25f77366fa6b3b4b768ec3050bf629380bac",
            ),
            (
                OriginKind::HuggingFace,
                "../b",
                "12fd25f77366fa6b3b4b768ec3050bf629380bac",
            ),
            (OriginKind::HuggingFace, "a/b", "main"),
            (OriginKind::Https, "http://host/x", "1"),
            (OriginKind::Https, "https://me:secret@host/x", "1"),
            (OriginKind::Https, "https://host/x?token=1", "1"),
            (OriginKind::Torrent, "xyz", "1"),
        ] {
            let o = Origin {
                kind,
                place: place.into(),
                version: version.into(),
                ..origin("a/b")
            };
            assert!(Signed::new(at(o), &k).is_err(), "{place}");
        }
        let mut o = origin("a/b");
        o.renamed.insert("x".into(), "../../etc/passwd".into());
        assert!(Signed::new(at(o), &k).is_err());
    }

    #[test]
    fn private_addresses_are_not_for_others() {
        let on = |host: &str| {
            let o = Origin {
                kind: OriginKind::Https,
                place: format!("https://{host}/m"),
                ..origin("a/b")
            };
            at(o).is_public()
        };
        assert!(on("example.org") && on("example.org:8443"));
        for h in [
            "nas",
            "nas.lan",
            "10.0.0.5",
            "192.168.1.2:8443",
            "models.internal",
            "[fe80::1]",
        ] {
            assert!(!on(h), "{h}");
        }
        assert!(at(origin("a/b")).is_public());
    }

    #[test]
    fn a_crowd_of_made_up_statements_does_not_push_out_a_supported_one() {
        let mut s = Statements::default();
        for _ in 0..3 {
            s.add(Signed::new(at(origin("real/one")), &Keypair::generate()).unwrap())
                .unwrap();
        }
        for i in 0..200 {
            let k = Keypair::generate();
            s.add(Signed::new(at(origin(&format!("fake/{i}"))), &k).unwrap())
                .unwrap();
        }
        assert_eq!(s.all().len(), MAX_STATEMENTS);
        assert_eq!(
            s.origins(&Confidence::default())[0].origin.place,
            "real/one"
        );
    }
}
