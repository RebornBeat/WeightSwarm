//! Torrent files: reading them, and building the one everybody else would build from the same files.

use std::collections::BTreeMap;

use sha1::Digest;
use ws_core::Result;
use ws_core::manifest::validate_rel_path;

use crate::err;

/// A bencoded value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Int(i64),
    Bytes(Vec<u8>),
    List(Vec<Value>),
    Dict(BTreeMap<Vec<u8>, Value>),
}

impl Value {
    fn dict(&self) -> Option<&BTreeMap<Vec<u8>, Value>> {
        match self {
            Value::Dict(d) => Some(d),
            _ => None,
        }
    }
    fn get(&self, k: &str) -> Option<&Value> {
        self.dict()?.get(k.as_bytes())
    }
    fn int(&self) -> Option<u64> {
        match self {
            Value::Int(i) => u64::try_from(*i).ok(),
            _ => None,
        }
    }
    fn bytes(&self) -> Option<&[u8]> {
        match self {
            Value::Bytes(b) => Some(b),
            _ => None,
        }
    }
    fn text(&self) -> Option<&str> {
        std::str::from_utf8(self.bytes()?).ok()
    }
    fn list(&self) -> Option<&[Value]> {
        match self {
            Value::List(l) => Some(l),
            _ => None,
        }
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Value::Int(i) => out.extend(format!("i{i}e").bytes()),
            Value::Bytes(b) => {
                out.extend(format!("{}:", b.len()).bytes());
                out.extend_from_slice(b);
            }
            Value::List(l) => {
                out.push(b'l');
                l.iter().for_each(|v| v.encode(out));
                out.push(b'e');
            }
            Value::Dict(d) => {
                out.push(b'd');
                for (k, v) in d {
                    Value::Bytes(k.clone()).encode(out);
                    v.encode(out);
                }
                out.push(b'e');
            }
        }
    }
}

struct Parser<'a> {
    b: &'a [u8],
    at: usize,
    /// Where the value of `info` in the outermost dictionary lies.
    info: Option<(usize, usize)>,
}

impl Parser<'_> {
    fn until(&mut self, end: u8) -> Option<&str> {
        let n = self.b[self.at..].iter().take(24).position(|c| *c == end)?;
        let s = std::str::from_utf8(&self.b[self.at..self.at + n]).ok()?;
        self.at += n + 1;
        Some(s)
    }

    fn string(&mut self) -> Option<Vec<u8>> {
        let n: usize = self.until(b':')?.parse().ok()?;
        let end = self.at.checked_add(n)?;
        let s = self.b.get(self.at..end)?.to_vec();
        self.at = end;
        Some(s)
    }

    fn value(&mut self, depth: usize) -> Option<Value> {
        if depth > 64 {
            return None;
        }
        match *self.b.get(self.at)? {
            b'i' => {
                self.at += 1;
                Some(Value::Int(self.until(b'e')?.parse().ok()?))
            }
            b'l' => {
                self.at += 1;
                let mut l = Vec::new();
                while *self.b.get(self.at)? != b'e' {
                    l.push(self.value(depth + 1)?);
                }
                self.at += 1;
                Some(Value::List(l))
            }
            b'd' => {
                self.at += 1;
                let mut d = BTreeMap::new();
                while *self.b.get(self.at)? != b'e' {
                    let k = self.string()?;
                    let from = self.at;
                    let v = self.value(depth + 1)?;
                    if depth == 0 && k == b"info" {
                        self.info = Some((from, self.at));
                    }
                    d.insert(k, v);
                }
                self.at += 1;
                Some(Value::Dict(d))
            }
            b'0'..=b'9' => self.string().map(Value::Bytes),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TorrentEntry {
    /// Place in the torrent's own numbering, which counts padding too.
    pub index: usize,
    pub path: String,
    pub size: u64,
    /// BitTorrent v2's hash of the file, hex.
    pub root: Option<String>,
}

/// A torrent file that names its contents.
#[derive(Clone, Debug)]
pub struct Metainfo {
    pub raw: Vec<u8>,
    /// v1 info hash, hex.
    pub infohash: String,
    pub name: String,
    pub piece_length: u64,
    /// Real files, without padding.
    pub files: Vec<TorrentEntry>,
    pub trackers: Vec<String>,
}

impl Metainfo {
    pub fn parse(raw: &[u8]) -> Result<Metainfo> {
        let bad = || err("not a usable torrent file");
        let mut p = Parser {
            b: raw,
            at: 0,
            info: None,
        };
        let v = p.value(0).ok_or_else(bad)?;
        let (a, b) = p.info.ok_or_else(bad)?;
        let info = v.get("info").ok_or_else(bad)?;
        let name = info
            .get("name")
            .and_then(Value::text)
            .ok_or_else(bad)?
            .to_string();
        let mut roots = BTreeMap::new();
        if let Some(t) = info.get("file tree") {
            tree_roots(t, String::new(), &mut roots);
        }
        let mut files = Vec::new();
        match info.get("files").and_then(Value::list) {
            Some(l) => {
                for (index, f) in l.iter().enumerate() {
                    let padding = f
                        .get("attr")
                        .and_then(Value::bytes)
                        .is_some_and(|a| a.contains(&b'p'));
                    if padding {
                        continue;
                    }
                    let parts: Option<Vec<&str>> = f
                        .get("path")
                        .and_then(Value::list)
                        .ok_or_else(bad)?
                        .iter()
                        .map(Value::text)
                        .collect();
                    let path = parts.ok_or_else(bad)?.join("/");
                    validate_rel_path(&path)?;
                    files.push(TorrentEntry {
                        index,
                        size: f.get("length").and_then(Value::int).ok_or_else(bad)?,
                        root: roots.get(&path).cloned(),
                        path,
                    });
                }
            }
            None => {
                validate_rel_path(&name)?;
                files.push(TorrentEntry {
                    index: 0,
                    size: info.get("length").and_then(Value::int).ok_or_else(bad)?,
                    root: roots.get(&name).cloned(),
                    path: name.clone(),
                });
            }
        }
        if files.is_empty() || info.get("pieces").is_none() {
            return Err(bad());
        }
        let mut trackers: Vec<String> = Vec::new();
        let tiers = v
            .get("announce-list")
            .and_then(Value::list)
            .unwrap_or_default();
        for t in tiers
            .iter()
            .filter_map(Value::list)
            .flatten()
            .chain(v.get("announce"))
        {
            if let Some(t) = t.text()
                && !trackers.iter().any(|x| x == t)
            {
                trackers.push(t.to_string());
            }
        }
        Ok(Metainfo {
            raw: raw.to_vec(),
            infohash: hex::encode(sha1::Sha1::digest(&raw[a..b])),
            name,
            piece_length: info
                .get("piece length")
                .and_then(Value::int)
                .ok_or_else(bad)?,
            files,
            trackers,
        })
    }

    pub fn file(&self, path: &str) -> Option<&TorrentEntry> {
        self.files.iter().find(|f| f.path == path)
    }
}

fn tree_roots(v: &Value, prefix: String, out: &mut BTreeMap<String, String>) {
    let Some(d) = v.dict() else { return };
    for (k, v) in d {
        if k.is_empty() {
            if let Some(r) = v.get("pieces root").and_then(Value::bytes) {
                out.insert(prefix.clone(), hex::encode(r));
            }
        } else if let Ok(k) = std::str::from_utf8(k) {
            let p = if prefix.is_empty() {
                k.to_string()
            } else {
                format!("{prefix}/{k}")
            };
            if p.len() < 4096 {
                tree_roots(v, p, out);
            }
        }
    }
}

const BLOCK: usize = 16 * 1024;

/// Piece length by Pirate Face's packing standard, which depends on the total size alone.
fn piece_length(total: u64) -> u64 {
    let mut exp = 18;
    while exp < 26 && total > 2000 << exp {
        exp += 1;
    }
    while total > 57_000 << exp && exp < 28 {
        exp += 1;
    }
    1 << exp
}

fn merkle(mut layer: Vec<[u8; 32]>, pad: [u8; 32]) -> [u8; 32] {
    layer.resize(layer.len().next_power_of_two(), pad);
    while layer.len() > 1 {
        layer = layer
            .chunks(2)
            .map(|p| {
                sha2::Sha256::new()
                    .chain_update(p[0])
                    .chain_update(p[1])
                    .finalize()
                    .into()
            })
            .collect();
    }
    layer[0]
}

/// Hashes one file as its bytes arrive.
struct FileHash {
    piece: usize,
    /// Position in the current piece.
    at: usize,
    sha1: sha1::Sha1,
    block: sha2::Sha256,
    leaves: Vec<[u8; 32]>,
    roots: Vec<[u8; 32]>,
    len: u64,
}

impl FileHash {
    fn feed(&mut self, mut data: &[u8], pieces: &mut Vec<u8>) {
        self.len += data.len() as u64;
        while !data.is_empty() {
            let n = data.len().min(BLOCK - self.at % BLOCK);
            self.sha1.update(&data[..n]);
            self.block.update(&data[..n]);
            self.at += n;
            data = &data[n..];
            if self.at.is_multiple_of(BLOCK) {
                self.leaves.push(self.block.finalize_reset().into());
            }
            if self.at == self.piece {
                pieces.extend_from_slice(&self.sha1.finalize_reset());
                self.roots
                    .push(merkle(std::mem::take(&mut self.leaves), [0; 32]));
                self.at = 0;
            }
        }
    }

    /// Ends the file, adding the padding to the v1 stream if there is any. Returns the v2 hash.
    fn finish(mut self, padded: bool, pieces: &mut Vec<u8>) -> Option<[u8; 32]> {
        if self.at > 0 {
            if padded {
                let zeros = [0u8; BLOCK];
                let mut left = self.piece - self.at;
                while left > 0 {
                    let n = left.min(BLOCK);
                    self.sha1.update(&zeros[..n]);
                    left -= n;
                }
            }
            pieces.extend_from_slice(&self.sha1.finalize_reset());
            if !self.at.is_multiple_of(BLOCK) {
                self.leaves.push(self.block.finalize_reset().into());
            }
            let mut leaves = std::mem::take(&mut self.leaves);
            if !self.roots.is_empty() {
                leaves.resize(self.piece / BLOCK, [0; 32]);
            }
            self.roots.push(merkle(leaves, [0; 32]));
        }
        match self.roots.len() {
            0 => None,
            1 => Some(self.roots[0]),
            _ => {
                let empty = merkle(vec![[0; 32]; self.piece / BLOCK], [0; 32]);
                Some(merkle(self.roots, empty))
            }
        }
    }
}

/// Builds the torrent of `files` (path, size) by Pirate Face's Model Packing Standard, so that it is the same torrent whoever
/// builds it. `read` feeds the content of one file to the given function.
pub fn pack(
    name: &str,
    files: &[(String, u64)],
    trackers: &[String],
    web: Option<&str>,
    mut read: impl FnMut(&str, &mut dyn FnMut(&[u8])) -> Result<()>,
) -> Result<Metainfo> {
    let mut sorted: Vec<&(String, u64)> = files.iter().collect();
    sorted.sort_by_key(|f| f.0.split('/').map(str::as_bytes).collect::<Vec<_>>());
    let piece = piece_length(files.iter().map(|f| f.1).sum());
    let padded = files.len() > 1;
    let bytes = |s: &str| Value::Bytes(s.as_bytes().to_vec());
    let dict = |items: Vec<(&str, Value)>| {
        Value::Dict(
            items
                .into_iter()
                .map(|(k, v)| (k.as_bytes().to_vec(), v))
                .collect(),
        )
    };
    let mut pieces = Vec::new();
    let mut list = Vec::new();
    let mut tree = BTreeMap::new();
    for (i, (path, size)) in sorted.iter().enumerate() {
        validate_rel_path(path)?;
        let mut h = FileHash {
            piece: piece as usize,
            at: 0,
            sha1: sha1::Sha1::new(),
            block: sha2::Sha256::new(),
            leaves: Vec::new(),
            roots: Vec::new(),
            len: 0,
        };
        read(path, &mut |d| h.feed(d, &mut pieces))?;
        if h.len != *size {
            return Err(err(format!("{path}: read {} bytes of {size}", h.len)));
        }
        let root = h.finish(padded, &mut pieces);
        let len = Value::Int(i64::try_from(*size).map_err(err)?);
        let mut leaf = vec![("length", len.clone())];
        if let Some(r) = root {
            leaf.push(("pieces root", Value::Bytes(r.to_vec())));
        }
        let mut node = &mut tree;
        for part in path.split('/') {
            let next = node
                .entry(part.as_bytes().to_vec())
                .or_insert_with(|| Value::Dict(BTreeMap::new()));
            let Value::Dict(d) = next else {
                unreachable!("only dictionaries are inserted")
            };
            node = d;
        }
        node.insert(Vec::new(), dict(leaf));
        let parts = path.split('/').map(bytes).collect();
        list.push(dict(vec![("length", len), ("path", Value::List(parts))]));
        let pad = (piece - size % piece) % piece;
        if padded && pad > 0 {
            let at = vec![bytes(".pad"), bytes(&format!("{}-{pad}", i + 1))];
            list.push(dict(vec![
                ("attr", bytes("p")),
                ("length", Value::Int(pad as i64)),
                ("path", Value::List(at)),
            ]));
        }
    }
    let info = dict(vec![
        ("file tree", Value::Dict(tree)),
        ("files", Value::List(list)),
        ("meta version", Value::Int(2)),
        ("name", bytes(name)),
        ("piece length", Value::Int(piece as i64)),
        ("pieces", Value::Bytes(pieces)),
    ]);
    let mut outer = vec![("info", info)];
    if let Some(t) = trackers.first() {
        outer.push(("announce", bytes(t)));
        let tiers = trackers
            .iter()
            .map(|t| Value::List(vec![bytes(t)]))
            .collect();
        outer.push(("announce-list", Value::List(tiers)));
    }
    if let Some(w) = web {
        outer.push(("url-list", Value::List(vec![bytes(w)])));
    }
    let mut raw = Vec::new();
    dict(outer).encode(&mut raw);
    Metainfo::parse(&raw)
}

/// The name of a repository's torrent at a commit, by the same standard.
pub fn pack_name(repo: &str, commit: &str) -> String {
    let short = commit.get(..12).unwrap_or(commit);
    format!("{}@{short}", repo.replacen('/', "--", 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_standards_own_example_gives_the_same_info_hash() {
        let content = |p: &str| {
            if p == "a/b" {
                vec![b'x'; 16385]
            } else {
                b"hello".to_vec()
            }
        };
        let name = pack_name(
            "unsloth/Qwen4-35B-A3B-GGUF",
            "3ef64303abd0e81681d257437fc35d1ab0d49519",
        );
        let files = [("a.txt".to_string(), 5), ("a/b".to_string(), 16385)];
        let tr = ["udp://t:1/announce".to_string()];
        let m = pack(&name, &files, &tr, Some("https://x/"), |p, f| {
            // in pieces of an odd size, as chunks are
            content(p).chunks(777).for_each(&mut *f);
            Ok(())
        })
        .unwrap();
        assert_eq!(m.infohash, "74315edc8eadb7c1473b4d10134190175f932a36");
        assert_eq!(m.files.len(), 2);
        assert_eq!((m.files[0].index, m.files[0].path.as_str()), (0, "a/b"));
        assert_eq!((m.files[1].index, m.files[1].size), (2, 5));
        assert_eq!(m.trackers, tr);
    }

    #[test]
    fn piece_lengths_follow_the_table() {
        for (total, want) in [
            (0, 18),
            (524_288_000, 18),
            (524_288_001, 19),
            (33_554_432_001, 25),
            (67_108_864_001, 26),
            (3_825_205_248_000, 26),
            (3_825_205_248_001, 27),
            (7_650_410_496_001, 28),
        ] {
            assert_eq!(piece_length(total), 1 << want, "{total}");
        }
    }

    #[test]
    fn hostile_files_are_refused_without_panicking() {
        let evil = |path: &str| {
            format!(
                "d4:infod5:filesld6:lengthi1e4:pathl{}:{path}eee4:name1:x12:piece lengthi16384e6:pieces20:{}ee",
                path.len(),
                "a".repeat(20)
            )
        };
        assert!(Metainfo::parse(evil("ok").as_bytes()).is_ok());
        for p in ["..", "/etc/passwd", "a/../../b"] {
            assert!(Metainfo::parse(evil(p).as_bytes()).is_err(), "{p}");
        }
        let deep = "l".repeat(100_000);
        for junk in [
            "",
            "d",
            "i5",
            "99999999999999999999:x",
            "d4:infoi1ee",
            "5:ab",
            deep.as_str(),
        ] {
            assert!(Metainfo::parse(junk.as_bytes()).is_err());
        }
    }
}
