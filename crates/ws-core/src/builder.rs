//! Import: turn a model file or directory into a manifest plus chunk stream.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use crate::chunker::Chunker;
use crate::error::{Error, Result};
use crate::format::{self, ParsedFile};
use crate::id::ObjectId;
use crate::manifest::*;

/// Receives every chunk produced during import. Implementations must be
/// idempotent: the same id may arrive many times.
pub trait ChunkSink {
    fn put(&mut self, id: &ObjectId, data: &[u8]) -> Result<()>;
    /// A file begins; its chunks follow in order.
    fn begin_file(&mut self, _path: &str, _size: u64) -> Result<()> {
        Ok(())
    }
    /// All chunks of the file were put. An error here stops the import.
    fn end_file(&mut self, _path: &str) -> Result<()> {
        Ok(())
    }
}

/// Discards chunk bytes (index-only import).
pub struct NullSink;
impl ChunkSink for NullSink {
    fn put(&mut self, _: &ObjectId, _: &[u8]) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ImportOptions {
    pub name: String,
    pub revision: String,
    pub license: Option<String>,
    pub source: Option<String>,
    pub created_unix: u64,
    pub base: Option<BaseRef>,
}

/// A file that was read during import, with the facts needed to detect later
/// modification when it is used as a zero-copy chunk source.
#[derive(Clone, Debug)]
pub struct SourceFile {
    pub rel: String,
    pub abs: PathBuf,
    pub size: u64,
    pub mtime_ns: Option<u128>,
}

pub struct ImportResult {
    pub manifest: Manifest,
    pub files: Vec<SourceFile>,
}

pub fn mtime_ns(meta: &std::fs::Metadata) -> Option<u128> {
    meta.modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| d.as_nanos())
}

fn collect(dir: &Path, prefix: &str, out: &mut Vec<(String, PathBuf)>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().into_string().map_err(|n| {
            Error::bad_file(
                dir.display().to_string(),
                format!("non-UTF-8 file name {n:?}"),
            )
        })?;
        if name.starts_with('.') {
            continue;
        }
        let rel = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        let ft = entry.file_type()?;
        if ft.is_dir() {
            collect(&entry.path(), &rel, out)?;
        } else if ft.is_file() || (ft.is_symlink() && entry.path().is_file()) {
            out.push((rel, entry.path()));
        }
    }
    Ok(())
}

fn kind_of(rel: &str) -> FileKind {
    let lower = rel.to_ascii_lowercase();
    if lower.ends_with(".safetensors") {
        FileKind::Safetensors
    } else if lower.ends_with(".gguf") {
        FileKind::Gguf
    } else {
        FileKind::Opaque
    }
}

fn architecture_from_config(bytes: &[u8]) -> Option<Architecture> {
    let v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let obj = v.as_object()?;
    let mut arch = Architecture::default();
    for (k, val) in obj {
        if arch.parameters.len() >= 64 {
            break;
        }
        match val {
            serde_json::Value::String(s) if s.len() <= 256 => {
                arch.parameters.insert(k.clone(), s.clone());
            }
            serde_json::Value::Number(_) | serde_json::Value::Bool(_) => {
                arch.parameters.insert(k.clone(), val.to_string());
            }
            serde_json::Value::Array(a) if k == "architectures" => {
                if let Some(first) = a.first().and_then(|x| x.as_str()) {
                    arch.parameters
                        .insert("architecture".into(), first.to_string());
                }
            }
            _ => {}
        }
    }
    arch.family = obj
        .get("model_type")
        .and_then(|m| m.as_str())
        .map(str::to_string);
    Some(arch)
}

/// Something whose bytes can be read sequentially from any offset: a local file, or a remote object
/// fetched by range requests. Importing from one reads each byte once for chunking (plus the header
/// for tensor boundaries).
pub trait FileSource {
    fn size(&self) -> u64;
    /// A reader positioned at `offset`.
    fn open_at(&self, offset: u64) -> Result<Box<dyn Read + Send>>;
    /// Where the bytes live on this machine, with the modification time, when they do (enables zero-copy serving).
    fn local(&self) -> Option<(PathBuf, Option<u128>)> {
        None
    }
}

struct LocalFile(PathBuf);

/// A file on this machine as a source, whatever it is called here.
pub fn local_file(path: PathBuf) -> Box<dyn FileSource> {
    Box::new(LocalFile(path))
}

impl FileSource for LocalFile {
    fn size(&self) -> u64 {
        std::fs::metadata(&self.0).map(|m| m.len()).unwrap_or(0)
    }
    fn open_at(&self, offset: u64) -> Result<Box<dyn Read + Send>> {
        use std::io::Seek;
        let mut f = File::open(&self.0)?;
        f.seek(std::io::SeekFrom::Start(offset))?;
        Ok(Box::new(f))
    }
    fn local(&self) -> Option<(PathBuf, Option<u128>)> {
        Some((
            self.0.clone(),
            std::fs::metadata(&self.0).ok().and_then(|m| mtime_ns(&m)),
        ))
    }
}

pub fn import_path(
    path: &Path,
    opts: &ImportOptions,
    sink: &mut dyn ChunkSink,
) -> Result<ImportResult> {
    let meta = std::fs::metadata(path)?;
    let mut found: Vec<(String, PathBuf)> = Vec::new();
    if meta.is_dir() {
        collect(path, "", &mut found)?;
    } else {
        let name = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
            Error::bad_file(path.display().to_string(), "file name is not valid UTF-8")
        })?;
        found.push((name.to_string(), path.to_path_buf()));
    }
    if found.is_empty() {
        return Err(Error::bad_file(
            path.display().to_string(),
            "no importable files found",
        ));
    }
    found.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let sources: Vec<(String, Box<dyn FileSource>)> = found
        .into_iter()
        .map(|(rel, abs)| (rel, Box::new(LocalFile(abs)) as Box<dyn FileSource>))
        .collect();
    import_sources(&sources, opts, sink)
}

/// Imports a set of named byte sources (relative path → source) into a manifest, feeding every chunk to `sink`.
pub fn import_sources(
    found: &[(String, Box<dyn FileSource>)],
    opts: &ImportOptions,
    sink: &mut dyn ChunkSink,
) -> Result<ImportResult> {
    let mut found: Vec<&(String, Box<dyn FileSource>)> = found.iter().collect();
    found.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let mut files = Vec::new();
    let mut sources = Vec::new();
    let mut tensors = Vec::new();
    let mut architecture = Architecture::default();

    for (idx, (rel, src)) in found.iter().map(|f| (&f.0, &f.1)).enumerate() {
        validate_rel_path(rel)?;
        let size = src.size();
        let kind = kind_of(rel);
        let display = src
            .local()
            .map(|(p, _)| p.display().to_string())
            .unwrap_or_else(|| rel.clone());

        let parsed: Option<ParsedFile> = match kind {
            FileKind::Safetensors => Some(format::parse_safetensors(
                BufReader::new(src.open_at(0)?),
                size,
                &display,
            )?),
            FileKind::Gguf => Some(format::parse_gguf(
                BufReader::new(src.open_at(0)?),
                size,
                &display,
            )?),
            FileKind::Opaque => None,
        };

        sink.begin_file(rel, size)?;
        let mut file_hasher = blake3::Hasher::new();
        let mut chunks = Vec::new();
        let mut total = 0u64;
        for (start, end) in format::segment_bounds(size, parsed.as_ref()) {
            let mut chunker = Chunker::new(src.open_at(start)?.take(end - start));
            let mut seg_total = 0u64;
            while let Some(chunk) = chunker.next_chunk()? {
                let id = ObjectId::of(&chunk);
                sink.put(&id, &chunk)?;
                file_hasher.update(&chunk);
                seg_total += chunk.len() as u64;
                chunks.push(ChunkRef {
                    id,
                    len: chunk.len() as u32,
                });
            }
            if seg_total != end - start {
                return Err(Error::bad_file(
                    display,
                    "file changed while it was being imported",
                ));
            }
            total += seg_total;
        }
        if total != size {
            return Err(Error::bad_file(
                display,
                "file changed while it was being imported",
            ));
        }
        sink.end_file(rel)?;
        if src.local().is_some() {
            let mut probe = [0u8; 1];
            if src.open_at(size)?.read(&mut probe)? != 0 {
                return Err(Error::bad_file(
                    display,
                    "file grew while it was being imported",
                ));
            }
        }

        let mut metadata = BTreeMap::new();
        if let Some(p) = &parsed {
            metadata = p.metadata.clone();
            for t in &p.tensors {
                tensors.push(TensorEntry {
                    name: t.name.clone(),
                    file: idx as u32,
                    offset: t.offset,
                    len: t.len,
                    dtype: t.dtype.clone(),
                    shape: t.shape.clone(),
                    quant: t.quant.clone(),
                });
            }
            if architecture.family.is_none() {
                architecture.family = p.family.clone();
            }
        }
        if rel == "config.json"
            && size <= 1 << 20
            && let Some(a) = architecture_from_config(&{
                let mut buf = Vec::new();
                src.open_at(0)?.take(size).read_to_end(&mut buf)?;
                buf
            })
        {
            architecture.family = a.family.or(architecture.family.take());
            architecture.parameters.extend(a.parameters);
        }

        files.push(FileEntry {
            path: rel.clone(),
            kind,
            size,
            blake3: file_hasher.finalize().into(),
            chunks,
            metadata,
        });
        if let Some((abs, mtime)) = src.local() {
            sources.push(SourceFile {
                rel: rel.clone(),
                abs,
                size,
                mtime_ns: mtime,
            });
        }
    }

    // A tensor name may legitimately repeat across shards only if it is a bug;
    // make that a hard error rather than silently picking one.
    let manifest = Manifest {
        schema: SCHEMA_VERSION,
        name: opts.name.clone(),
        revision: opts.revision.clone(),
        license: opts.license.clone(),
        architecture,
        base: opts.base.clone(),
        files,
        tensors,
        provenance: Provenance {
            source: opts.source.clone(),
            tool: format!("weightswarm/{}", env!("CARGO_PKG_VERSION")),
            created_unix: opts.created_unix,
        },
    };
    manifest.validate()?;
    Ok(ImportResult {
        manifest,
        files: sources,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::testing::*;
    use std::collections::HashMap;

    struct MemSink(HashMap<ObjectId, Vec<u8>>);
    impl ChunkSink for MemSink {
        fn put(&mut self, id: &ObjectId, data: &[u8]) -> Result<()> {
            self.0.insert(*id, data.to_vec());
            Ok(())
        }
    }

    fn opts() -> ImportOptions {
        ImportOptions {
            name: "demo".into(),
            revision: "1".into(),
            license: None,
            source: None,
            created_unix: 42,
            base: None,
        }
    }

    fn fixture(dir: &Path) {
        let big = StTensor {
            name: "big",
            dtype: "F16",
            shape: vec![1_500_000],
            data: random_bytes(3_000_000, 1),
        };
        let small = StTensor {
            name: "small",
            dtype: "F32",
            shape: vec![16],
            data: random_bytes(64, 2),
        };
        std::fs::write(
            dir.join("model.safetensors"),
            safetensors(&[big, small], &[("format", "pt")]),
        )
        .unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"llama","num_hidden_layers":2,"architectures":["LlamaForCausalLM"],"nested":{"x":1}}"#).unwrap();
        std::fs::create_dir(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub/tokenizer.json"), b"{}").unwrap();
        std::fs::create_dir(dir.join(".cache")).unwrap();
        std::fs::write(dir.join(".cache/ignored"), b"x").unwrap();
    }

    #[test]
    fn import_directory_is_deterministic_and_complete() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path());
        let mut s1 = MemSink(HashMap::new());
        let r1 = import_path(dir.path(), &opts(), &mut s1).unwrap();
        let mut s2 = MemSink(HashMap::new());
        let r2 = import_path(dir.path(), &opts(), &mut s2).unwrap();
        assert_eq!(
            r1.manifest.root_id().unwrap(),
            r2.manifest.root_id().unwrap()
        );

        let m = &r1.manifest;
        let paths: Vec<_> = m.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            ["config.json", "model.safetensors", "sub/tokenizer.json"]
        );
        assert_eq!(m.architecture.family.as_deref(), Some("llama"));
        assert_eq!(m.architecture.parameters["num_hidden_layers"], "2");
        assert_eq!(
            m.architecture.parameters["architecture"],
            "LlamaForCausalLM"
        );
        assert_eq!(m.tensors.len(), 2);

        // every chunk the manifest references was delivered, and hashes match
        for c in m.chunk_ids() {
            let data = &s1.0[&c.id];
            assert_eq!(data.len(), c.len as usize);
            assert_eq!(ObjectId::of(data), c.id);
        }
        // reassembling a file from chunks reproduces the original bytes + hash
        let f = &m.files[1];
        let mut rebuilt = Vec::new();
        for c in &f.chunks {
            rebuilt.extend_from_slice(&s1.0[&c.id]);
        }
        assert_eq!(
            rebuilt,
            std::fs::read(dir.path().join("model.safetensors")).unwrap()
        );
        assert_eq!(ObjectId::of(&rebuilt), f.blake3);
    }

    #[test]
    fn tensors_start_and_end_on_chunk_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path());
        let r = import_path(dir.path(), &opts(), &mut NullSink).unwrap();
        let m = &r.manifest;
        let idx = ManifestIndex::new(m);
        for t in &m.tensors {
            let spans = idx.spans(m, t.file as usize, t.offset, t.len).unwrap();
            assert_eq!(
                spans.first().unwrap().skip,
                0,
                "{} starts mid-chunk",
                t.name
            );
            let last = spans.last().unwrap();
            assert_eq!(
                last.skip + last.take,
                last.chunk_len,
                "{} ends mid-chunk",
                t.name
            );
        }
    }

    #[test]
    fn identical_tensors_dedupe_across_models() {
        let dir = tempfile::tempdir().unwrap();
        let shared = random_bytes(2_000_000, 9);
        let mk = |other_seed: u64| {
            let a = StTensor {
                name: "shared",
                dtype: "U8",
                shape: vec![2_000_000],
                data: shared.clone(),
            };
            let b = StTensor {
                name: "own",
                dtype: "U8",
                shape: vec![500_000],
                data: random_bytes(500_000, other_seed),
            };
            safetensors(&[a, b], &[])
        };
        std::fs::create_dir(dir.path().join("a")).unwrap();
        std::fs::create_dir(dir.path().join("b")).unwrap();
        std::fs::write(dir.path().join("a/m.safetensors"), mk(1)).unwrap();
        std::fs::write(dir.path().join("b/m.safetensors"), mk(2)).unwrap();
        let ma = import_path(&dir.path().join("a"), &opts(), &mut NullSink)
            .unwrap()
            .manifest;
        let mb = import_path(&dir.path().join("b"), &opts(), &mut NullSink)
            .unwrap()
            .manifest;
        let (ia, ib) = (ma.unique_chunk_ids(), mb.unique_chunk_ids());
        let shared_chunks = ia.intersection(&ib).count();
        let shared_tensor_chunks = {
            let idx = ManifestIndex::new(&ma);
            let t = ma.tensor("shared").unwrap();
            idx.spans(&ma, 0, t.offset, t.len).unwrap().len()
        };
        assert!(
            shared_chunks >= shared_tensor_chunks,
            "shared tensor must dedupe fully"
        );
    }

    #[test]
    fn imports_single_gguf_file() {
        let dir = tempfile::tempdir().unwrap();
        let t = GgufTensor {
            name: "w",
            ggml_type: 12,
            dims: vec![512],
            data: random_bytes(288, 5),
        };
        let p = dir.path().join("m.gguf");
        std::fs::write(
            &p,
            gguf(&[t], &[("general.architecture", "qwen2")], &[], 32),
        )
        .unwrap();
        let r = import_path(&p, &opts(), &mut NullSink).unwrap();
        assert_eq!(r.manifest.architecture.family.as_deref(), Some("qwen2"));
        assert_eq!(r.manifest.tensors[0].quant.as_deref(), Some("Q4_K"));
        assert_eq!(r.manifest.files[0].kind, FileKind::Gguf);
    }

    #[test]
    fn malformed_model_file_fails_loudly() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("broken.safetensors"), b"not a model").unwrap();
        assert!(import_path(dir.path(), &opts(), &mut NullSink).is_err());
    }

    #[test]
    fn empty_directory_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        assert!(import_path(dir.path(), &opts(), &mut NullSink).is_err());
    }
}
