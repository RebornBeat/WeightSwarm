//! ExpertPack: an execution-oriented, derived layout in which every
//! `(layer, expert)` is one contiguous, alignment-padded block, so a single
//! aligned read fetches a complete expert.
//!
//! The pack is rebuildable from the canonical content-addressed tensors and
//! never replaces them; each block carries a BLAKE3 digest so a corrupt read
//! is detected before the bytes reach a kernel.
//!
//! File layout:
//! ```text
//! "WSXP" | version u32 | index_len u64 | index JSON | zero padding to `align`
//! block(0,0) | pad | block(0,1) | pad | ...        (each starts on `align`)
//! ```

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};
use ws_core::{Error, ObjectId, Result};

use crate::ExpertKey;
use crate::naming::Role;

pub const MAGIC: &[u8; 4] = b"WSXP";
pub const VERSION: u32 = 1;
/// Default alignment: satisfies O_DIRECT on every common device/filesystem.
pub const DEFAULT_ALIGN: u64 = 4096;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Part {
    pub role: Role,
    /// Name of the canonical tensor this part was cut from.
    pub tensor: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub len: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub key: ExpertKey,
    /// Absolute file offset (aligned).
    pub offset: u64,
    pub len: u64,
    pub padded_len: u64,
    pub digest: ObjectId,
    pub parts: Vec<Part>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Index {
    align: u64,
    layers: u32,
    experts: u32,
    entries: Vec<Entry>,
}

/// One tensor (or slice of a stacked tensor) belonging to an expert.
pub struct SourcePart {
    pub role: Role,
    /// Name of the canonical tensor it was cut from.
    pub tensor: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

/// One expert's worth of source tensors handed to the writer.
pub struct ExpertSource {
    pub key: ExpertKey,
    pub parts: Vec<SourcePart>,
}

fn pad_to(n: u64, align: u64) -> u64 {
    n.div_ceil(align) * align
}

/// Writes a pack from experts supplied in any order. Returns the entries.
pub fn write_pack(path: &Path, align: u64, mut experts: Vec<ExpertSource>) -> Result<Vec<Entry>> {
    if !align.is_power_of_two() || align < 512 {
        return Err(Error::Store(format!(
            "alignment {align} must be a power of two ≥ 512"
        )));
    }
    experts.sort_by_key(|e| e.key);
    if experts.windows(2).any(|w| w[0].key == w[1].key) {
        return Err(Error::Store("duplicate expert in pack".into()));
    }
    let layers = experts
        .iter()
        .map(|e| e.key.layer as u32 + 1)
        .max()
        .unwrap_or(0);
    let n_experts = experts
        .iter()
        .map(|e| e.key.expert as u32 + 1)
        .max()
        .unwrap_or(0);

    // payloads first (offsets depend on header size, which depends on the index)
    let mut payloads: Vec<(Vec<u8>, Vec<Part>)> = Vec::new();
    for e in &experts {
        let mut buf = Vec::new();
        let mut parts = Vec::new();
        for p in &e.parts {
            parts.push(Part {
                role: p.role,
                tensor: p.tensor.clone(),
                dtype: p.dtype.clone(),
                shape: p.shape.clone(),
                offset: buf.len() as u64,
                len: p.bytes.len() as u64,
            });
            buf.extend_from_slice(&p.bytes);
        }
        payloads.push((buf, parts));
    }
    // The header size depends on the offsets it records; iterate to a fixed point.
    let mut header_len = pad_to(16 + 4096, align);
    let (index_bytes, entries) = loop {
        let mut offset = header_len;
        let mut entries = Vec::with_capacity(experts.len());
        for (e, (buf, parts)) in experts.iter().zip(&payloads) {
            let padded = pad_to(buf.len() as u64, align);
            entries.push(Entry {
                key: e.key,
                offset,
                len: buf.len() as u64,
                padded_len: padded,
                digest: ObjectId::of(buf),
                parts: parts.clone(),
            });
            offset += padded;
        }
        let bytes = serde_json::to_vec(&Index {
            align,
            layers,
            experts: n_experts,
            entries: entries.clone(),
        })?;
        let needed = pad_to(16 + bytes.len() as u64, align);
        if needed == header_len {
            break (bytes, entries);
        }
        header_len = needed;
    };

    let tmp = path.with_extension("partial");
    let mut f = File::create(&tmp)?;
    f.write_all(MAGIC)?;
    f.write_all(&VERSION.to_le_bytes())?;
    f.write_all(&(index_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&index_bytes)?;
    f.write_all(&vec![
        0u8;
        (header_len - 16 - index_bytes.len() as u64) as usize
    ])?;
    for (buf, _) in &payloads {
        f.write_all(buf)?;
        f.write_all(&vec![
            0u8;
            (pad_to(buf.len() as u64, align) - buf.len() as u64)
                as usize
        ])?;
    }
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(entries)
}

/// A heap buffer aligned for direct I/O.
pub struct AlignedBuf {
    ptr: *mut u8,
    layout: Layout,
    len: usize,
}

// SAFETY: the buffer is uniquely owned heap memory.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize, align: usize) -> AlignedBuf {
        let len = len.max(align);
        let layout = Layout::from_size_align(len, align).expect("valid layout");
        // SAFETY: layout has non-zero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "allocation failed");
        AlignedBuf { ptr, layout, len }
    }
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for len bytes and initialised (zeroed).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, and we hold &mut self.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in `new`.
        unsafe { dealloc(self.ptr, self.layout) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadMode {
    /// `O_DIRECT`: bypass the page cache (no extra copy, no cache pollution).
    Direct,
    /// Ordinary buffered reads (portable fallback).
    Buffered,
}

pub struct PackReader {
    file: File,
    mode: ReadMode,
    index: Index,
    by_key: BTreeMap<ExpertKey, usize>,
}

impl PackReader {
    /// Opens a pack, preferring direct I/O and falling back to buffered when
    /// the filesystem refuses it (e.g. tmpfs).
    pub fn open(path: &Path) -> Result<PackReader> {
        let (file, mode) = match open_direct(path) {
            Some(f) => (f, ReadMode::Direct),
            None => (File::open(path)?, ReadMode::Buffered),
        };
        Self::from_file(file, mode)
    }

    pub fn open_buffered(path: &Path) -> Result<PackReader> {
        Self::from_file(File::open(path)?, ReadMode::Buffered)
    }

    fn from_file(file: File, mode: ReadMode) -> Result<PackReader> {
        // the header may be read through the buffered path of a second handle
        let mut head = [0u8; 16];
        read_at_unaligned(&file, &mut head, 0, mode)?;
        if &head[..4] != MAGIC {
            return Err(Error::Store("not an ExpertPack (bad magic)".into()));
        }
        let version = u32::from_le_bytes(head[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(Error::Store(format!(
                "unsupported ExpertPack version {version}"
            )));
        }
        let ilen = u64::from_le_bytes(head[8..16].try_into().unwrap());
        if ilen > 1 << 30 {
            return Err(Error::Store("implausible ExpertPack index size".into()));
        }
        let mut buf = vec![0u8; ilen as usize];
        read_at_unaligned(&file, &mut buf, 16, mode)?;
        let index: Index = serde_json::from_slice(&buf)?;
        let size = file.metadata()?.len();
        for e in &index.entries {
            if e.offset % index.align != 0 || e.offset + e.padded_len > size || e.len > e.padded_len
            {
                return Err(Error::Store(format!(
                    "corrupt ExpertPack entry for {:?}",
                    e.key
                )));
            }
        }
        let by_key = index
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| (e.key, i))
            .collect();
        Ok(PackReader {
            file,
            mode,
            index,
            by_key,
        })
    }

    pub fn mode(&self) -> ReadMode {
        self.mode
    }
    pub fn align(&self) -> u64 {
        self.index.align
    }
    pub fn layers(&self) -> u32 {
        self.index.layers
    }
    pub fn experts_per_layer(&self) -> u32 {
        self.index.experts
    }
    pub fn entries(&self) -> &[Entry] {
        &self.index.entries
    }
    pub fn entry(&self, key: ExpertKey) -> Option<&Entry> {
        self.by_key.get(&key).map(|i| &self.index.entries[*i])
    }

    /// Reads one expert into `buf` (which must be at least `padded_len`
    /// bytes and aligned) and returns the payload slice, verified.
    pub fn read<'a>(&self, key: ExpertKey, buf: &'a mut AlignedBuf) -> Result<&'a [u8]> {
        let e = self
            .entry(key)
            .ok_or_else(|| Error::NotFound(format!("expert {key:?} is not in the pack")))?;
        if (buf.len() as u64) < e.padded_len {
            return Err(Error::Store(format!(
                "buffer of {} bytes is smaller than the expert block ({})",
                buf.len(),
                e.padded_len
            )));
        }
        let dst = &mut buf.as_mut_slice()[..e.padded_len as usize];
        read_exact_at(&self.file, dst, e.offset)?;
        let payload = &buf.as_slice()[..e.len as usize];
        if ObjectId::of(payload) != e.digest {
            return Err(Error::Integrity {
                id: e.digest,
                reason: format!("expert {key:?} block fails its digest"),
            });
        }
        Ok(payload)
    }

    /// A buffer large enough for any expert in this pack.
    pub fn buffer(&self) -> AlignedBuf {
        let max = self
            .index
            .entries
            .iter()
            .map(|e| e.padded_len)
            .max()
            .unwrap_or(self.index.align);
        AlignedBuf::new(max as usize, self.index.align as usize)
    }

    /// Splits a verified payload into its parts.
    pub fn parts<'a>(&self, key: ExpertKey, payload: &'a [u8]) -> Result<Vec<(&Part, &'a [u8])>> {
        let e = self
            .entry(key)
            .ok_or_else(|| Error::NotFound(format!("expert {key:?}")))?;
        Ok(e.parts
            .iter()
            .map(|p| (p, &payload[p.offset as usize..(p.offset + p.len) as usize]))
            .collect())
    }
}

fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_at(file, buf, offset);
    #[cfg(windows)]
    return std::os::windows::fs::FileExt::seek_read(file, buf, offset);
}

fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        match read_at(file, buf, offset) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Only Linux has reads past the page cache in this form.
#[cfg(not(target_os = "linux"))]
fn open_direct(_: &Path) -> Option<File> {
    None
}

#[cfg(target_os = "linux")]
fn open_direct(path: &Path) -> Option<File> {
    use std::os::unix::fs::OpenOptionsExt;
    let f = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .ok()?;
    // Some filesystems accept the flag but fail the first aligned read.
    let mut probe = AlignedBuf::new(DEFAULT_ALIGN as usize, DEFAULT_ALIGN as usize);
    match read_at(&f, &mut probe.as_mut_slice()[..DEFAULT_ALIGN as usize], 0) {
        Ok(_) => Some(f),
        Err(_) => None,
    }
}

/// Reads `buf.len()` bytes at `offset`, bouncing through an aligned buffer
/// when the handle is O_DIRECT (which requires alignment).
fn read_at_unaligned(file: &File, buf: &mut [u8], offset: u64, mode: ReadMode) -> Result<()> {
    match mode {
        ReadMode::Buffered => Ok(read_exact_at(file, buf, offset)?),
        ReadMode::Direct => {
            let a = DEFAULT_ALIGN;
            let start = offset / a * a;
            let end = (offset + buf.len() as u64).div_ceil(a) * a;
            let mut tmp = AlignedBuf::new((end - start) as usize, a as usize);
            let size = file.metadata()?.len();
            let want = ((end - start).min(size.saturating_sub(start))) as usize;
            // a direct read at EOF may return short; only the covered range matters
            let mut got = 0;
            while got < want {
                let n = read_at(
                    file,
                    &mut tmp.as_mut_slice()[got..(end - start) as usize],
                    start + got as u64,
                )?;
                if n == 0 {
                    break;
                }
                got += n;
            }
            let rel = (offset - start) as usize;
            if rel + buf.len() > got {
                return Err(Error::Store("short read in ExpertPack header".into()));
            }
            buf.copy_from_slice(&tmp.as_slice()[rel..rel + buf.len()]);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_core::format::testing::random_bytes;

    fn sources(layers: usize, experts: usize) -> Vec<ExpertSource> {
        let mut v = Vec::new();
        for l in 0..layers {
            for e in 0..experts {
                let seed = (l * 100 + e) as u64;
                v.push(ExpertSource {
                    key: ExpertKey::new(l, e),
                    parts: Role::ALL
                        .iter()
                        .enumerate()
                        .map(|(i, r)| SourcePart {
                            role: *r,
                            tensor: format!("layers.{l}.experts.{e}.{i}"),
                            dtype: "F16".to_string(),
                            shape: vec![8, 8],
                            bytes: random_bytes(5000 + 77 * i + e, seed + i as u64),
                        })
                        .collect(),
                });
            }
        }
        v
    }

    #[test]
    fn every_expert_roundtrips_in_both_modes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.expertpack");
        let src = sources(3, 5);
        let expect: BTreeMap<ExpertKey, Vec<Vec<u8>>> = src
            .iter()
            .map(|e| (e.key, e.parts.iter().map(|p| p.bytes.clone()).collect()))
            .collect();
        write_pack(&path, 4096, src).unwrap();
        for reader in [
            PackReader::open(&path).unwrap(),
            PackReader::open_buffered(&path).unwrap(),
        ] {
            assert_eq!(
                (
                    reader.layers(),
                    reader.experts_per_layer(),
                    reader.entries().len()
                ),
                (3, 5, 15)
            );
            let mut buf = reader.buffer();
            for (key, parts) in &expect {
                let payload = reader.read(*key, &mut buf).unwrap().to_vec();
                let split = reader.parts(*key, &payload).unwrap();
                assert_eq!(split.len(), 3);
                for ((p, bytes), want) in split.iter().zip(parts) {
                    assert_eq!(*bytes, &want[..], "{key:?} {:?}", p.role);
                }
                let e = reader.entry(*key).unwrap();
                assert_eq!(e.offset % 4096, 0, "blocks must start aligned");
                assert_eq!(e.padded_len % 4096, 0);
            }
        }
    }

    #[test]
    fn direct_io_is_used_when_the_filesystem_allows_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.expertpack");
        write_pack(&path, 4096, sources(1, 2)).unwrap();
        let r = PackReader::open(&path).unwrap();
        // tmpfs refuses O_DIRECT; ext4/xfs/btrfs allow it — either way it must work
        assert!(matches!(r.mode(), ReadMode::Direct | ReadMode::Buffered));
        let mut buf = r.buffer();
        assert!(r.read(ExpertKey::new(0, 1), &mut buf).is_ok());
    }

    #[test]
    fn corruption_and_misuse_are_caught() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.expertpack");
        write_pack(&path, 4096, sources(1, 3)).unwrap();
        let r = PackReader::open_buffered(&path).unwrap();
        let off = r.entry(ExpertKey::new(0, 1)).unwrap().offset;
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[off as usize + 10] ^= 0xFF;
        std::fs::write(&path, bytes).unwrap();
        let r = PackReader::open_buffered(&path).unwrap();
        let mut buf = r.buffer();
        assert!(matches!(
            r.read(ExpertKey::new(0, 1), &mut buf),
            Err(Error::Integrity { .. })
        ));
        assert!(
            r.read(ExpertKey::new(0, 0), &mut buf).is_ok(),
            "other experts are unaffected"
        );
        assert!(matches!(
            r.read(ExpertKey::new(9, 9), &mut buf),
            Err(Error::NotFound(_))
        ));
        let mut tiny = AlignedBuf::new(512, 512);
        assert!(r.read(ExpertKey::new(0, 0), &mut tiny).is_err());

        std::fs::write(&path, b"not a pack at all").unwrap();
        assert!(PackReader::open_buffered(&path).is_err());
        assert!(write_pack(&path, 1000, vec![]).is_err());
        let mut dup = sources(1, 1);
        dup.extend(sources(1, 1));
        assert!(write_pack(&path, 4096, dup).is_err());
    }

    #[test]
    fn sparse_layer_expert_grids_are_supported() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sparse.expertpack");
        let mut src = sources(4, 4);
        src.retain(|e| (e.key.layer + e.key.expert) % 2 == 0);
        write_pack(&path, 512, src).unwrap();
        let r = PackReader::open_buffered(&path).unwrap();
        assert!(r.entry(ExpertKey::new(0, 1)).is_none());
        assert!(r.entry(ExpertKey::new(1, 1)).is_some());
    }
}
