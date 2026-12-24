//! Parsers for the model container formats WeightSwarm understands natively.
//! Both parsers are streaming (`Read` only), bounds-check every length against
//! the file size before allocating, and never trust offsets from the file.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read};

use crate::error::{Error, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedTensor {
    pub name: String,
    pub offset: u64,
    pub len: u64,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub quant: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct ParsedFile {
    /// Tensors sorted by offset.
    pub tensors: Vec<ParsedTensor>,
    pub metadata: BTreeMap<String, String>,
    pub family: Option<String>,
    /// Extra structural boundaries (end of header, start of tensor data).
    pub boundaries: Vec<u64>,
}

/// Cut points that make every tensor start and end on a chunk boundary, so
/// identical tensors in different files deduplicate exactly.
pub fn segment_bounds(size: u64, parsed: Option<&ParsedFile>) -> Vec<(u64, u64)> {
    let mut points = BTreeSet::new();
    points.insert(0);
    points.insert(size);
    if let Some(p) = parsed {
        for b in &p.boundaries {
            points.insert((*b).min(size));
        }
        for t in &p.tensors {
            points.insert(t.offset.min(size));
            points.insert((t.offset + t.len).min(size));
        }
    }
    let pts: Vec<u64> = points.into_iter().collect();
    pts.windows(2).map(|w| (w[0], w[1])).collect()
}

// ───────────────────────────── safetensors ─────────────────────────────

const MAX_ST_HEADER: u64 = 100 * 1024 * 1024;

fn st_dtype_size(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "F64" | "I64" | "U64" | "C64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" => 1,
        _ => return None,
    })
}

pub fn parse_safetensors<R: Read>(mut r: R, size: u64, path: &str) -> Result<ParsedFile> {
    let bad = |why: String| Error::bad_file(path, why);
    if size < 8 {
        return Err(bad("file shorter than the 8-byte header length".into()));
    }
    let mut len_buf = [0u8; 8];
    r.read_exact(&mut len_buf)?;
    let hlen = u64::from_le_bytes(len_buf);
    if hlen > MAX_ST_HEADER || hlen.checked_add(8).is_none_or(|e| e > size) {
        return Err(bad(format!("implausible header length {hlen}")));
    }
    let mut header = vec![0u8; hlen as usize];
    r.read_exact(&mut header)?;
    let value: serde_json::Value =
        serde_json::from_slice(&header).map_err(|e| bad(format!("header is not JSON: {e}")))?;
    let obj = value
        .as_object()
        .ok_or_else(|| bad("header is not a JSON object".into()))?;

    let data_start = 8 + hlen;
    let data_len = size - data_start;
    let mut parsed = ParsedFile {
        boundaries: vec![data_start],
        ..Default::default()
    };
    for (k, v) in obj {
        if k == "__metadata__" {
            let m = v
                .as_object()
                .ok_or_else(|| bad("__metadata__ is not an object".into()))?;
            for (mk, mv) in m {
                let s = match mv {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                parsed.metadata.insert(mk.clone(), s);
            }
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(|d| d.as_str())
            .ok_or_else(|| bad(format!("tensor '{k}' lacks dtype")))?
            .to_string();
        let shape: Vec<u64> = v
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| bad(format!("tensor '{k}' lacks shape")))?
            .iter()
            .map(|d| {
                d.as_u64()
                    .ok_or_else(|| bad(format!("tensor '{k}' has a non-integer dimension")))
            })
            .collect::<Result<_>>()?;
        let offs = v
            .get("data_offsets")
            .and_then(|s| s.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| bad(format!("tensor '{k}' lacks data_offsets")))?;
        let (b, e) = match (offs[0].as_u64(), offs[1].as_u64()) {
            (Some(b), Some(e)) if b <= e && e <= data_len => (b, e),
            _ => return Err(bad(format!("tensor '{k}' has invalid data_offsets"))),
        };
        if let Some(sz) = st_dtype_size(&dtype) {
            let elems = shape.iter().try_fold(1u64, |a, d| a.checked_mul(*d));
            match elems.and_then(|n| n.checked_mul(sz)) {
                Some(expect) if expect == e - b => {}
                _ => {
                    return Err(bad(format!(
                        "tensor '{k}': shape/dtype imply a different byte length than data_offsets"
                    )));
                }
            }
        }
        parsed.tensors.push(ParsedTensor {
            name: k.clone(),
            offset: data_start + b,
            len: e - b,
            dtype,
            shape,
            quant: None,
        });
    }
    parsed
        .tensors
        .sort_by(|a, b| (a.offset, &a.name).cmp(&(b.offset, &b.name)));
    // The spec requires a gapless, non-overlapping cover of the data region.
    let mut expect = data_start;
    for t in &parsed.tensors {
        if t.offset != expect {
            return Err(bad(format!(
                "tensor '{}' leaves a gap or overlaps (offset {}, expected {expect})",
                t.name, t.offset
            )));
        }
        expect = t.offset + t.len;
    }
    if expect != size {
        return Err(bad(format!(
            "tensor data ends at {expect} but file is {size} bytes"
        )));
    }
    parsed.family = None;
    Ok(parsed)
}

// ─────────────────────────────────── GGUF ───────────────────────────────

struct GgmlType {
    name: &'static str,
    block: u64,
    bytes: u64,
    quantised: bool,
}

fn ggml_type(id: u32) -> Option<GgmlType> {
    let (name, block, bytes, quantised) = match id {
        0 => ("F32", 1, 4, false),
        1 => ("F16", 1, 2, false),
        2 => ("Q4_0", 32, 18, true),
        3 => ("Q4_1", 32, 20, true),
        6 => ("Q5_0", 32, 22, true),
        7 => ("Q5_1", 32, 24, true),
        8 => ("Q8_0", 32, 34, true),
        9 => ("Q8_1", 32, 36, true),
        10 => ("Q2_K", 256, 84, true),
        11 => ("Q3_K", 256, 110, true),
        12 => ("Q4_K", 256, 144, true),
        13 => ("Q5_K", 256, 176, true),
        14 => ("Q6_K", 256, 210, true),
        15 => ("Q8_K", 256, 292, true),
        16 => ("IQ2_XXS", 256, 66, true),
        17 => ("IQ2_XS", 256, 74, true),
        18 => ("IQ3_XXS", 256, 98, true),
        19 => ("IQ1_S", 256, 50, true),
        20 => ("IQ4_NL", 32, 18, true),
        21 => ("IQ3_S", 256, 110, true),
        22 => ("IQ2_S", 256, 82, true),
        23 => ("IQ4_XS", 256, 136, true),
        24 => ("I8", 1, 1, false),
        25 => ("I16", 1, 2, false),
        26 => ("I32", 1, 4, false),
        27 => ("I64", 1, 8, false),
        28 => ("F64", 1, 8, false),
        29 => ("IQ1_M", 256, 56, true),
        30 => ("BF16", 1, 2, false),
        _ => return None,
    };
    Some(GgmlType {
        name,
        block,
        bytes,
        quantised,
    })
}

struct Reader<R> {
    r: R,
    pos: u64,
    size: u64,
    path: String,
}

impl<R: Read> Reader<R> {
    fn bad(&self, why: impl Into<String>) -> Error {
        Error::bad_file(&self.path, why.into())
    }
    fn exact(&mut self, buf: &mut [u8]) -> Result<()> {
        if self.pos + buf.len() as u64 > self.size {
            return Err(self.bad("unexpected end of file in header"));
        }
        self.r.read_exact(buf)?;
        self.pos += buf.len() as u64;
        Ok(())
    }
    fn u8(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.exact(&mut b)?;
        Ok(b[0])
    }
    fn u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn skip(&mut self, n: u64) -> Result<()> {
        if self.pos.checked_add(n).is_none_or(|e| e > self.size) {
            return Err(self.bad("value extends past end of file"));
        }
        let copied = io::copy(&mut (&mut self.r).take(n), &mut io::sink())?;
        if copied != n {
            return Err(self.bad("unexpected end of file in header"));
        }
        self.pos += n;
        Ok(())
    }
    fn string(&mut self, keep: bool) -> Result<Option<String>> {
        let n = self.u64()?;
        if self.pos.checked_add(n).is_none_or(|e| e > self.size) {
            return Err(self.bad("string extends past end of file"));
        }
        if !keep {
            self.skip(n)?;
            return Ok(None);
        }
        let mut buf = vec![0u8; n as usize];
        self.exact(&mut buf)?;
        Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
    }
}

fn scalar_size(t: u32) -> Option<u64> {
    Some(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

/// Metadata key, set to `"row-major"`, of GGUF files that keep a Hugging Face checkpoint's tensor names (`quantize` writes
/// them): their shapes are listed the way safetensors lists them, slowest dimension first.
pub const LAYOUT: &str = "weightswarm.layout";
/// Start of the metadata keys that hold the text files of the original checkpoint (`…config.json`, `…tokenizer.json`).
pub const EMBEDDED_FILE: &str = "weightswarm.file.";

const MAX_KEPT_STRING: usize = 512;
const MAX_KEPT_ENTRIES: usize = 256;

/// Reads one metadata value; returns a printable form for scalars/strings.
fn read_value<R: Read>(r: &mut Reader<R>, t: u32, depth: u32) -> Result<Option<String>> {
    match t {
        8 => {
            let n = r.u64()?;
            // un-read the length: simpler to handle inline
            if r.pos.checked_add(n).is_none_or(|e| e > r.size) {
                return Err(r.bad("string extends past end of file"));
            }
            if n as usize <= MAX_KEPT_STRING {
                let mut buf = vec![0u8; n as usize];
                r.exact(&mut buf)?;
                Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
            } else {
                r.skip(n)?;
                Ok(None)
            }
        }
        9 => {
            if depth >= 4 {
                return Err(r.bad("metadata arrays nested too deeply"));
            }
            let et = r.u32()?;
            let n = r.u64()?;
            if let Some(sz) = scalar_size(et) {
                let total = n
                    .checked_mul(sz)
                    .ok_or_else(|| r.bad("array length overflow"))?;
                r.skip(total)?;
            } else {
                // each element needs at least 8 bytes (string length / array header)
                if n > (r.size - r.pos) / 8 + 1 {
                    return Err(r.bad("array element count exceeds file size"));
                }
                for _ in 0..n {
                    if et == 8 {
                        r.string(false)?;
                    } else {
                        read_value(r, et, depth + 1)?;
                    }
                }
            }
            Ok(None)
        }
        0 => Ok(Some(r.u8()?.to_string())),
        1 => Ok(Some((r.u8()? as i8).to_string())),
        2 => {
            let mut b = [0u8; 2];
            r.exact(&mut b)?;
            Ok(Some(u16::from_le_bytes(b).to_string()))
        }
        3 => {
            let mut b = [0u8; 2];
            r.exact(&mut b)?;
            Ok(Some(i16::from_le_bytes(b).to_string()))
        }
        4 => Ok(Some(r.u32()?.to_string())),
        5 => Ok(Some((r.u32()? as i32).to_string())),
        6 => Ok(Some(f32::from_bits(r.u32()?).to_string())),
        7 => Ok(Some((r.u8()? != 0).to_string())),
        10 => Ok(Some(r.u64()?.to_string())),
        11 => Ok(Some((r.u64()? as i64).to_string())),
        12 => Ok(Some(f64::from_bits(r.u64()?).to_string())),
        other => Err(r.bad(format!("unknown metadata value type {other}"))),
    }
}

pub fn parse_gguf<R: Read>(r: R, size: u64, path: &str) -> Result<ParsedFile> {
    let mut r = Reader {
        r,
        pos: 0,
        size,
        path: path.to_string(),
    };
    let mut magic = [0u8; 4];
    r.exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(r.bad("missing GGUF magic"));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(r.bad(format!("unsupported GGUF version {version}")));
    }
    let tensor_count = r.u64()?;
    let kv_count = r.u64()?;
    // Every tensor info is at least 24 bytes and every kv at least 12.
    if tensor_count > size / 24 || kv_count > size / 12 {
        return Err(r.bad("tensor/metadata counts exceed file size"));
    }

    let mut parsed = ParsedFile::default();
    let mut alignment: u64 = 32;
    for _ in 0..kv_count {
        let key = r.string(true)?.unwrap_or_default();
        let t = r.u32()?;
        let val = read_value(&mut r, t, 0)?;
        if let Some(v) = val {
            if key == "general.alignment" {
                alignment = v
                    .parse::<u64>()
                    .ok()
                    .filter(|a| *a > 0 && a.is_power_of_two())
                    .ok_or_else(|| r.bad("invalid general.alignment"))?;
            }
            if key == "general.architecture" {
                parsed.family = Some(v.clone());
            }
            if parsed.metadata.len() < MAX_KEPT_ENTRIES {
                parsed.metadata.insert(key, v);
            }
        }
    }

    let row_major = parsed
        .metadata
        .get(LAYOUT)
        .is_some_and(|l| l == "row-major");

    struct Info {
        name: String,
        dims: Vec<u64>,
        ty: u32,
        off: u64,
    }
    let mut infos = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = r.string(true)?.unwrap_or_default();
        let n_dims = r.u32()?;
        if n_dims > 8 {
            return Err(r.bad(format!("tensor '{name}' has {n_dims} dimensions")));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(r.u64()?);
        }
        if row_major {
            dims.reverse();
        }
        let ty = r.u32()?;
        let off = r.u64()?;
        infos.push(Info {
            name,
            dims,
            ty,
            off,
        });
    }

    let data_start = r.pos.div_ceil(alignment) * alignment;
    if data_start > size {
        return Err(r.bad("tensor data region starts past end of file"));
    }
    parsed.boundaries.push(r.pos.min(size));
    parsed.boundaries.push(data_start);

    infos.sort_by(|a, b| (a.off, &a.name).cmp(&(b.off, &b.name)));
    for i in 0..infos.len() {
        let info = &infos[i];
        let abs = data_start
            .checked_add(info.off)
            .filter(|a| *a <= size)
            .ok_or_else(|| r.bad(format!("tensor '{}' offset past end of file", info.name)))?;
        let limit = infos
            .get(i + 1)
            .map_or(Some(size), |n| data_start.checked_add(n.off))
            .unwrap_or(u64::MAX)
            .min(size);
        let ty = ggml_type(info.ty);
        let (len, dtype, quant) = match &ty {
            Some(t) => {
                let elems = info
                    .dims
                    .iter()
                    .try_fold(1u64, |a, d| a.checked_mul(*d))
                    .ok_or_else(|| {
                        r.bad(format!("tensor '{}' element count overflows", info.name))
                    })?;
                if elems % t.block != 0 {
                    return Err(r.bad(format!(
                        "tensor '{}' has {elems} elements, not a multiple of block size {}",
                        info.name, t.block
                    )));
                }
                let len = (elems / t.block)
                    .checked_mul(t.bytes)
                    .ok_or_else(|| r.bad(format!("tensor '{}' size overflows", info.name)))?;
                (
                    len,
                    t.name.to_string(),
                    t.quantised.then(|| t.name.to_string()),
                )
            }
            None => (
                limit.saturating_sub(abs),
                format!("ggml_type_{}", info.ty),
                None,
            ),
        };
        if abs.checked_add(len).is_none_or(|e| e > limit) {
            return Err(r.bad(format!(
                "tensor '{}' overlaps its neighbour or the end of file",
                info.name
            )));
        }
        parsed.tensors.push(ParsedTensor {
            name: info.name.clone(),
            offset: abs,
            len,
            dtype,
            shape: info.dims.clone(),
            quant,
        });
    }
    Ok(parsed)
}

/// Synthetic file writers for tests (also exported with the `testing` feature
/// so dependent crates can build fixtures).
/// One tensor to write with [`safetensors`].
pub struct StTensor<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: Vec<u64>,
    pub data: Vec<u8>,
}

/// The bytes of a safetensors file.
pub fn safetensors(tensors: &[StTensor<'_>], metadata: &[(&str, &str)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        let m: serde_json::Map<String, serde_json::Value> = metadata
            .iter()
            .map(|(k, v)| (k.to_string(), serde_json::Value::String(v.to_string())))
            .collect();
        header.insert("__metadata__".into(), m.into());
    }
    let mut off = 0u64;
    for t in tensors {
        header.insert(
            t.name.into(),
            serde_json::json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [off, off + t.data.len() as u64]}),
        );
        off += t.data.len() as u64;
    }
    let hjson = serde_json::to_vec(&header).unwrap();
    let mut out = (hjson.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&hjson);
    for t in tensors {
        out.extend_from_slice(&t.data);
    }
    out
}

#[cfg(any(test, feature = "testing"))]
pub mod testing {
    use std::collections::BTreeMap;

    pub fn random_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    pub use super::{StTensor, safetensors};

    pub struct GgufTensor<'a> {
        pub name: &'a str,
        pub ggml_type: u32,
        pub dims: Vec<u64>,
        pub data: Vec<u8>,
    }

    fn gstr(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    /// `kv`: (key, value) with value either a string or u32.
    pub fn gguf(
        tensors: &[GgufTensor<'_>],
        strings: &[(&str, &str)],
        u32s: &[(&str, u32)],
        alignment: u64,
    ) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let extra_array = 1u64; // one string-array entry to exercise array skipping
        out.extend_from_slice(
            &((strings.len() + u32s.len()) as u64 + 1 + extra_array).to_le_bytes(),
        );
        for (k, v) in strings {
            gstr(&mut out, k);
            out.extend_from_slice(&8u32.to_le_bytes());
            gstr(&mut out, v);
        }
        for (k, v) in u32s {
            gstr(&mut out, k);
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        gstr(&mut out, "general.alignment");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(alignment as u32).to_le_bytes());
        gstr(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&3u64.to_le_bytes());
        for t in ["<s>", "</s>", "hello"] {
            gstr(&mut out, t);
        }
        let mut offsets = BTreeMap::new();
        let mut cur = 0u64;
        for (i, t) in tensors.iter().enumerate() {
            offsets.insert(i, cur);
            cur += (t.data.len() as u64).div_ceil(alignment) * alignment;
        }
        for (i, t) in tensors.iter().enumerate() {
            gstr(&mut out, t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&offsets[&i].to_le_bytes());
        }
        let pad = (out.len() as u64).div_ceil(alignment) * alignment - out.len() as u64;
        out.extend(std::iter::repeat_n(0u8, pad as usize));
        for t in tensors {
            out.extend_from_slice(&t.data);
            let pad = (t.data.len() as u64).div_ceil(alignment) * alignment - t.data.len() as u64;
            out.extend(std::iter::repeat_n(0u8, pad as usize));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    #[test]
    fn safetensors_roundtrip() {
        let a = StTensor {
            name: "a",
            dtype: "F16",
            shape: vec![4, 4],
            data: random_bytes(32, 1),
        };
        let b = StTensor {
            name: "b",
            dtype: "F32",
            shape: vec![8],
            data: random_bytes(32, 2),
        };
        let file = safetensors(&[a, b], &[("format", "pt")]);
        let p = parse_safetensors(&file[..], file.len() as u64, "t").unwrap();
        assert_eq!(p.tensors.len(), 2);
        assert_eq!(p.tensors[0].name, "a");
        assert_eq!(p.tensors[0].len, 32);
        assert_eq!(p.metadata["format"], "pt");
        let segs = segment_bounds(file.len() as u64, Some(&p));
        assert_eq!(segs.len(), 3); // header, a, b
        assert_eq!(segs.last().unwrap().1, file.len() as u64);
        assert_eq!(segs.windows(2).filter(|w| w[0].1 != w[1].0).count(), 0);
    }

    #[test]
    fn safetensors_rejects_corruption() {
        let t = StTensor {
            name: "a",
            dtype: "F32",
            shape: vec![2],
            data: random_bytes(8, 1),
        };
        let file = safetensors(&[t], &[]);
        // truncated file
        assert!(parse_safetensors(&file[..file.len() - 1], file.len() as u64 - 1, "t").is_err());
        // wild header length
        let mut bad = file.clone();
        bad[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(parse_safetensors(&bad[..], bad.len() as u64, "t").is_err());
        // shape inconsistent with byte length
        let t = StTensor {
            name: "a",
            dtype: "F32",
            shape: vec![3],
            data: random_bytes(8, 1),
        };
        let file = safetensors(&[t], &[]);
        assert!(parse_safetensors(&file[..], file.len() as u64, "t").is_err());
        // trailing garbage
        let t = StTensor {
            name: "a",
            dtype: "F32",
            shape: vec![2],
            data: random_bytes(8, 1),
        };
        let mut file = safetensors(&[t], &[]);
        file.push(0);
        assert!(parse_safetensors(&file[..], file.len() as u64, "t").is_err());
    }

    #[test]
    fn gguf_roundtrip() {
        // Q8_0: 32 elems per 34-byte block -> 64 elems = 68 bytes
        let q = GgufTensor {
            name: "blk.0.attn",
            ggml_type: 8,
            dims: vec![64],
            data: random_bytes(68, 3),
        };
        let f = GgufTensor {
            name: "norm",
            ggml_type: 0,
            dims: vec![4],
            data: random_bytes(16, 4),
        };
        let file = gguf(
            &[q, f],
            &[("general.architecture", "llama")],
            &[("llama.block_count", 2)],
            32,
        );
        let p = parse_gguf(&file[..], file.len() as u64, "t").unwrap();
        assert_eq!(p.family.as_deref(), Some("llama"));
        assert_eq!(p.metadata["llama.block_count"], "2");
        assert_eq!(p.tensors.len(), 2);
        let q = p.tensors.iter().find(|t| t.name == "blk.0.attn").unwrap();
        assert_eq!(
            (q.len, q.dtype.as_str(), q.quant.as_deref()),
            (68, "Q8_0", Some("Q8_0"))
        );
        let n = p.tensors.iter().find(|t| t.name == "norm").unwrap();
        assert_eq!((n.len, n.quant.clone()), (16, None));
        assert_eq!(q.offset % 32, 0);
        assert!(!p.metadata.contains_key("tokenizer.ggml.tokens"));
    }

    #[test]
    fn gguf_rejects_corruption() {
        let t = GgufTensor {
            name: "x",
            ggml_type: 0,
            dims: vec![4],
            data: random_bytes(16, 1),
        };
        let file = gguf(&[t], &[("general.architecture", "llama")], &[], 32);
        let mut bad = file.clone();
        bad[0] = b'X';
        assert!(parse_gguf(&bad[..], bad.len() as u64, "t").is_err());
        assert!(parse_gguf(&file[..40], 40, "t").is_err());
        // tensor claims more data than the file has
        let t = GgufTensor {
            name: "x",
            ggml_type: 0,
            dims: vec![1 << 20],
            data: random_bytes(16, 1),
        };
        let file = gguf(&[t], &[], &[], 32);
        assert!(parse_gguf(&file[..], file.len() as u64, "t").is_err());
        // absurd counts must not allocate
        let mut huge = b"GGUF".to_vec();
        huge.extend_from_slice(&3u32.to_le_bytes());
        huge.extend_from_slice(&u64::MAX.to_le_bytes());
        huge.extend_from_slice(&0u64.to_le_bytes());
        assert!(parse_gguf(&huge[..], huge.len() as u64, "t").is_err());
    }
}

#[cfg(test)]
mod fuzz_tests {
    use super::testing::*;
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn mutate(input: &[u8], s: &mut u64) -> Vec<u8> {
        let mut v = input.to_vec();
        for _ in 0..1 + (xorshift(s) % 5) as usize {
            let at = (xorshift(s) % v.len().max(1) as u64) as usize;
            match xorshift(s) % 4 {
                0 => v[at] ^= 1 << (xorshift(s) % 8),
                1 => v[at] = xorshift(s) as u8,
                2 => v.truncate(at.max(1)),
                _ => v.insert(at, xorshift(s) as u8),
            }
        }
        v
    }

    #[test]
    fn corrupted_model_files_are_rejected_without_panics_or_runaway_allocation() {
        let st = safetensors(
            &[
                StTensor {
                    name: "a",
                    dtype: "F32",
                    shape: vec![4, 4],
                    data: random_bytes(64, 1),
                },
                StTensor {
                    name: "b",
                    dtype: "F16",
                    shape: vec![8],
                    data: random_bytes(16, 2),
                },
            ],
            &[("format", "pt")],
        );
        let gg = gguf(
            &[GgufTensor {
                name: "t",
                ggml_type: 0,
                dims: vec![4, 2],
                data: random_bytes(32, 3),
            }],
            &[("general.architecture", "llama")],
            &[("llama.block_count", 2)],
            32,
        );
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let (mut st_ok, mut gg_ok) = (0, 0);
        for _ in 0..3000 {
            let (a, b) = (mutate(&st, &mut seed), mutate(&gg, &mut seed));
            let r = catch_unwind(AssertUnwindSafe(|| {
                parse_safetensors(a.as_slice(), a.len() as u64, "fuzz.safetensors")
            }))
            .expect("parse_safetensors panicked");
            st_ok += r.is_ok() as usize;
            let r = catch_unwind(AssertUnwindSafe(|| {
                parse_gguf(b.as_slice(), b.len() as u64, "fuzz.gguf")
            }))
            .expect("parse_gguf panicked");
            gg_ok += r.is_ok() as usize;
        }
        assert!(
            st_ok > 20 && gg_ok > 20,
            "harmless mutations exist, so the test is not vacuous: {st_ok} {gg_ok}"
        );
    }
}
