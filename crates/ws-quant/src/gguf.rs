//! A GGUF v3 writer, so quantized tensors become a real model file.

use std::io::{self, Write};

use crate::formats::Format;

pub enum Meta {
    Str(String),
    U32(u32),
    U64(u64),
    F32(f32),
    Bool(bool),
    /// A value as another file stores it: the type number and the bytes after it.
    Raw(u32, Vec<u8>),
}

/// The metadata of a GGUF file, unread, so that another file can carry the same. `None` when `bytes` ends too early.
pub fn metadata(bytes: &[u8]) -> Option<Vec<(String, Meta)>> {
    fn num(b: &mut &[u8], n: usize) -> Option<u64> {
        let (v, rest) = b.split_at_checked(n)?;
        *b = rest;
        let mut x = [0u8; 8];
        x[..n].copy_from_slice(v);
        Some(u64::from_le_bytes(x))
    }
    fn skip(b: &mut &[u8], ty: u64) -> Option<()> {
        let n = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            8 => usize::try_from(num(b, 8)?).ok()?,
            10..=12 => 8,
            9 => {
                let (ty, n) = (num(b, 4)?, num(b, 8)?);
                // no arrays of arrays in this format's use
                (ty != 9).then_some(())?;
                return (0..n).try_for_each(|_| skip(b, ty));
            }
            _ => return None,
        };
        *b = b.split_at_checked(n)?.1;
        Some(())
    }
    let mut b = bytes.strip_prefix(b"GGUF")?;
    let (_version, _tensors, kvs) = (num(&mut b, 4)?, num(&mut b, 8)?, num(&mut b, 8)?);
    let mut out = Vec::new();
    for _ in 0..kvs {
        let n = usize::try_from(num(&mut b, 8)?).ok()?;
        let (key, rest) = b.split_at_checked(n)?;
        b = rest;
        let ty = num(&mut b, 4)?;
        let start = b;
        skip(&mut b, ty)?;
        let value = start[..start.len() - b.len()].to_vec();
        out.push((
            String::from_utf8_lossy(key).into_owned(),
            Meta::Raw(ty as u32, value),
        ));
    }
    Some(out)
}

pub struct OutTensor {
    pub name: String,
    /// Row-major shape (outermost first), as safetensors stores it.
    pub shape: Vec<u64>,
    pub format: Format,
    pub data: Vec<u8>,
}

pub const ALIGNMENT: u64 = 32;

fn put_str(w: &mut Vec<u8>, s: &str) {
    w.extend_from_slice(&(s.len() as u64).to_le_bytes());
    w.extend_from_slice(s.as_bytes());
}

/// Writes a GGUF file. ggml stores dimensions innermost-first, so row-major
/// shapes are reversed. Tensor data sizes are validated against the format.
pub fn write<W: Write>(
    mut out: W,
    metadata: &[(String, Meta)],
    tensors: &[OutTensor],
) -> io::Result<()> {
    for t in tensors {
        let elems: u64 = t.shape.iter().product();
        let expect = elems / t.format.block_elems() as u64 * t.format.block_bytes() as u64;
        if !elems.is_multiple_of(t.format.block_elems() as u64)
            || t.data.len() as u64 != expect
            || t.shape.is_empty()
            || t.shape.len() > 8
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("tensor '{}' does not match its format", t.name),
            ));
        }
    }
    let mut head = b"GGUF".to_vec();
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    let mut kvs = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect::<Vec<_>>();
    let has_alignment = kvs.iter().any(|(k, _)| *k == "general.alignment");
    let align_meta = Meta::U32(ALIGNMENT as u32);
    if !has_alignment {
        kvs.push(("general.alignment", &align_meta));
    }
    head.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        put_str(&mut head, k);
        match v {
            Meta::Str(s) => {
                head.extend_from_slice(&8u32.to_le_bytes());
                put_str(&mut head, s);
            }
            Meta::U32(x) => {
                head.extend_from_slice(&4u32.to_le_bytes());
                head.extend_from_slice(&x.to_le_bytes());
            }
            Meta::U64(x) => {
                head.extend_from_slice(&10u32.to_le_bytes());
                head.extend_from_slice(&x.to_le_bytes());
            }
            Meta::F32(x) => {
                head.extend_from_slice(&6u32.to_le_bytes());
                head.extend_from_slice(&x.to_le_bytes());
            }
            Meta::Raw(ty, v) => {
                head.extend_from_slice(&ty.to_le_bytes());
                head.extend_from_slice(v);
            }
            Meta::Bool(x) => {
                head.extend_from_slice(&7u32.to_le_bytes());
                head.push(u8::from(*x));
            }
        }
    }
    let mut offset = 0u64;
    for t in tensors {
        put_str(&mut head, &t.name);
        head.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for d in t.shape.iter().rev() {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.format.ggml_type().to_le_bytes());
        head.extend_from_slice(&offset.to_le_bytes());
        offset += (t.data.len() as u64).div_ceil(ALIGNMENT) * ALIGNMENT;
    }
    let pad = |n: u64| (n.div_ceil(ALIGNMENT) * ALIGNMENT - n) as usize;
    head.extend(std::iter::repeat_n(0u8, pad(head.len() as u64)));
    out.write_all(&head)?;
    for t in tensors {
        out.write_all(&t.data)?;
        out.write_all(&vec![0u8; pad(t.data.len() as u64)])?;
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::QuantMatrix;

    #[test]
    fn written_files_parse_and_roundtrip() {
        let (rows, cols) = (4usize, 64usize);
        let mut rng = ws_telemetry::stats::Rng::new(1);
        let w: Vec<f32> = (0..rows * cols).map(|_| rng.unit() as f32 - 0.5).collect();
        let q = QuantMatrix::quantize(Format::Q4_0, &w, cols, None);
        let norm = QuantMatrix::quantize(Format::F32, &[1.0, 2.0, 3.0, 4.0], 4, None);
        let mut buf = Vec::new();
        write(
            &mut buf,
            &[
                ("general.architecture".into(), Meta::Str("llama".into())),
                ("general.file_type".into(), Meta::U32(2)),
            ],
            &[
                OutTensor {
                    name: "blk.0.w".into(),
                    shape: vec![rows as u64, cols as u64],
                    format: Format::Q4_0,
                    data: q.data.to_vec(),
                },
                OutTensor {
                    name: "norm".into(),
                    shape: vec![4],
                    format: Format::F32,
                    data: norm.data.to_vec(),
                },
            ],
        )
        .unwrap();
        let p = ws_core::format::parse_gguf(&buf[..], buf.len() as u64, "t").unwrap();
        assert_eq!(p.family.as_deref(), Some("llama"));
        assert_eq!(p.metadata["general.file_type"], "2");
        let t = p.tensors.iter().find(|t| t.name == "blk.0.w").unwrap();
        assert_eq!(
            (t.dtype.as_str(), t.len, t.shape.clone()),
            ("Q4_0", q.data.len() as u64, vec![cols as u64, rows as u64])
        );
        assert_eq!(t.offset % ALIGNMENT, 0);
        let raw = &buf[t.offset as usize..(t.offset + t.len) as usize];
        assert_eq!(raw, &q.data[..], "tensor bytes must be stored verbatim");
        let back = QuantMatrix::from_bytes(Format::Q4_0, rows, cols, raw.to_vec())
            .unwrap()
            .dequantize();
        assert_eq!(back, q.dequantize());
    }

    #[test]
    fn mismatched_tensors_are_refused() {
        let mut buf = Vec::new();
        let bad = OutTensor {
            name: "x".into(),
            shape: vec![64],
            format: Format::Q4_0,
            data: vec![0; 17],
        };
        assert!(write(&mut buf, &[], &[bad]).is_err());
        let ragged = OutTensor {
            name: "x".into(),
            shape: vec![30],
            format: Format::Q4_0,
            data: vec![0; 18],
        };
        assert!(write(&mut buf, &[], &[ragged]).is_err());
    }
}
