//! Byte-plane splitting, tensor compression and tensor deltas.
//!
//! Container: `magic "WSZ1" | mode u8 | dtype u8 | n_elems u64 | planes…`
//! where each plane is `tag u8 (0 raw, 1 rANS) | len u32 | bytes`.

use crate::rans;
use crate::{Error, Result};

const MAGIC: &[u8; 4] = b"WSZ1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    Bf16,
    /// Any other byte stream (quantized blocks, integers): one plane.
    Bytes,
}

impl Dtype {
    pub fn elem_size(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::F16 | Dtype::Bf16 => 2,
            Dtype::Bytes => 1,
        }
    }
    pub fn parse(s: &str) -> Dtype {
        match s.to_ascii_uppercase().as_str() {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::Bf16,
            _ => Dtype::Bytes,
        }
    }
    fn code(self) -> u8 {
        match self {
            Dtype::F32 => 0,
            Dtype::F16 => 1,
            Dtype::Bf16 => 2,
            Dtype::Bytes => 3,
        }
    }
    fn from_code(c: u8) -> Result<Dtype> {
        Ok(match c {
            0 => Dtype::F32,
            1 => Dtype::F16,
            2 => Dtype::Bf16,
            3 => Dtype::Bytes,
            _ => return Err(Error::Corrupt("unknown dtype code")),
        })
    }
}

fn split(data: &[u8], width: usize) -> Vec<Vec<u8>> {
    let n = data.len() / width;
    let mut planes = vec![Vec::with_capacity(n); width];
    for elem in data.chunks_exact(width) {
        for (p, b) in planes.iter_mut().zip(elem) {
            p.push(*b);
        }
    }
    planes
}

fn join(planes: &[Vec<u8>]) -> Vec<u8> {
    let width = planes.len();
    let n = planes[0].len();
    let mut out = vec![0u8; n * width];
    for (k, p) in planes.iter().enumerate() {
        for (i, b) in p.iter().enumerate() {
            out[i * width + k] = *b;
        }
    }
    out
}

fn put_plane(out: &mut Vec<u8>, plane: &[u8]) {
    let enc = rans::encode(plane);
    let (tag, body): (u8, &[u8]) = if enc.len() < plane.len() {
        (1, &enc)
    } else {
        (0, plane)
    };
    out.push(tag);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
}

fn get_plane(blob: &[u8], pos: &mut usize, max_len: usize) -> Result<Vec<u8>> {
    let tag = *blob.get(*pos).ok_or(Error::Corrupt("missing plane"))?;
    let len = u32::from_le_bytes(
        blob.get(*pos + 1..*pos + 5)
            .ok_or(Error::Corrupt("truncated plane header"))?
            .try_into()
            .unwrap(),
    ) as usize;
    let body = blob
        .get(*pos + 5..*pos + 5 + len)
        .ok_or(Error::Corrupt("plane runs past the end"))?;
    *pos += 5 + len;
    match tag {
        0 => Ok(body.to_vec()),
        1 => rans::decode_limited(body, max_len),
        _ => Err(Error::Corrupt("unknown plane tag")),
    }
}

fn pack(mode: u8, dtype: Dtype, data: &[u8]) -> Result<Vec<u8>> {
    let w = dtype.elem_size();
    if !data.len().is_multiple_of(w) {
        return Err(Error::Misaligned(data.len(), w));
    }
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    out.extend_from_slice(MAGIC);
    out.push(mode);
    out.push(dtype.code());
    out.extend_from_slice(&((data.len() / w) as u64).to_le_bytes());
    for plane in split(data, w) {
        put_plane(&mut out, &plane);
    }
    Ok(out)
}

fn unpack(blob: &[u8], expect_mode: u8, max_bytes: usize) -> Result<(Dtype, Vec<u8>)> {
    if blob.len() < 14 || &blob[..4] != MAGIC {
        return Err(Error::Corrupt("bad magic"));
    }
    if blob[4] != expect_mode {
        return Err(Error::Corrupt("wrong container mode"));
    }
    let dtype = Dtype::from_code(blob[5])?;
    let n = u64::from_le_bytes(blob[6..14].try_into().unwrap()) as usize;
    let total = n
        .checked_mul(dtype.elem_size())
        .ok_or(Error::Corrupt("element count overflows"))?;
    if total > max_bytes {
        return Err(Error::TooLarge(total, max_bytes));
    }
    let mut pos = 14;
    let planes: Vec<Vec<u8>> = (0..dtype.elem_size())
        .map(|_| get_plane(blob, &mut pos, n))
        .collect::<Result<_>>()?;
    if planes.iter().any(|p| p.len() != n) {
        return Err(Error::Corrupt("plane length mismatch"));
    }
    Ok((dtype, join(&planes)))
}

/// Compresses a tensor's raw little-endian bytes.
pub fn compress_tensor(dtype: Dtype, data: &[u8]) -> Result<Vec<u8>> {
    pack(0, dtype, data)
}

pub fn decompress_tensor(blob: &[u8]) -> Result<Vec<u8>> {
    decompress_tensor_limited(blob, rans::DEFAULT_LIMIT)
}

/// As [`decompress_tensor`], refusing to produce more than `max_bytes`.
/// Pass the tensor's known size from its manifest entry.
pub fn decompress_tensor_limited(blob: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    unpack(blob, 0, max_bytes).map(|x| x.1)
}

/// Encodes `target` relative to `base` (same dtype and length): the XOR of
/// the two, plane-split and entropy-coded. Where a fine-tune barely moved a
/// weight the XOR is mostly zero bits.
pub fn delta_compress(dtype: Dtype, base: &[u8], target: &[u8]) -> Result<Vec<u8>> {
    if base.len() != target.len() {
        return Err(Error::LengthMismatch(base.len(), target.len()));
    }
    let xor: Vec<u8> = base.iter().zip(target).map(|(a, b)| a ^ b).collect();
    pack(1, dtype, &xor)
}

pub fn delta_apply(base: &[u8], blob: &[u8]) -> Result<Vec<u8>> {
    delta_apply_limited(base, blob, base.len())
}

/// The output of a delta has exactly the base's length, so that is the bound.
pub fn delta_apply_limited(base: &[u8], blob: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    let (_, xor) = unpack(blob, 1, max_bytes.max(base.len()))?;
    if xor.len() != base.len() {
        return Err(Error::LengthMismatch(base.len(), xor.len()));
    }
    Ok(base.iter().zip(&xor).map(|(a, b)| a ^ b).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn gaussian(r: &mut impl FnMut() -> f64) -> f32 {
        let (u1, u2) = (r().max(1e-12), r());
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }

    fn bf16_weights(n: usize, seed: u64) -> (Vec<f32>, Vec<u8>) {
        let mut r = rng(seed);
        let w: Vec<f32> = (0..n).map(|_| gaussian(&mut r) * 0.02).collect();
        let bytes = w
            .iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
            .collect();
        (w, bytes)
    }

    #[test]
    fn tensors_roundtrip_exactly_for_every_dtype() {
        let mut r = rng(1);
        let f32s: Vec<u8> = (0..5000)
            .flat_map(|_| (gaussian(&mut r) * 0.1).to_le_bytes())
            .collect();
        let (_, bf) = bf16_weights(5000, 2);
        let f16s: Vec<u8> = (0..5000)
            .flat_map(|_| half::f16::from_f32(gaussian(&mut r) * 0.1).to_le_bytes())
            .collect();
        let raw: Vec<u8> = (0..5003).map(|i| (i * 31 % 251) as u8).collect();
        for (d, data) in [
            (Dtype::F32, f32s),
            (Dtype::Bf16, bf),
            (Dtype::F16, f16s),
            (Dtype::Bytes, raw),
            (Dtype::Bf16, vec![]),
            (Dtype::F32, vec![0u8; 4096]),
        ] {
            let blob = compress_tensor(d, &data).unwrap();
            assert_eq!(
                decompress_tensor(&blob).unwrap(),
                data,
                "{d:?} len {}",
                data.len()
            );
        }
    }

    #[test]
    fn plane_splitting_beats_the_raw_entropy_of_weights() {
        let (_, bf) = bf16_weights(1 << 20, 3);
        let blob = compress_tensor(Dtype::Bf16, &bf).unwrap();
        let ratio = bf.len() as f64 / blob.len() as f64;
        // bf16: 1 sign + 8 exponent bits are skewed, 7 mantissa bits are not
        assert!(ratio > 1.15 && ratio < 1.6, "bf16 ratio {ratio:.3}");
        // a generic order-0 coder on the interleaved bytes does worse
        let interleaved = rans::encode(&bf);
        assert!(
            blob.len() < interleaved.len(),
            "{} vs {}",
            blob.len(),
            interleaved.len()
        );
    }

    #[test]
    fn deltas_of_small_fine_tunes_are_much_smaller_than_either_file() {
        let (w, base) = bf16_weights(1 << 19, 4);
        let mut r = rng(5);
        // a fine-tune nudges every weight by ~0.1%
        let target: Vec<u8> = w
            .iter()
            .flat_map(|x| {
                half::bf16::from_f32(x * (1.0 + (r() as f32 - 0.5) * 0.002)).to_le_bytes()
            })
            .collect();
        let full = compress_tensor(Dtype::Bf16, &target).unwrap();
        let delta = delta_compress(Dtype::Bf16, &base, &target).unwrap();
        assert_eq!(
            delta_apply(&base, &delta).unwrap(),
            target,
            "the delta must reconstruct the fine-tune bit for bit"
        );
        assert!(
            delta.len() < full.len(),
            "delta {} vs full {}",
            delta.len(),
            full.len()
        );
        assert!(
            (target.len() as f64 / delta.len() as f64) > 1.4,
            "{}",
            target.len() as f64 / delta.len() as f64
        );
        // identical tensors cost almost nothing
        let same = delta_compress(Dtype::Bf16, &base, &base).unwrap();
        assert!(same.len() < base.len() / 100, "{}", same.len());
        assert_eq!(delta_apply(&base, &same).unwrap(), base);
    }

    #[test]
    fn a_wholly_different_tensor_gains_nothing_and_is_never_inflated_much() {
        let (_, a) = bf16_weights(1 << 18, 6);
        let (_, b) = bf16_weights(1 << 18, 7);
        let delta = delta_compress(Dtype::Bf16, &a, &b).unwrap();
        assert!(delta.len() < b.len() + 4096, "overhead is bounded");
        assert_eq!(delta_apply(&a, &delta).unwrap(), b);
    }

    #[test]
    fn misuse_and_corruption_are_errors() {
        assert_eq!(
            compress_tensor(Dtype::F32, &[1, 2, 3]),
            Err(Error::Misaligned(3, 4))
        );
        assert_eq!(
            delta_compress(Dtype::Bytes, &[1, 2], &[1]),
            Err(Error::LengthMismatch(2, 1))
        );
        let blob = compress_tensor(Dtype::F16, &vec![9u8; 1000]).unwrap();
        assert!(decompress_tensor(&blob[..10]).is_err());
        assert!(decompress_tensor(b"NOPE-not-a-blob-at-all").is_err());
        let mut bad = blob.clone();
        bad[5] = 99;
        assert!(decompress_tensor(&bad).is_err());
        // a blob that claims a gigantic tensor is refused before any work is done
        let mut bomb = blob.clone();
        bomb[6..14].copy_from_slice(&(u64::MAX / 4).to_le_bytes());
        assert!(decompress_tensor(&bomb).is_err());
        assert!(matches!(
            decompress_tensor_limited(&blob, 100),
            Err(Error::TooLarge(1000, 100))
        ));
        // a delta blob cannot be mistaken for a tensor blob (and vice versa)
        let d = delta_compress(Dtype::Bytes, &[1, 2, 3], &[3, 2, 1]).unwrap();
        assert!(decompress_tensor(&d).is_err());
        assert!(delta_apply(&[1, 2, 3], &blob).is_err());
        assert!(
            delta_apply(&[1, 2], &d).is_err(),
            "base of the wrong length"
        );
        assert_eq!(Dtype::parse("bf16"), Dtype::Bf16);
        assert_eq!(Dtype::parse("Q4_0"), Dtype::Bytes);
    }
}
