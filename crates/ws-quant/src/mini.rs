//! Weights in the small floats that GPU makers' tools publish, kept in memory as they are published.
//!
//! Eight bits (E4M3) with one scale for the tensor, for each row or for each block (DeepSeek, Qwen, GLM, NVIDIA's and Red Hat's
//! tools), and four bits (E2M1, "NVFP4") with an eight-bit scale for every sixteen values and one for the tensor. Rows are widened as
//! they are used, so a matrix takes 1 or 0.6 bytes a weight instead of the 2 of the 16-bit floats it stands for, and the values are
//! those the publisher's format defines, without another rounding.

use crate::blob::Blob;
use crate::fp8::Fp8;

/// The dtype under which a matrix travels in one piece, scales in front, between reading and use.
pub const DTYPE: &str = "WS_MINIFLOAT";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    E4M3,
    /// Two values a byte, the first in the low half.
    E2M1,
}

/// A matrix of small floats with block scales.
#[derive(Clone, Debug)]
pub struct MiniMatrix {
    pub kind: Kind,
    pub rows: usize,
    pub cols: usize,
    /// Rows and columns one scale covers.
    tall: usize,
    wide: usize,
    scales: Vec<f32>,
    data: Blob,
}

const FOUR: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The scales of a tensor as numbers.
pub fn scale_values(dtype: &str, bytes: &[u8]) -> Option<Vec<f32>> {
    let v: Vec<f32> = match dtype.to_ascii_uppercase().as_str() {
        // an exponent; 255 is not a number
        "U8" | "F8_E8M0" => bytes
            .iter()
            .map(|e| {
                if *e == 255 {
                    f32::NAN
                } else {
                    2f32.powi(i32::from(*e) - 127)
                }
            })
            .collect(),
        "F8_E4M3" => bytes
            .iter()
            .map(|b| {
                if b & 0x7F == 0x7F {
                    f32::NAN
                } else {
                    Fp8::E4M3.decode(*b)
                }
            })
            .collect(),
        d => crate::convert::decode_float(d, bytes)?,
    };
    v.iter().all(|s| s.is_finite()).then_some(v)
}

impl MiniMatrix {
    /// `None` when the bytes or the scales do not fit the shape. `[1]` and `[]` scales are for the whole matrix; `times` multiplies
    /// every scale.
    pub fn new(
        kind: Kind,
        [rows, cols]: [usize; 2],
        data: &[u8],
        scale_shape: &[u64],
        mut scales: Vec<f32>,
        times: f32,
    ) -> Option<MiniMatrix> {
        let [sr, sc] = match scale_shape {
            [] | [1] => [1, 1],
            // some tools leave the 1 of a scale for each row out
            [n] => [*n as usize, 1],
            [a, b] => [*a as usize, *b as usize],
            _ => return None,
        };
        let count = rows.checked_mul(cols)?;
        let need = match kind {
            Kind::E4M3 => count,
            Kind::E2M1 if cols.is_multiple_of(2) => count / 2,
            Kind::E2M1 => return None,
        };
        if [rows, cols, sr, sc].contains(&0) || data.len() != need || !times.is_finite() {
            return None;
        }
        let (tall, wide) = (rows.div_ceil(sr), cols.div_ceil(sc));
        if scales.len() != sr.checked_mul(sc)?
            || rows.div_ceil(tall) != sr
            || cols.div_ceil(wide) != sc
        {
            return None;
        }
        if kind == Kind::E2M1 && !wide.is_multiple_of(2) && sc > 1 {
            return None;
        }
        scales.iter_mut().for_each(|s| *s *= times);
        if scales.iter().any(|s| !s.is_finite()) {
            return None;
        }
        let mut data = data.to_vec();
        if kind == Kind::E4M3 {
            // the code that is not a number counts as nothing, here as in `Fp8::decode`
            data.iter_mut()
                .for_each(|b| *b = if *b & 0x7F == 0x7F { 0 } else { *b });
        }
        Some(MiniMatrix {
            kind,
            rows,
            cols,
            tall,
            wide,
            scales,
            data: Blob::from_vec(data),
        })
    }

    pub fn bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 4
    }

    /// Everything in one piece, for [`from_bytes`](Self::from_bytes).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(36 + self.bytes());
        let head = [
            u64::from(self.kind == Kind::E2M1),
            self.rows as u64,
            self.cols as u64,
            self.tall as u64,
            self.wide as u64,
            self.scales.len() as u64,
        ];
        head.iter().for_each(|n| out.extend(n.to_le_bytes()));
        self.scales.iter().for_each(|s| out.extend(s.to_le_bytes()));
        out.extend_from_slice(&self.data);
        out
    }

    /// Shares `b`, copying only the scales.
    pub fn from_bytes(b: &Blob) -> Option<MiniMatrix> {
        let n = |i: usize| {
            b.get(i * 8..i * 8 + 8)
                .map(|x| u64::from_le_bytes(x.try_into().unwrap()) as usize)
        };
        let kind = if n(0)? == 1 { Kind::E2M1 } else { Kind::E4M3 };
        let (rows, cols, tall, wide) = (n(1)?, n(2)?, n(3)?, n(4)?);
        let at = 48 + n(5)?.checked_mul(4)?;
        let scales: Vec<f32> = b
            .get(48..at)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let need = rows.checked_mul(cols)? / if kind == Kind::E2M1 { 2 } else { 1 };
        let fits = tall > 0 && wide > 0 && b.len() - at == need;
        (fits && scales.len() == rows.div_ceil(tall) * cols.div_ceil(wide)).then(|| MiniMatrix {
            kind,
            rows,
            cols,
            tall,
            wide,
            scales,
            data: b.slice(at..b.len()),
        })
    }

    pub fn row(&self, i: usize, out: &mut [f32]) {
        let sc = self.cols.div_ceil(self.wide);
        let scales = &self.scales[i / self.tall * sc..][..sc];
        let out = &mut out[..self.cols];
        match self.kind {
            Kind::E4M3 => {
                let row = &self.data[i * self.cols..(i + 1) * self.cols];
                for ((o, v), s) in out
                    .chunks_mut(self.wide)
                    .zip(row.chunks(self.wide))
                    .zip(scales)
                {
                    eight(v, *s, o);
                }
            }
            Kind::E2M1 => {
                let row = &self.data[i * self.cols / 2..(i + 1) * self.cols / 2];
                let half = self.wide.div_ceil(2);
                for ((o, v), s) in out.chunks_mut(self.wide).zip(row.chunks(half)).zip(scales) {
                    four(v, *s, o);
                }
            }
        }
    }

    /// Rows `first .. first + n` applied to `batch` inputs; `out` holds `n` results for each.
    pub fn matmul_rows(&self, xs: &[f32], batch: usize, first: usize, n: usize, out: &mut [f32]) {
        let mut tmp = vec![0f32; self.cols];
        for r in 0..n {
            self.row(first + r, &mut tmp);
            crate::simd::dot_batch(&tmp, xs, batch, out.get_mut(r..).unwrap_or_default(), n);
        }
    }
}

/// E4M3 values times `scale`. The exponent and mantissa land in a 32-bit float whose exponent is 120 too small; the product with 2^120
/// puts that right for ordinary and for subnormal values alike.
fn eight(v: &[u8], scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::use_avx2() {
        // SAFETY: AVX2 checked; the function stays within both slices
        return unsafe { x86::eight(v, scale, out) };
    }
    eight_plain(v, scale, out);
}

fn eight_plain(v: &[u8], scale: f32, out: &mut [f32]) {
    let up = f32::from_bits((120 + 127) << 23);
    for (o, b) in out.iter_mut().zip(v) {
        let b = u32::from(*b);
        let mag = f32::from_bits((b & 0x7F) << 20) * up;
        *o = f32::from_bits(mag.to_bits() | (b & 0x80) << 24) * scale;
    }
}

fn four(v: &[u8], scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::use_avx2() {
        // SAFETY: AVX2 checked; the function stays within both slices
        return unsafe { x86::four(v, scale, out) };
    }
    four_plain(v, scale, out);
}

fn four_plain(v: &[u8], scale: f32, out: &mut [f32]) {
    let one = |c: u8| {
        let m = FOUR[usize::from(c & 7)];
        if c & 8 != 0 { -m } else { m }
    };
    for (o, b) in out.chunks_mut(2).zip(v) {
        o[0] = one(b & 15) * scale;
        if let Some(o) = o.get_mut(1) {
            *o = one(b >> 4) * scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// # Safety
    /// Requires AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn eight(v: &[u8], scale: f32, out: &mut [f32]) {
        let n = v.len().min(out.len()) / 8 * 8;
        // SAFETY: reads 8 bytes and writes 8 floats at offsets below `n`
        unsafe {
            let up = _mm256_set1_ps(f32::from_bits((120 + 127) << 23));
            let s = _mm256_set1_ps(scale);
            for i in (0..n).step_by(8) {
                let b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(v.as_ptr().add(i) as *const __m128i));
                let mag = _mm256_slli_epi32(_mm256_and_si256(b, _mm256_set1_epi32(0x7F)), 20);
                let sign = _mm256_slli_epi32(_mm256_and_si256(b, _mm256_set1_epi32(0x80)), 24);
                let f = _mm256_or_ps(
                    _mm256_mul_ps(_mm256_castsi256_ps(mag), up),
                    _mm256_castsi256_ps(sign),
                );
                _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(f, s));
            }
        }
        super::eight_plain(&v[n..], scale, &mut out[n..]);
    }

    /// # Safety
    /// Requires AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn four(v: &[u8], scale: f32, out: &mut [f32]) {
        let n = v.len().min(out.len() / 2) / 8 * 8;
        // SAFETY: reads 8 bytes at offsets below `n` and writes 16 floats at twice that
        unsafe {
            let table = _mm256_mul_ps(_mm256_loadu_ps(super::FOUR.as_ptr()), _mm256_set1_ps(scale));
            let low = _mm_set1_epi8(15);
            for i in (0..n).step_by(8) {
                let b = _mm_loadl_epi64(v.as_ptr().add(i) as *const __m128i);
                let codes = _mm_unpacklo_epi8(
                    _mm_and_si128(b, low),
                    _mm_and_si128(_mm_srli_epi16(b, 4), low),
                );
                for (k, half) in [codes, _mm_srli_si128(codes, 8)].into_iter().enumerate() {
                    let c = _mm256_cvtepu8_epi32(half);
                    let sign = _mm256_slli_epi32(_mm256_and_si256(c, _mm256_set1_epi32(8)), 28);
                    let f = _mm256_xor_ps(
                        _mm256_permutevar8x32_ps(table, c),
                        _mm256_castsi256_ps(sign),
                    );
                    _mm256_storeu_ps(out.as_mut_ptr().add(i * 2 + k * 8), f);
                }
            }
        }
        super::four_plain(&v[n..], scale, &mut out[n * 2..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_eight_bit_value_is_what_its_format_defines() {
        let v: Vec<u8> = (0..=255).collect();
        for s in [1.0f32, 0.37, -2.0] {
            let m = MiniMatrix::new(Kind::E4M3, [1, 256], &v, &[1, 1], vec![s], 1.0).unwrap();
            let (mut a, mut b) = (vec![0.0; 256], vec![0.0; 256]);
            m.row(0, &mut a);
            let clean: Vec<u8> = v
                .iter()
                .map(|b| if b & 0x7F == 0x7F { 0 } else { *b })
                .collect();
            eight_plain(&clean, s, &mut b);
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert_eq!(*x, Fp8::E4M3.decode(i as u8) * s, "{i}");
                assert_eq!(x, y);
            }
        }
    }

    #[test]
    fn four_bit_values_with_block_scales() {
        // -6 and 0.5, 3 and -0.5, ...
        let data: Vec<u8> = (0..2 * 24).map(|i| (i * 37 + 0x1F) as u8).collect();
        let scales = vec![1.0, 2.0, 0.5, 4.0, 8.0, 0.25];
        let m = MiniMatrix::new(Kind::E2M1, [2, 48], &data, &[2, 3], scales.clone(), 0.5).unwrap();
        let mut out = vec![0.0; 48];
        for r in 0..2 {
            m.row(r, &mut out);
            for (c, x) in out.iter().enumerate() {
                let b = data[r * 24 + c / 2];
                let code = if c % 2 == 0 { b & 15 } else { b >> 4 };
                let mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
                let want = if code & 8 != 0 { -mag } else { mag } * scales[r * 3 + c / 16] * 0.5;
                assert_eq!(*x, want, "{r} {c}");
            }
        }
        let back = MiniMatrix::from_bytes(&Blob::from_vec(m.to_bytes())).unwrap();
        let mut again = vec![0.0; 48];
        back.row(1, &mut again);
        assert_eq!(out, again);
        assert!(m.bytes() < 2 * 48);
    }

    #[test]
    fn scales_for_rows_and_for_everything_and_what_does_not_fit() {
        let ones = vec![0x38u8; 6];
        let row = |m: &MiniMatrix, r| {
            let mut o = vec![0.0; 3];
            m.row(r, &mut o);
            o
        };
        for shape in [&[2u64, 1][..], &[2]] {
            let m = MiniMatrix::new(Kind::E4M3, [2, 3], &ones, shape, vec![2.0, 3.0], 1.0).unwrap();
            assert_eq!((row(&m, 0), row(&m, 1)), (vec![2.0; 3], vec![3.0; 3]));
        }
        assert_eq!(
            row(
                &MiniMatrix::new(Kind::E4M3, [2, 3], &ones, &[], vec![5.0], 1.0).unwrap(),
                1
            ),
            vec![5.0; 3]
        );
        for (kind, dims, shape, scales) in [
            (Kind::E4M3, [2, 4], &[1u64, 1][..], vec![1.0]),
            (Kind::E4M3, [2, 3], &[1, 1], vec![1.0, 1.0]),
            (Kind::E4M3, [2, 3], &[3, 1], vec![1.0; 3]),
            (Kind::E4M3, [2, 3], &[1, 1], vec![f32::INFINITY]),
            (Kind::E2M1, [4, 3], &[1, 1], vec![1.0]),
        ] {
            assert!(
                MiniMatrix::new(kind, dims, &ones, shape, scales, 1.0).is_none(),
                "{dims:?} {shape:?}"
            );
        }
        assert!(scale_values("U8", &[255]).is_none() && scale_values("F8_E4M3", &[0x7F]).is_none());
        let m = MiniMatrix::new(Kind::E4M3, [2, 3], &ones, &[], vec![1.0], 1.0)
            .unwrap()
            .to_bytes();
        for cut in [0, 8, 47, 50, m.len() - 1] {
            assert!(
                MiniMatrix::from_bytes(&Blob::from_vec(m[..cut].to_vec())).is_none(),
                "{cut}"
            );
        }
    }
}
