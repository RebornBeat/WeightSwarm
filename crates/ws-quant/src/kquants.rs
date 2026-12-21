//! Decoding ggml's "K-quant" tensors (Q2_K … Q8_K), the formats most GGUF
//! downloads use (`Q4_K_M` is mostly Q4_K with some Q6_K). Blocks hold 256
//! weights with per-sub-block scales (and minimums) that are themselves
//! packed, so a block decodes in two stages: unpack the scales, then expand
//! the quantized values. The byte layouts follow ggml's published reference
//! implementation. This module only *reads* them (no quantizer is needed to
//! run a model); the tests pack blocks by an independent route and check the
//! decoder against the closed-form meaning of the packed fields.


pub const QK_K: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KFormat {
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    /// 32-weight blocks indexing a non-linear 16-entry table.
    Iq4Nl,
    /// 256-weight super-blocks with 6-bit sub-block scales over the same table.
    Iq4Xs,
}

impl KFormat {
    pub const ALL: [KFormat; 8] = [KFormat::Q2K, KFormat::Q3K, KFormat::Q4K, KFormat::Q5K, KFormat::Q6K, KFormat::Q8K, KFormat::Iq4Nl, KFormat::Iq4Xs];

    /// Weights per block.
    pub fn block_elems(self) -> usize {
        if self == KFormat::Iq4Nl { 32 } else { QK_K }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            KFormat::Q2K => 84,
            KFormat::Q3K => 110,
            KFormat::Q4K => 144,
            KFormat::Q5K => 176,
            KFormat::Q6K => 210,
            KFormat::Q8K => 292,
            KFormat::Iq4Nl => 18,
            KFormat::Iq4Xs => 136,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            KFormat::Q2K => "Q2_K",
            KFormat::Q3K => "Q3_K",
            KFormat::Q4K => "Q4_K",
            KFormat::Q5K => "Q5_K",
            KFormat::Q6K => "Q6_K",
            KFormat::Q8K => "Q8_K",
            KFormat::Iq4Nl => "IQ4_NL",
            KFormat::Iq4Xs => "IQ4_XS",
        }
    }

    pub fn parse(s: &str) -> Option<KFormat> {
        KFormat::ALL.into_iter().find(|f| f.name().eq_ignore_ascii_case(s))
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        cols / self.block_elems() * self.block_bytes()
    }

    pub fn bits_per_weight(self) -> f64 {
        self.block_bytes() as f64 * 8.0 / self.block_elems() as f64
    }
}

/// The non-linear 4-bit codebook shared by IQ4_NL and IQ4_XS.
const IQ4_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn h(b: &[u8], at: usize) -> f32 {
    crate::simd::f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// The 6-bit scale and minimum of sub-block `j` (0..8) from the 12 packed bytes of Q4_K/Q5_K.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Decodes one 256-weight block.
#[inline(always)]
pub fn dequantize_block(fmt: KFormat, b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() == fmt.block_bytes() && out.len() == fmt.block_elems());
    match fmt {
        KFormat::Q2K => {
            let (scales, qs) = (&b[0..16], &b[16..80]);
            let (d, min) = (h(b, 80), h(b, 82));
            let (mut is, mut y) = (0, 0);
            for n in 0..2 {
                let q = &qs[n * 32..n * 32 + 32];
                for j in 0..4 {
                    let shift = 2 * j;
                    for half in 0..2 {
                        let sc = scales[is];
                        is += 1;
                        let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
                        for l in 0..16 {
                            out[y] = dl * ((q[half * 16 + l] >> shift) & 3) as f32 - ml;
                            y += 1;
                        }
                    }
                }
            }
        }
        KFormat::Q3K => {
            let (hmask, qs, sraw) = (&b[0..32], &b[32..96], &b[96..108]);
            let d_all = h(b, 108);
            // unpack sixteen 6-bit scales from twelve bytes
            let mut scales = [0i8; 16];
            let u = |i: usize| u32::from_le_bytes([sraw[i * 4], sraw[i * 4 + 1], sraw[i * 4 + 2], sraw[i * 4 + 3]]);
            let (a0, a1, tmp) = (u(0), u(1), u(2));
            let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
            let aux = [(a0 & k2) | ((tmp & k1) << 4), (a1 & k2) | (((tmp >> 2) & k1) << 4), ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4), ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4)];
            for (i, w) in aux.iter().enumerate() {
                for (k, byte) in w.to_le_bytes().iter().enumerate() {
                    scales[i * 4 + k] = *byte as i8;
                }
            }
            let (mut is, mut y, mut m) = (0, 0, 1u8);
            for n in 0..2 {
                let q = &qs[n * 32..n * 32 + 32];
                for j in 0..4 {
                    let shift = 2 * j;
                    for half in 0..2 {
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let i = half * 16 + l;
                            let low = ((q[i] >> shift) & 3) as i32;
                            out[y] = dl * (low - if hmask[i] & m != 0 { 0 } else { 4 }) as f32;
                            y += 1;
                        }
                    }
                    m <<= 1;
                }
            }
        }
        KFormat::Q4K => {
            let (d, min) = (h(b, 0), h(b, 2));
            let (scales, qs) = (&b[4..16], &b[16..144]);
            let (mut is, mut y) = (0, 0);
            for n in 0..4 {
                let q = &qs[n * 32..n * 32 + 32];
                let (sc1, m1) = scale_min_k4(is, scales);
                let (sc2, m2) = scale_min_k4(is + 1, scales);
                let (d1, mm1, d2, mm2) = (d * sc1 as f32, min * m1 as f32, d * sc2 as f32, min * m2 as f32);
                for l in 0..32 {
                    out[y + l] = d1 * (q[l] & 0xF) as f32 - mm1;
                    out[y + 32 + l] = d2 * (q[l] >> 4) as f32 - mm2;
                }
                y += 64;
                is += 2;
            }
        }
        KFormat::Q5K => {
            let (d, min) = (h(b, 0), h(b, 2));
            let (scales, qh, qs) = (&b[4..16], &b[16..48], &b[48..176]);
            let (mut is, mut y) = (0, 0);
            let (mut u1, mut u2) = (1u8, 2u8);
            for n in 0..4 {
                let ql = &qs[n * 32..n * 32 + 32];
                let (sc1, m1) = scale_min_k4(is, scales);
                let (sc2, m2) = scale_min_k4(is + 1, scales);
                let (d1, mm1, d2, mm2) = (d * sc1 as f32, min * m1 as f32, d * sc2 as f32, min * m2 as f32);
                for l in 0..32 {
                    out[y + l] = d1 * ((ql[l] & 0xF) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 }) as f32 - mm1;
                    out[y + 32 + l] = d2 * ((ql[l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 }) as f32 - mm2;
                }
                y += 64;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        KFormat::Q6K => {
            let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
            let d = h(b, 208);
            for n in 0..2 {
                let (ql, qh, sc) = (&ql[n * 64..], &qh[n * 32..], &sc[n * 8..]);
                let y = &mut out[n * 128..(n + 1) * 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    y[l] = d * (sc[is] as i8 as i32 * q1) as f32;
                    y[l + 32] = d * (sc[is + 2] as i8 as i32 * q2) as f32;
                    y[l + 64] = d * (sc[is + 4] as i8 as i32 * q3) as f32;
                    y[l + 96] = d * (sc[is + 6] as i8 as i32 * q4) as f32;
                }
            }
        }
        KFormat::Iq4Nl => {
            let d = h(b, 0);
            for j in 0..16 {
                out[j] = d * IQ4_VALUES[(b[2 + j] & 0xF) as usize] as f32;
                out[j + 16] = d * IQ4_VALUES[(b[2 + j] >> 4) as usize] as f32;
            }
        }
        KFormat::Iq4Xs => {
            let d = h(b, 0);
            let scales_h = u16::from_le_bytes([b[2], b[3]]);
            let (scales_l, qs) = (&b[4..8], &b[8..136]);
            for ib in 0..8 {
                let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                let dl = d * (ls - 32) as f32;
                let q = &qs[ib * 16..ib * 16 + 16];
                for j in 0..16 {
                    out[ib * 32 + j] = dl * IQ4_VALUES[(q[j] & 0xF) as usize] as f32;
                    out[ib * 32 + j + 16] = dl * IQ4_VALUES[(q[j] >> 4) as usize] as f32;
                }
            }
        }
        KFormat::Q8K => {
            let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            for (o, q) in out.iter_mut().zip(&b[4..260]) {
                *o = d * (*q as i8) as f32;
            }
        }
    }
}

/// A row-major matrix of K-quant blocks.
#[derive(Clone, Debug)]
pub struct KMatrix {
    pub format: KFormat,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
}

impl KMatrix {
    pub fn from_bytes(format: KFormat, rows: usize, cols: usize, data: Vec<u8>) -> Option<KMatrix> {
        (cols.is_multiple_of(format.block_elems()) && data.len() == rows * format.row_bytes(cols)).then_some(KMatrix { format, rows, cols, data })
    }

    #[inline(always)]
    fn decode_row(&self, r: usize, out: &mut [f32]) {
        let rb = self.format.row_bytes(self.cols);
        let bb = self.format.block_bytes();
        for (blk, o) in self.data[r * rb..(r + 1) * rb].chunks_exact(bb).zip(out.chunks_exact_mut(self.format.block_elems())) {
            dequantize_block(self.format, blk, o);
        }
    }

    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        self.decode_row(r, out)
    }

    #[inline(always)]
    fn matmul_body(&self, xs: &[f32], batch: usize, first: usize, n: usize, out: &mut [f32]) {
        let mut row = vec![0f32; self.cols];
        for r in 0..n {
            self.decode_row(first + r, &mut row);
            for b in 0..batch {
                out[b * n + r] = crate::simd::dot(&row, &xs[b * self.cols..(b + 1) * self.cols]);
            }
        }
    }

    /// The same body compiled with AVX2 enabled so the decode loops vectorise.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn matmul_avx2(&self, xs: &[f32], batch: usize, first: usize, n: usize, out: &mut [f32]) {
        self.matmul_body(xs, batch, first, n, out)
    }

    /// Rows `first .. first + n` of `Y = X·Wᵀ` for `batch` inputs (`out[b * n + r]`).
    pub fn matmul_rows(&self, xs: &[f32], batch: usize, first: usize, n: usize, out: &mut [f32]) {
        assert_eq!(xs.len(), batch * self.cols);
        assert_eq!(out.len(), batch * n);
        assert!(first + n <= self.rows, "row range out of bounds");
        #[cfg(target_arch = "x86_64")]
        if crate::simd::use_avx2() {
            // SAFETY: AVX2 and FMA support verified by `use_avx2`.
            return unsafe { self.matmul_avx2(xs, batch, first, n, out) };
        }
        self.matmul_body(xs, batch, first, n, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn f16b(x: f32) -> [u8; 2] {
        f16::from_f32(x).to_le_bytes()
    }

    /// Packs eight 6-bit (scale, min) pairs the way Q4_K/Q5_K store them.
    fn pack_scales_k4(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
        let mut q = [0u8; 12];
        for j in 0..4 {
            q[j] = sc[j] & 63 | ((sc[j + 4] >> 4) << 6);
            q[j + 4] = mn[j] & 63 | ((mn[j + 4] >> 4) << 6);
            q[j + 8] = (sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4);
        }
        q
    }

    #[test]
    fn q4k_decodes_to_scale_times_nibble_minus_min() {
        let mut r = Lcg(1);
        let (d, dmin) = (0.0123f32, 0.0045f32);
        let sc: [u8; 8] = std::array::from_fn(|_| r.below(64) as u8);
        let mn: [u8; 8] = std::array::from_fn(|_| r.below(64) as u8);
        let vals: Vec<u8> = (0..256).map(|_| r.below(16) as u8).collect();
        // sub-block s covers values 32s..32s+32; within each 64-wide pair, the first 32 use low nibbles
        let mut qs = [0u8; 128];
        for n in 0..4 {
            for l in 0..32 {
                qs[n * 32 + l] = vals[n * 64 + l] | (vals[n * 64 + 32 + l] << 4);
            }
        }
        let mut b = Vec::new();
        b.extend(f16b(d));
        b.extend(f16b(dmin));
        b.extend(pack_scales_k4(&sc, &mn));
        b.extend(qs);
        assert_eq!(b.len(), 144);
        let mut out = [0f32; 256];
        dequantize_block(KFormat::Q4K, &b, &mut out);
        let (d, dmin) = (f16::from_f32(d).to_f32(), f16::from_f32(dmin).to_f32());
        for (i, o) in out.iter().enumerate() {
            let s = i / 32;
            let want = d * sc[s] as f32 * vals[i] as f32 - dmin * mn[s] as f32;
            assert_eq!(*o, want, "element {i}");
        }
    }

    #[test]
    fn q5k_adds_a_fifth_bit_from_the_high_plane() {
        let mut r = Lcg(2);
        let (d, dmin) = (0.02f32, 0.01f32);
        let sc: [u8; 8] = std::array::from_fn(|_| r.below(64) as u8);
        let mn: [u8; 8] = std::array::from_fn(|_| r.below(64) as u8);
        let vals: Vec<u8> = (0..256).map(|_| r.below(32) as u8).collect();
        let (mut qh, mut qs) = ([0u8; 32], [0u8; 128]);
        for n in 0..4 {
            for l in 0..32 {
                let (lo, hi) = (vals[n * 64 + l], vals[n * 64 + 32 + l]);
                qs[n * 32 + l] = (lo & 0xF) | ((hi & 0xF) << 4);
                qh[l] |= ((lo >> 4) & 1) << (2 * n);
                qh[l] |= ((hi >> 4) & 1) << (2 * n + 1);
            }
        }
        let mut b = Vec::new();
        b.extend(f16b(d));
        b.extend(f16b(dmin));
        b.extend(pack_scales_k4(&sc, &mn));
        b.extend(qh);
        b.extend(qs);
        assert_eq!(b.len(), 176);
        let mut out = [0f32; 256];
        dequantize_block(KFormat::Q5K, &b, &mut out);
        let (d, dmin) = (f16::from_f32(d).to_f32(), f16::from_f32(dmin).to_f32());
        for (i, o) in out.iter().enumerate() {
            let s = i / 32;
            assert_eq!(*o, d * sc[s] as f32 * vals[i] as f32 - dmin * mn[s] as f32, "element {i}");
        }
    }

    #[test]
    fn q6k_combines_four_low_bits_with_two_high_bits_and_signed_scales() {
        let mut r = Lcg(3);
        let d = 0.004f32;
        let sc: Vec<i8> = (0..16).map(|_| r.below(256) as u8 as i8).collect();
        let vals: Vec<u8> = (0..256).map(|_| r.below(64) as u8).collect(); // 6-bit, stored with an offset of 32
        let (mut ql, mut qh) = ([0u8; 128], [0u8; 64]);
        for n in 0..2 {
            for l in 0..32 {
                let v = |k: usize| vals[n * 128 + k * 32 + l];
                ql[n * 64 + l] = (v(0) & 0xF) | ((v(2) & 0xF) << 4);
                ql[n * 64 + l + 32] = (v(1) & 0xF) | ((v(3) & 0xF) << 4);
                qh[n * 32 + l] = (v(0) >> 4) | ((v(1) >> 4) << 2) | ((v(2) >> 4) << 4) | ((v(3) >> 4) << 6);
            }
        }
        let mut b = Vec::new();
        b.extend(ql);
        b.extend(qh);
        b.extend(sc.iter().map(|s| *s as u8));
        b.extend(f16b(d));
        assert_eq!(b.len(), 210);
        let mut out = [0f32; 256];
        dequantize_block(KFormat::Q6K, &b, &mut out);
        let d = f16::from_f32(d).to_f32();
        for (i, o) in out.iter().enumerate() {
            // 16 sub-blocks of 16 consecutive values share a signed scale
            let want = d * (sc[i / 16] as i32 * (vals[i] as i32 - 32)) as f32;
            assert_eq!(*o, want, "element {i}");
        }
    }

    #[test]
    fn q2k_uses_nibble_packed_scales_and_two_bit_values() {
        let mut r = Lcg(4);
        let (d, dmin) = (0.03f32, 0.02f32);
        let scales: Vec<u8> = (0..16).map(|_| r.below(256) as u8).collect();
        let vals: Vec<u8> = (0..256).map(|_| r.below(4) as u8).collect();
        // element index i: group g = i / 16; within a 128-wide half: position j = (i % 128) / 32 picks the shift
        let mut qs = [0u8; 64];
        for n in 0..2 {
            for j in 0..4 {
                for half in 0..2 {
                    for l in 0..16 {
                        let i = n * 128 + j * 32 + half * 16 + l;
                        qs[n * 32 + half * 16 + l] |= vals[i] << (2 * j);
                    }
                }
            }
        }
        let mut b = Vec::new();
        b.extend(&scales);
        b.extend(qs);
        b.extend(f16b(d));
        b.extend(f16b(dmin));
        assert_eq!(b.len(), 84);
        let mut out = [0f32; 256];
        dequantize_block(KFormat::Q2K, &b, &mut out);
        let (d, dmin) = (f16::from_f32(d).to_f32(), f16::from_f32(dmin).to_f32());
        for (i, o) in out.iter().enumerate() {
            let g = i / 16; // sub-block index into `scales`
            let want = d * (scales[g] & 0xF) as f32 * vals[i] as f32 - dmin * (scales[g] >> 4) as f32;
            assert_eq!(*o, want, "element {i}");
        }
    }

    #[test]
    fn q3k_combines_two_bits_a_mask_bit_and_unpacked_six_bit_scales() {
        let mut r = Lcg(5);
        let d = 0.011f32;
        let sc6: Vec<u8> = (0..16).map(|_| r.below(64) as u8).collect(); // stored with an offset of 32
        let vals: Vec<i32> = (0..256).map(|_| r.below(8) as i32 - 4).collect(); // -4..3
        let (mut hmask, mut qs) = ([0u8; 32], [0u8; 64]);
        for n in 0..2 {
            for j in 0..4 {
                for half in 0..2 {
                    for l in 0..16 {
                        let i = n * 128 + j * 32 + half * 16 + l;
                        let v = vals[i];
                        let low = (v & 3) as u8; // two's complement low bits
                        let high_clear = v < 0; // mask bit set means "no -4 offset"
                        qs[n * 32 + half * 16 + l] |= low << (2 * j);
                        if !high_clear {
                            hmask[half * 16 + l] |= 1 << (n * 4 + j);
                        }
                    }
                }
            }
        }
        // pack sixteen 6-bit scales into 12 bytes (low nibbles in 0..8, high two bits shared)
        let mut sraw = [0u8; 12];
        for i in 0..16 {
            let s = sc6[i];
            let (lo, hi) = (s & 0xF, s >> 4);
            let byte = i % 8;
            if i < 8 {
                sraw[byte] |= lo;
            } else {
                sraw[byte] |= lo << 4;
            }
            sraw[8 + (i % 4)] |= hi << (2 * (i / 4));
        }
        let mut b = Vec::new();
        b.extend(hmask);
        b.extend(qs);
        b.extend(sraw);
        b.extend(f16b(d));
        assert_eq!(b.len(), 110);
        let mut out = [0f32; 256];
        dequantize_block(KFormat::Q3K, &b, &mut out);
        let d = f16::from_f32(d).to_f32();
        for (i, o) in out.iter().enumerate() {
            let want = d * (sc6[i / 16] as i32 - 32) as f32 * vals[i] as f32;
            assert_eq!(*o, want, "element {i}");
        }
    }

    #[test]
    #[ignore = "timing; run with --release -- --ignored --nocapture"]
    fn bench_kquant_matvec() {
        let (rows, cols) = (4096, 4096);
        let mut r = Lcg(9);
        for fmt in [KFormat::Q4K, KFormat::Q6K] {
            let mut data: Vec<u8> = (0..rows * fmt.row_bytes(cols)).map(|_| r.below(256) as u8).collect();
            for blk in data.chunks_exact_mut(fmt.block_bytes()) {
                let off = if fmt == KFormat::Q6K { 208 } else { 0 };
                blk[off..off + 2].copy_from_slice(&f16b(0.01));
                if fmt == KFormat::Q4K {
                    blk[2..4].copy_from_slice(&f16b(0.005));
                }
            }
            let m = KMatrix::from_bytes(fmt, rows, cols, data).unwrap();
            let x: Vec<f32> = (0..cols).map(|_| (r.below(2000) as f32 - 1000.0) / 1000.0).collect();
            let mut y = vec![0.0; rows];
            m.matmul_rows(&x, 1, 0, rows, &mut y);
            let t = std::time::Instant::now();
            for _ in 0..5 {
                m.matmul_rows(&x, 1, 0, rows, &mut y);
            }
            let per = t.elapsed().as_secs_f64() / 5.0;
            println!("{fmt:?}: {:.1} ms per 4096x4096 matvec, {:.2} GB/s of weights", per * 1e3, m.data.len() as f64 / per / 1e9);
        }
    }

    #[test]
    fn iq4_nl_indexes_the_codebook_with_each_nibble() {
        let mut r = Lcg(8);
        let d = 0.02f32;
        let idx: Vec<u8> = (0..32).map(|_| r.below(16) as u8).collect();
        let mut b = Vec::new();
        b.extend(f16b(d));
        b.extend((0..16).map(|j| idx[j] | (idx[j + 16] << 4)));
        assert_eq!(b.len(), 18);
        let mut out = [0f32; 32];
        dequantize_block(KFormat::Iq4Nl, &b, &mut out);
        let d = f16::from_f32(d).to_f32();
        for (i, o) in out.iter().enumerate() {
            assert_eq!(*o, d * IQ4_VALUES[idx[i] as usize] as f32, "element {i}");
        }
        assert_eq!(IQ4_VALUES.iter().filter(|v| **v < 0).count(), 8, "the codebook is asymmetric: 8 negative, 8 positive entries");
    }

    #[test]
    fn iq4_xs_applies_six_bit_sub_block_scales() {
        let mut r = Lcg(9);
        let d = 0.01f32;
        let ls: Vec<u8> = (0..8).map(|_| r.below(64) as u8).collect(); // stored with an offset of 32
        let idx: Vec<u8> = (0..256).map(|_| r.below(16) as u8).collect();
        let (mut scales_l, mut scales_h) = ([0u8; 4], 0u16);
        for ib in 0..8 {
            scales_l[ib / 2] |= (ls[ib] & 0xF) << (4 * (ib % 2));
            scales_h |= ((ls[ib] >> 4) as u16 & 3) << (2 * ib);
        }
        let mut qs = [0u8; 128];
        for ib in 0..8 {
            for j in 0..16 {
                qs[ib * 16 + j] = idx[ib * 32 + j] | (idx[ib * 32 + j + 16] << 4);
            }
        }
        let mut b = Vec::new();
        b.extend(f16b(d));
        b.extend(scales_h.to_le_bytes());
        b.extend(scales_l);
        b.extend(qs);
        assert_eq!(b.len(), 136);
        let mut out = [0f32; 256];
        dequantize_block(KFormat::Iq4Xs, &b, &mut out);
        let d = f16::from_f32(d).to_f32();
        for (i, o) in out.iter().enumerate() {
            assert_eq!(*o, d * (ls[i / 32] as i32 - 32) as f32 * IQ4_VALUES[idx[i] as usize] as f32, "element {i}");
        }
    }

    #[test]
    fn q8k_is_scale_times_signed_bytes() {
        let mut r = Lcg(6);
        let d = 0.0173f32;
        let qs: Vec<i8> = (0..256).map(|_| r.below(256) as u8 as i8).collect();
        let mut b = Vec::new();
        b.extend(d.to_le_bytes());
        b.extend(qs.iter().map(|q| *q as u8));
        b.extend([0u8; 32]); // bsums are an acceleration aid and are ignored
        assert_eq!(b.len(), 292);
        let mut out = [0f32; 256];
        dequantize_block(KFormat::Q8K, &b, &mut out);
        for (o, q) in out.iter().zip(&qs) {
            assert_eq!(*o, d * *q as f32);
        }
    }

    #[test]
    fn matrices_validate_their_shape_and_matmul_equals_dequantize_then_dot() {
        let mut r = Lcg(7);
        let (rows, cols) = (5, 512);
        for fmt in KFormat::ALL {
            let data: Vec<u8> = (0..rows * fmt.row_bytes(cols)).map(|_| r.below(256) as u8).collect();
            // keep the f16 scale fields finite by overwriting them is unnecessary: random f16 can be inf/nan,
            // so decode through a copy whose scales are sanitised
            let mut data = data;
            let (off, bb) = (match fmt { KFormat::Q2K => 80, KFormat::Q3K => 108, KFormat::Q4K | KFormat::Q5K | KFormat::Iq4Nl | KFormat::Iq4Xs => 0, KFormat::Q6K => 208, KFormat::Q8K => 0 }, fmt.block_bytes());
            for blk in data.chunks_exact_mut(bb) {
                match fmt {
                    KFormat::Q8K => blk[0..4].copy_from_slice(&0.01f32.to_le_bytes()),
                    KFormat::Q2K | KFormat::Q4K | KFormat::Q5K => {
                        blk[off..off + 2].copy_from_slice(&f16b(0.01));
                        blk[off + 2..off + 4].copy_from_slice(&f16b(0.005));
                    }
                    _ => blk[off..off + 2].copy_from_slice(&f16b(0.01)),
                }
            }
            let m = KMatrix::from_bytes(fmt, rows, cols, data).unwrap();
            let xs: Vec<f32> = (0..3 * cols).map(|_| (r.below(2000) as f32 - 1000.0) / 1000.0).collect();
            let mut out = vec![0.0; 3 * rows];
            m.matmul_rows(&xs, 3, 0, rows, &mut out);
            for b in 0..3 {
                for row in 0..rows {
                    let mut w = vec![0.0; cols];
                    m.dequantize_row(row, &mut w);
                    let want = crate::simd::dot(&w, &xs[b * cols..(b + 1) * cols]);
                    assert_eq!(out[b * rows + row], want, "{fmt:?} row {row} input {b}");
                }
            }
        }
        assert!(KMatrix::from_bytes(KFormat::Q4K, 1, 100, vec![0; 144]).is_none(), "width must be a multiple of 256");
        assert!(KMatrix::from_bytes(KFormat::Q4K, 2, 256, vec![0; 144]).is_none(), "byte count must match");
        assert_eq!(KFormat::parse("q6_k"), Some(KFormat::Q6K));
        assert!((KFormat::Q4K.bits_per_weight() - 4.5).abs() < 1e-9 && (KFormat::Q6K.bits_per_weight() - 6.5625).abs() < 1e-9);
    }
}
