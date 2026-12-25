//! Prepacked Q4_0 and Q8_0 matrices for int8 products (levers 77, 78 and the CPU half of 105).
//!
//! The stored formats keep each row's blocks together, so a kernel handles one row at a time. Here the rows are grouped by
//! sixteen and each group is interleaved so that one 64-byte load holds the same four columns of all sixteen rows, which is what
//! AVX-512 VNNI (`vpdpbusd`) and AMX (`tdpb*`) multiply in one instruction. The bytes are the same values in another order:
//! [`PackedMatrix::row`] gives exactly the stored weights.
//!
//! The result of a (row, input) pair is defined by the portable kernel: for each 32-wide block the products are summed exactly in
//! integers and one fused multiply-add applies `weight scale × activation scale`. Every kernel here reproduces those bits, so
//! batched, single and chunked calls agree, on any machine. The definition differs from [`crate::int8`]'s (one running sum
//! instead of eight), so the two paths can differ in the last bits of a result.

use crate::formats::{BLOCK, Format, QuantMatrix};
use crate::int8::QuantizedActs;
use crate::simd::f16_to_f32;

/// Rows per group.
pub const GROUP: usize = 16;
/// Four-column strips per block.
#[cfg(target_arch = "x86_64")]
const STRIPS: usize = BLOCK / 4;

/// One group's block, Q4_0: 16 f16 scales, then for each pair of strips `(s, s + 4)` 64 bytes whose low nibbles are strip `s` and
/// high nibbles strip `s + 4` (values biased by 8, as stored).
const Q4_BYTES: usize = 32 + 4 * 64;
/// Q8_0: 16 f16 scales, 16 i16 sums of the block's weights, then eight strips of 64 signed bytes.
const Q8_BYTES: usize = 64 + 8 * 64;

#[derive(Clone, Debug, PartialEq)]
pub struct PackedMatrix {
    pub format: Format,
    pub rows: usize,
    pub cols: usize,
    /// Groups in row order (the last padded with zero rows), blocks in column order inside each.
    data: Vec<u8>,
}

/// The kernels, slowest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kernel {
    Portable,
    Avx2,
    /// AVX-512 VNNI.
    Vnni512,
    /// AMX int8 tiles for eight or more inputs, AVX-512 VNNI otherwise.
    Amx,
}

/// The best kernel this machine runs. `WEIGHTSWARM_NO_SIMD`, `WEIGHTSWARM_NO_AVX512` and `WEIGHTSWARM_NO_AMX` turn the faster ones off.
pub fn best_kernel() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        static BEST: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();
        *BEST.get_or_init(|| {
            if !crate::simd::simd_active() {
                return Kernel::Portable;
            }
            if !(is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni"))
            {
                return Kernel::Avx2;
            }
            if std::env::var_os("WEIGHTSWARM_NO_AVX512").is_some() {
                return Kernel::Avx2;
            }
            if std::env::var_os("WEIGHTSWARM_NO_AMX").is_none() && amx::available() {
                Kernel::Amx
            } else {
                Kernel::Vnni512
            }
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    Kernel::Portable
}

/// Whether packing pays on this machine: the portable kernel is only a reference, slower than the unpacked AVX2 one.
pub fn worthwhile() -> bool {
    best_kernel() > Kernel::Portable
}

impl PackedMatrix {
    fn group_block_bytes(fmt: Format) -> usize {
        if fmt == Format::Q4_0 {
            Q4_BYTES
        } else {
            Q8_BYTES
        }
    }

    /// Repacks a Q4_0 or Q8_0 matrix; `None` for other formats.
    pub fn new(m: &QuantMatrix) -> Option<PackedMatrix> {
        if !crate::int8::supports(m.format) || !m.cols.is_multiple_of(BLOCK) || m.rows == 0 {
            return None;
        }
        let (blocks, gb) = (m.cols / BLOCK, Self::group_block_bytes(m.format));
        let (bb, rb) = (m.format.block_bytes(), m.format.row_bytes(m.cols));
        let mut data = vec![0u8; m.rows.div_ceil(GROUP) * blocks * gb];
        if m.format == Format::Q4_0 && !m.rows.is_multiple_of(GROUP) {
            // padding rows: every nibble 8, which is weight zero
            let last = data.len() - blocks * gb;
            for b in data[last..].chunks_exact_mut(gb) {
                b[32..].fill(0x88);
            }
        }
        for r in 0..m.rows {
            let (g, l) = (r / GROUP, r % GROUP);
            let row = &m.data[r * rb..(r + 1) * rb];
            for (b, blk) in row.chunks_exact(bb).enumerate() {
                let out = &mut data[(g * blocks + b) * gb..][..gb];
                out[2 * l..2 * l + 2].copy_from_slice(&blk[..2]);
                if m.format == Format::Q4_0 {
                    // stored: byte j holds column j (low) and column j + 16 (high); strips s < 4 are columns 4s..4s+4
                    for j in 0..16 {
                        out[32 + (j / 4) * 64 + l * 4 + j % 4] = blk[2 + j];
                    }
                } else {
                    let mut sum = 0i16;
                    for j in 0..BLOCK {
                        out[64 + (j / 4) * 64 + l * 4 + j % 4] = blk[2 + j];
                        sum += blk[2 + j] as i8 as i16;
                    }
                    out[32 + 2 * l..34 + 2 * l].copy_from_slice(&sum.to_le_bytes());
                }
            }
        }
        Some(PackedMatrix {
            format: m.format,
            rows: m.rows,
            cols: m.cols,
            data,
        })
    }

    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// Weight `j` of lane `l` in a group block, as the signed integer the scale multiplies.
    #[inline(always)]
    fn weight(fmt: Format, blk: &[u8], l: usize, j: usize) -> i32 {
        if fmt == Format::Q4_0 {
            let b = blk[32 + (j % 16 / 4) * 64 + l * 4 + j % 4];
            (if j < 16 { b & 0xF } else { b >> 4 }) as i32 - 8
        } else {
            blk[64 + (j / 4) * 64 + l * 4 + j % 4] as i8 as i32
        }
    }

    fn scale(blk: &[u8], l: usize) -> f32 {
        f16_to_f32(u16::from_le_bytes([blk[2 * l], blk[2 * l + 1]]))
    }

    /// Row `r` as floats, the same values the unpacked matrix decodes to.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        assert!(r < self.rows && out.len() == self.cols);
        let gb = Self::group_block_bytes(self.format);
        let blocks = self.cols / BLOCK;
        for (b, o) in out.chunks_exact_mut(BLOCK).enumerate() {
            let blk = &self.data[(r / GROUP * blocks + b) * gb..][..gb];
            let d = Self::scale(blk, r % GROUP);
            for (j, v) in o.iter_mut().enumerate() {
                *v = Self::weight(self.format, blk, r % GROUP, j) as f32 * d;
            }
        }
    }

    /// `out[b * n + r]` = row `first + r` · input `b`, for `n` rows from any starting row.
    pub fn matmul_rows(&self, acts: &[QuantizedActs], first: usize, n: usize, out: &mut [f32]) {
        self.matmul_rows_with(best_kernel(), acts, first, n, out)
    }

    fn matmul_rows_with(
        &self,
        kernel: Kernel,
        acts: &[QuantizedActs],
        first: usize,
        n: usize,
        out: &mut [f32],
    ) {
        assert!(first + n <= self.rows, "row range out of bounds");
        assert_eq!(out.len(), acts.len() * n);
        assert!(acts.iter().all(|a| a.q.len() == self.cols));
        if n == 0 || acts.is_empty() {
            return;
        }
        let gbytes = self.cols / BLOCK * Self::group_block_bytes(self.format);
        #[cfg(target_arch = "x86_64")]
        let _tiles = (kernel == Kernel::Amx && acts.len() >= amx::MIN_INPUTS).then(amx::Tiles::new);
        // sixteen results per input, copied out so that any row range works
        let mut tmp = [[0f32; GROUP]; MAX_INPUTS];
        for (c, chunk) in acts.chunks(MAX_INPUTS).enumerate() {
            #[cfg(target_arch = "x86_64")]
            let laid = (kernel == Kernel::Amx && chunk.len() >= amx::MIN_INPUTS)
                .then(|| amx::lay_out(chunk));
            let mut g = first / GROUP;
            while g * GROUP < first + n {
                let group = &self.data[g * gbytes..(g + 1) * gbytes];
                match kernel {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `best_kernel` (or the tests' own check) found the features; the tile configuration is loaded.
                    Kernel::Amx if laid.is_some() => unsafe {
                        amx::group(self.format, group, chunk, laid.as_ref().unwrap(), &mut tmp)
                    },
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: as above.
                    Kernel::Vnni512 | Kernel::Amx => unsafe {
                        vnni::group(self.format, group, chunk, &mut tmp)
                    },
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: as above.
                    Kernel::Avx2 => unsafe { avx2::group(self.format, group, chunk, &mut tmp) },
                    _ => portable_group(self.format, group, chunk, &mut tmp),
                }
                let (lo, hi) = (first.max(g * GROUP), (first + n).min((g + 1) * GROUP));
                for (i, t) in tmp[..chunk.len()].iter().enumerate() {
                    out[(c * MAX_INPUTS + i) * n + lo - first..][..hi - lo]
                        .copy_from_slice(&t[lo - g * GROUP..hi - g * GROUP]);
                }
                g += 1;
            }
        }
    }
}

/// Inputs handled together.
const MAX_INPUTS: usize = 16;

/// Whether block `b` of every input is zero, so that the weights under it need not be read (sparse activations, see
/// [`crate::activation::silence`]).
#[inline(always)]
#[cfg(target_arch = "x86_64")]
fn silent(acts: &[QuantizedActs], b: usize) -> bool {
    acts.iter().all(|a| a.scales[b] == 0.0)
}

fn portable_group(fmt: Format, group: &[u8], acts: &[QuantizedActs], out: &mut [[f32; GROUP]]) {
    for (a, o) in acts.iter().zip(out) {
        *o = [0.0; GROUP];
        let gb = PackedMatrix::group_block_bytes(fmt);
        for (b, blk) in group.chunks_exact(gb).enumerate() {
            if a.scales[b] == 0.0 {
                continue; // an input block of zeros
            }
            let q = &a.q[b * BLOCK..(b + 1) * BLOCK];
            for (l, acc) in o.iter_mut().enumerate() {
                let sum: i32 = (0..BLOCK)
                    .map(|j| PackedMatrix::weight(fmt, blk, l, j) * q[j] as i32)
                    .sum();
                *acc = (sum as f32).mul_add(PackedMatrix::scale(blk, l) * a.scales[b], *acc);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// Sixteen rows against each input in turn, two at a time.
    ///
    /// # Safety
    /// AVX2, FMA and F16C must be available; slices as in `vnni::group`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn group(
        fmt: Format,
        group: &[u8],
        acts: &[QuantizedActs],
        out: &mut [[f32; GROUP]],
    ) {
        // SAFETY: the caller's guarantees.
        unsafe {
            let pairs = acts.len() / 2 * 2;
            for i in (0..pairs).step_by(2) {
                some::<2>(fmt, group, &acts[i..], &mut out[i..]);
            }
            if pairs < acts.len() {
                some::<1>(fmt, group, &acts[pairs..], &mut out[pairs..]);
            }
        }
    }

    #[allow(clippy::needless_range_loop)] // inputs and halves index several arrays in step
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn some<const N: usize>(
        fmt: Format,
        group: &[u8],
        acts: &[QuantizedActs],
        out: &mut [[f32; GROUP]],
    ) {
        let gb = PackedMatrix::group_block_bytes(fmt);
        let q: [*const i8; N] = std::array::from_fn(|i| acts[i].q.as_ptr());
        let s: [*const f32; N] = std::array::from_fn(|i| acts[i].scales.as_ptr());
        let ones = _mm256_set1_epi16(1);
        // SAFETY: loads stay inside one group block, one 32-block and one scale of each input.
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 2]; N];
            for b in 0..group.len() / gb {
                if silent(&acts[..N], b) {
                    continue;
                }
                let p = group.as_ptr().add(b * gb);
                for k in 0..gb / 64 {
                    _mm_prefetch::<_MM_HINT_T0>(p.add(4096 + 64 * k) as *const i8);
                }
                let strip = |i: usize, k: usize| {
                    let x = q[i].add(b * BLOCK) as *const i32;
                    _mm256_set1_epi32(x.add(k).read_unaligned())
                };
                // eight rows of the sixteen at a time
                for h in 0..2 {
                    let mut sums = [_mm256_setzero_si256(); N];
                    if fmt == Format::Q4_0 {
                        // nibbles are at most 15, so eight strips of pair sums (15·127·2 each) fit in 16 bits
                        let mask = _mm256_set1_epi8(0x0F);
                        for k in 0..4 {
                            let v = _mm256_loadu_si256(p.add(32 + 64 * k + 32 * h) as *const _);
                            let lo = _mm256_and_si256(v, mask);
                            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask);
                            for i in 0..N {
                                let t = _mm256_add_epi16(
                                    _mm256_maddubs_epi16(lo, strip(i, k)),
                                    _mm256_maddubs_epi16(hi, strip(i, k + 4)),
                                );
                                sums[i] = _mm256_add_epi16(sums[i], t);
                            }
                        }
                        for i in 0..N {
                            // take away 8·Σ a (the stored nibbles are w + 8)
                            let x = _mm256_loadu_si256(q[i].add(b * BLOCK) as *const __m256i);
                            let f = _mm256_madd_epi16(
                                _mm256_maddubs_epi16(_mm256_set1_epi8(1), x),
                                _mm256_set1_epi16(8),
                            );
                            let f = _mm_add_epi32(
                                _mm256_castsi256_si128(f),
                                _mm256_extracti128_si256::<1>(f),
                            );
                            let f = _mm_add_epi32(f, _mm_unpackhi_epi64(f, f));
                            let f = _mm_add_epi32(f, _mm_shuffle_epi32::<1>(f));
                            sums[i] = _mm256_sub_epi32(
                                _mm256_madd_epi16(sums[i], ones),
                                _mm256_broadcastd_epi32(f),
                            );
                        }
                    } else {
                        for k in 0..STRIPS {
                            let w = _mm256_loadu_si256(p.add(64 + 64 * k + 32 * h) as *const _);
                            // |w| ≤ 128 unsigned times a with w's sign (|a| ≤ 127): pair sums stay below 2¹⁵
                            let aw = _mm256_abs_epi8(w);
                            for i in 0..N {
                                let t = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(strip(i, k), w));
                                sums[i] = _mm256_add_epi32(sums[i], _mm256_madd_epi16(t, ones));
                            }
                        }
                    }
                    let d = _mm256_cvtph_ps(_mm_loadu_si128(p.add(16 * h) as *const __m128i));
                    for i in 0..N {
                        let scale = _mm256_mul_ps(d, _mm256_set1_ps(*s[i].add(b)));
                        acc[i][h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[i]), scale, acc[i][h]);
                    }
                }
            }
            for i in 0..N {
                _mm256_storeu_ps(out[i].as_mut_ptr(), acc[i][0]);
                _mm256_storeu_ps(out[i].as_mut_ptr().add(8), acc[i][1]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod vnni {
    use super::*;
    use std::arch::x86_64::*;

    /// Sixteen rows against up to [`MAX_INPUTS`] inputs.
    ///
    /// # Safety
    /// AVX-512 F, BW and VNNI, AVX2 and F16C must be available; `group` holds whole group blocks, every input one 32-block per
    /// group block, and `out` one entry per input.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vnni")]
    pub unsafe fn group(
        fmt: Format,
        group: &[u8],
        acts: &[QuantizedActs],
        out: &mut [[f32; GROUP]],
    ) {
        let mut at = 0;
        // SAFETY: the caller's guarantees; each call covers `N` of the inputs.
        unsafe {
            while acts.len() - at >= 8 {
                some::<8>(fmt, group, &acts[at..], &mut out[at..]);
                at += 8;
            }
            while acts.len() - at >= 4 {
                some::<4>(fmt, group, &acts[at..], &mut out[at..]);
                at += 4;
            }
            while acts.len() > at {
                some::<1>(fmt, group, &acts[at..], &mut out[at..]);
                at += 1;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vnni")]
    unsafe fn some<const N: usize>(
        fmt: Format,
        group: &[u8],
        acts: &[QuantizedActs],
        out: &mut [[f32; GROUP]],
    ) {
        let gb = PackedMatrix::group_block_bytes(fmt);
        let q: [*const i8; N] = std::array::from_fn(|i| acts[i].q.as_ptr());
        let s: [*const f32; N] = std::array::from_fn(|i| acts[i].scales.as_ptr());
        // SAFETY: loads stay inside one group block, one 32-block and one scale of each input.
        unsafe {
            let mut acc = [_mm512_setzero_ps(); N];
            for b in 0..group.len() / gb {
                if silent(&acts[..N], b) {
                    continue;
                }
                let p = group.as_ptr().add(b * gb);
                for k in 0..gb / 64 {
                    _mm_prefetch::<_MM_HINT_T0>(p.add(4096 + 64 * k) as *const i8);
                }
                let mut sums = [_mm512_setzero_si512(); N];
                if fmt == Format::Q4_0 {
                    // Σ w·a = Σ (w + 8)·a − 8·Σ a, with w + 8 the stored unsigned nibble
                    let mask = _mm512_set1_epi8(0x0F);
                    for k in 0..4 {
                        let v = _mm512_loadu_si512(p.add(32 + 64 * k) as *const __m512i);
                        let lo = _mm512_and_si512(v, mask);
                        let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(v), mask);
                        for i in 0..N {
                            let x = q[i].add(b * BLOCK) as *const i32;
                            let a = _mm512_set1_epi32(x.add(k).read_unaligned());
                            let c = _mm512_set1_epi32(x.add(k + 4).read_unaligned());
                            sums[i] = _mm512_dpbusd_epi32(sums[i], lo, a);
                            sums[i] = _mm512_dpbusd_epi32(sums[i], hi, c);
                        }
                    }
                    for i in 0..N {
                        let x = _mm256_loadu_si256(q[i].add(b * BLOCK) as *const __m256i);
                        let ones = _mm256_set1_epi8(1);
                        let pairs =
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ones, x), _mm256_set1_epi16(8));
                        let f = _mm_add_epi32(
                            _mm256_castsi256_si128(pairs),
                            _mm256_extracti128_si256::<1>(pairs),
                        );
                        let f = _mm_add_epi32(f, _mm_unpackhi_epi64(f, f));
                        let f = _mm_add_epi32(f, _mm_shuffle_epi32::<1>(f));
                        sums[i] = _mm512_sub_epi32(sums[i], _mm512_broadcastd_epi32(f));
                    }
                } else {
                    // Σ w·a = Σ w·(a + 128) − 128·Σ w, with a + 128 unsigned and Σ w stored
                    for k in 0..STRIPS {
                        let w = _mm512_loadu_si512(p.add(64 + 64 * k) as *const __m512i);
                        for i in 0..N {
                            let x = (q[i].add(b * BLOCK) as *const i32).add(k).read_unaligned();
                            let a = _mm512_set1_epi32(x ^ 0x8080_8080u32 as i32);
                            sums[i] = _mm512_dpbusd_epi32(sums[i], a, w);
                        }
                    }
                    let ws = _mm512_cvtepi16_epi32(_mm256_loadu_si256(p.add(32) as *const __m256i));
                    let ws = _mm512_slli_epi32::<7>(ws);
                    for v in &mut sums {
                        *v = _mm512_sub_epi32(*v, ws);
                    }
                }
                let d = _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i));
                for i in 0..N {
                    let scale = _mm512_mul_ps(d, _mm512_set1_ps(*s[i].add(b)));
                    acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sums[i]), scale, acc[i]);
                }
            }
            for i in 0..N {
                _mm512_storeu_ps(out[i].as_mut_ptr(), acc[i]);
            }
        }
    }
}

/// AMX int8 tiles. The instructions are written as inline assembly because the intrinsics are not in stable Rust.
#[cfg(target_arch = "x86_64")]
mod amx {
    use super::*;
    use std::arch::asm;
    use std::arch::x86_64::*;

    /// Below this many inputs a tile is mostly empty and the VNNI kernel is as fast.
    pub const MIN_INPUTS: usize = 8;

    /// CPU support, and on Linux the kernel's permission to use tile state (it is off until a process asks).
    pub fn available() -> bool {
        // CPUID leaf 7: EDX bit 24 = AMX-TILE, bit 25 = AMX-INT8
        let has = __cpuid(0).eax >= 7 && __cpuid_count(7, 0).edx >> 24 & 3 == 3;
        has && permitted()
    }

    #[cfg(target_os = "linux")]
    fn permitted() -> bool {
        const SYS_ARCH_PRCTL: i64 = 158;
        const ARCH_REQ_XCOMP_PERM: i64 = 0x1023;
        const XFEATURE_XTILEDATA: i64 = 18;
        let mut ret = SYS_ARCH_PRCTL;
        // SAFETY: arch_prctl(ARCH_REQ_XCOMP_PERM, XTILEDATA) reads no memory; it grants this process tile state or fails.
        unsafe {
            asm!("syscall", inout("rax") ret, in("rdi") ARCH_REQ_XCOMP_PERM, in("rsi") XFEATURE_XTILEDATA,
                 out("rcx") _, out("r11") _, options(nostack));
        }
        ret == 0
    }

    #[cfg(not(target_os = "linux"))]
    fn permitted() -> bool {
        false
    }

    #[repr(C, align(64))]
    struct Config {
        palette: u8,
        start_row: u8,
        reserved: [u8; 14],
        colsb: [u16; 16],
        rows: [u8; 16],
    }

    /// The tile configuration while alive: tmm0 sums (16×16 i32), tmm1 activations (16 inputs × 32 bytes), tmm2 weights
    /// (8 strips × 64 bytes). Tile state is per thread, so this must not leave the thread that made it.
    pub struct Tiles(std::marker::PhantomData<*const ()>);

    impl Tiles {
        pub fn new() -> Tiles {
            let mut c = Config {
                palette: 1,
                start_row: 0,
                reserved: [0; 14],
                colsb: [0; 16],
                rows: [0; 16],
            };
            (c.colsb[0], c.rows[0]) = (64, 16);
            (c.colsb[1], c.rows[1]) = (32, 16);
            (c.colsb[2], c.rows[2]) = (64, 8);
            // SAFETY: only reached after `available`; `c` is a valid 64-byte configuration for palette 1.
            unsafe { asm!("ldtilecfg [{}]", in(reg) &c, options(nostack, readonly)) };
            Tiles(std::marker::PhantomData)
        }
    }

    impl Drop for Tiles {
        fn drop(&mut self) {
            // SAFETY: releases the state `new` configured.
            unsafe { asm!("tilerelease", options(nostack, nomem)) };
        }
    }

    /// The inputs rearranged as tiles: per block, sixteen inputs × 32 bytes; and per block and input `8 · Σ a` (for Q4_0).
    pub struct Laid {
        tiles: Vec<[[i8; BLOCK]; MAX_INPUTS]>,
        sum8: Vec<[i32; MAX_INPUTS]>,
    }

    pub fn lay_out(acts: &[QuantizedActs]) -> Laid {
        let blocks = acts[0].scales.len();
        let mut l = Laid {
            tiles: vec![[[0; BLOCK]; MAX_INPUTS]; blocks],
            sum8: vec![[0; MAX_INPUTS]; blocks],
        };
        for (i, a) in acts.iter().enumerate() {
            for (b, q) in a.q.chunks_exact(BLOCK).enumerate() {
                l.tiles[b][i].copy_from_slice(q);
                l.sum8[b][i] = 8 * q.iter().map(|v| *v as i32).sum::<i32>();
            }
        }
        l
    }

    #[repr(C, align(64))]
    struct Sums([[i32; GROUP]; MAX_INPUTS]);
    #[repr(C, align(64))]
    struct Strips([[u8; 64]; STRIPS]);

    /// Sixteen rows against up to sixteen inputs.
    ///
    /// # Safety
    /// [`available`] returned true, a [`Tiles`] is alive on this thread, AVX-512 F/BW are available, and the slices are as in
    /// `vnni::group`, with `laid` made from `acts`.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw")]
    pub unsafe fn group(
        fmt: Format,
        group: &[u8],
        acts: &[QuantizedActs],
        laid: &Laid,
        out: &mut [[f32; GROUP]],
    ) {
        let gb = PackedMatrix::group_block_bytes(fmt);
        let n = acts.len();
        let mut sums = Sums([[0; GROUP]; MAX_INPUTS]);
        let mut strips = Strips([[0; 64]; STRIPS]);
        // SAFETY: tile loads read 16×32 bytes of `laid`, 8×64 bytes of weights; the store writes `sums`; vector loads stay
        // inside one group block.
        unsafe {
            let mut acc = [_mm512_setzero_ps(); MAX_INPUTS];
            let mask = _mm512_set1_epi8(0x0F);
            for b in 0..group.len() / gb {
                if silent(acts, b) {
                    continue;
                }
                let p = group.as_ptr().add(b * gb);
                let a = laid.tiles[b].as_ptr();
                let s = sums.0.as_mut_ptr();
                if fmt == Format::Q4_0 {
                    for k in 0..4 {
                        let v = _mm512_loadu_si512(p.add(32 + 64 * k) as *const __m512i);
                        let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(v), mask);
                        let to = strips.0.as_mut_ptr();
                        _mm512_store_si512(to.add(k) as *mut __m512i, _mm512_and_si512(v, mask));
                        _mm512_store_si512(to.add(k + 4) as *mut __m512i, hi);
                    }
                    asm!(
                        "tilezero tmm0",
                        "tileloadd tmm1, [{a} + {ca}*1]",
                        "tileloadd tmm2, [{w} + {cw}*1]",
                        "tdpbsud tmm0, tmm1, tmm2",
                        "tilestored [{s} + {cw}*1], tmm0",
                        a = in(reg) a, ca = in(reg) 32usize, w = in(reg) strips.0.as_ptr(),
                        cw = in(reg) 64usize, s = in(reg) s, options(nostack)
                    );
                } else {
                    asm!(
                        "tilezero tmm0",
                        "tileloadd tmm1, [{a} + {ca}*1]",
                        "tileloadd tmm2, [{w} + {cw}*1]",
                        "tdpbssd tmm0, tmm1, tmm2",
                        "tilestored [{s} + {cw}*1], tmm0",
                        a = in(reg) a, ca = in(reg) 32usize, w = in(reg) p.add(64),
                        cw = in(reg) 64usize, s = in(reg) s, options(nostack)
                    );
                }
                let d = _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i));
                for i in 0..n {
                    let mut v = _mm512_load_si512(s.add(i) as *const __m512i);
                    if fmt == Format::Q4_0 {
                        v = _mm512_sub_epi32(v, _mm512_set1_epi32(laid.sum8[b][i]));
                    }
                    let scale = _mm512_mul_ps(d, _mm512_set1_ps(acts[i].scales[b]));
                    acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v), scale, acc[i]);
                }
            }
            for i in 0..n {
                _mm512_storeu_ps(out[i].as_mut_ptr(), acc[i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::int8::quantize_batch;

    fn data(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn kernels() -> Vec<Kernel> {
        [Kernel::Portable, Kernel::Avx2, Kernel::Vnni512, Kernel::Amx]
            .into_iter()
            .filter(|k| *k <= best_kernel())
            .collect()
    }

    #[test]
    fn packing_keeps_every_weight() {
        let (rows, cols) = (37, 96);
        for fmt in [Format::Q4_0, Format::Q8_0] {
            let m = QuantMatrix::quantize(fmt, &data(rows * cols, 1), cols, None);
            let (p, d) = (PackedMatrix::new(&m).unwrap(), m.dequantize());
            let mut row = vec![0.0; cols];
            for r in 0..rows {
                p.row(r, &mut row);
                assert_eq!(row, d[r * cols..(r + 1) * cols], "{fmt:?} row {r}");
            }
        }
        let f = QuantMatrix::quantize(Format::Q5_0, &data(64, 1), 32, None);
        assert!(PackedMatrix::new(&f).is_none());
    }

    #[test]
    fn every_kernel_gives_the_portable_bits_for_any_batch_and_row_range() {
        let (rows, cols) = (53, 160);
        eprintln!("kernels: {:?}", kernels());
        for fmt in [Format::Q4_0, Format::Q8_0] {
            let m = QuantMatrix::quantize(fmt, &data(rows * cols, 2), cols, None);
            let p = PackedMatrix::new(&m).unwrap();
            for batch in [1, 3, 4, 8, 13, 16, 17, 40] {
                let mut xs = data(batch * cols, 3);
                // blocks of zeros: one for every input, one for only some of them
                for (i, x) in xs.chunks_exact_mut(cols).enumerate() {
                    x[32..64].fill(0.0);
                    if i % 3 == 0 {
                        x[96..128].fill(0.0);
                    }
                }
                let acts = quantize_batch(&xs, cols, batch);
                let mut want = vec![0.0; batch * rows];
                p.matmul_rows_with(Kernel::Portable, &acts, 0, rows, &mut want);
                for k in kernels() {
                    for (first, n) in [(0, rows), (5, 30), (16, 16), (40, 13), (17, 1)] {
                        let mut got = vec![0.0; batch * n];
                        p.matmul_rows_with(k, &acts, first, n, &mut got);
                        for b in 0..batch {
                            assert_eq!(
                                got[b * n..(b + 1) * n],
                                want[b * rows + first..b * rows + first + n],
                                "{k:?} {fmt:?} batch {batch} rows {first}+{n}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_result_is_the_int8_paths_up_to_rounding() {
        let (rows, cols) = (32, 512);
        for fmt in [Format::Q4_0, Format::Q8_0] {
            let m = QuantMatrix::quantize(fmt, &data(rows * cols, 4), cols, None);
            let xs = data(2 * cols, 5);
            let (mut a, mut b) = (vec![0.0; 2 * rows], vec![0.0; 2 * rows]);
            crate::int8::matmul_rows(fmt, &m.data, cols, &xs, 2, 0, rows, &mut a);
            let acts = quantize_batch(&xs, cols, 2);
            PackedMatrix::new(&m)
                .unwrap()
                .matmul_rows(&acts, 0, rows, &mut b);
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() < 1e-4, "{x} vs {y}");
            }
        }
    }

    #[test]
    fn extreme_values_do_not_saturate() {
        // the largest magnitudes a file can hold: weights −128, activations ±127
        let cols = 64;
        for (fmt, byte) in [
            (Format::Q8_0, 0x80u8),
            (Format::Q8_0, 0x7F),
            (Format::Q4_0, 0x00),
        ] {
            let mut bytes = Vec::new();
            for _ in 0..16 * cols / 32 {
                bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
                bytes.extend(std::iter::repeat_n(byte, fmt.block_bytes() - 2));
            }
            let m = QuantMatrix::from_bytes(fmt, 16, cols, bytes).unwrap();
            let p = PackedMatrix::new(&m).unwrap();
            let w = if fmt == Format::Q4_0 {
                -8.0
            } else {
                byte as i8 as f32
            };
            let acts = quantize_batch(&vec![127.0; 9 * cols], cols, 9);
            for k in kernels() {
                let mut y = vec![0.0; 9 * 16];
                p.matmul_rows_with(k, &acts, 0, 16, &mut y);
                assert!(
                    y.iter().all(|v| *v == w * 127.0 * cols as f32),
                    "{k:?} {fmt:?} {}",
                    y[0]
                );
            }
        }
    }
}
