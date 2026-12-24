//! Element-wise functions a transformer spends real time in outside its matrix products: the exponential behind
//! softmax, SiLU and GELU, and the weighted sum of value rows in attention.
//!
//! Each is written once as plain lane-wise code with explicit fused multiply-adds and compiled for the portable
//! baseline and for AVX2, so the bits are the same whichever runs. `exp` is within 2 ulp of the exact value.

const LANES: usize = 16;

/// `eˣ`; 0 below −87 (where the true value is under 2⁻¹²⁵), saturating at `e⁸⁸`. NaN stays NaN.
#[inline(always)]
fn exp1(x: f32) -> f32 {
    const ROUND: f32 = 12_582_912.0; // 1.5 · 2²³: adding it leaves the nearest integer in the low mantissa bits
    let c = x.clamp(-87.0, 88.0); // NaN stays NaN
    let t = c.mul_add(std::f32::consts::LOG2_E, ROUND);
    let n = t - ROUND;
    // ln 2 in two parts, the first exact in few bits so that `n · hi` is exact
    let r = n.mul_add(-0.693_359_4, c);
    let r = n.mul_add(2.121_944_4e-4, r);
    let mut p = 1.0 / 5040.0;
    p = r.mul_add(p, 1.0 / 720.0);
    p = r.mul_add(p, 1.0 / 120.0);
    p = r.mul_add(p, 1.0 / 24.0);
    p = r.mul_add(p, 1.0 / 6.0);
    p = r.mul_add(p, 0.5);
    p = r.mul_add(p, 1.0);
    p = r.mul_add(p, 1.0);
    let scale = f32::from_bits((t.to_bits().wrapping_sub(ROUND.to_bits()).wrapping_add(127)) << 23);
    let y = p * scale;
    if x < -87.0 { 0.0 } else { y }
}

/// `x / (1 + e⁻ˣ)`
#[inline(always)]
fn silu1(x: f32) -> f32 {
    x / (1.0 + exp1(-x))
}

/// `½·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`, computed as `x / (1 + e^(−2y))`, which is the same function without the
/// cancellation for negative `x`.
#[inline(always)]
fn gelu_tanh1(x: f32) -> f32 {
    const K: f32 = 0.797_884_6; // √(2/π)
    x / (1.0 + exp1(-2.0 * (K * (x + 0.044_715 * x * x * x))))
}

pub fn exp(x: f32) -> f32 {
    exp1(x)
}

pub fn silu(x: f32) -> f32 {
    silu1(x)
}

pub fn gelu_tanh(x: f32) -> f32 {
    gelu_tanh1(x)
}

/// Compiles `$body` twice and picks at run time.
macro_rules! dispatched {
    ($(#[$doc:meta])* pub fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? $body:block) => {
        $(#[$doc])*
        pub fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn body($($arg: $ty),*) $(-> $ret)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn avx2($($arg: $ty),*) $(-> $ret)? {
                    body($($arg),*)
                }
                if crate::simd::use_avx2() {
                    // SAFETY: AVX2 and FMA support verified by `use_avx2`.
                    return unsafe { avx2($($arg),*) };
                }
            }
            body($($arg),*)
        }
    };
}

dispatched! {
    /// `x ← silu(x)`
    pub fn silu_all(x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = silu1(*v);
        }
    }
}

dispatched! {
    /// `gate ← silu(gate) · up`
    pub fn silu_gate(gate: &mut [f32], up: &[f32]) {
        for (g, u) in gate.iter_mut().zip(up) {
            *g = silu1(*g) * u;
        }
    }
}

dispatched! {
    /// `x ← gelu_tanh(x)`
    pub fn gelu_tanh_all(x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = gelu_tanh1(*v);
        }
    }
}

dispatched! {
    /// `gate ← gelu_tanh(gate) · up`
    pub fn gelu_tanh_gate(gate: &mut [f32], up: &[f32]) {
        for (g, u) in gate.iter_mut().zip(up) {
            *g = gelu_tanh1(*g) * u;
        }
    }
}

dispatched! {
    /// In-place softmax with the usual subtraction of the maximum. All-infinite input gives the uniform distribution.
    pub fn softmax(x: &mut [f32]) {
        let mut top = [f32::NEG_INFINITY; LANES];
        for c in x.chunks(LANES) {
            for (t, v) in top.iter_mut().zip(c) {
                *t = if *v > *t { *v } else { *t };
            }
        }
        let m = top.iter().fold(f32::NEG_INFINITY, |a, b| if *b > a { *b } else { a });
        if !m.is_finite() {
            let n = x.len() as f32;
            x.fill(1.0 / n);
            return;
        }
        let mut sums = [0f32; LANES];
        let mut chunks = x.chunks_exact_mut(LANES);
        for c in &mut chunks {
            for (v, s) in c.iter_mut().zip(&mut sums) {
                *v = exp1(*v - m);
                *s += *v;
            }
        }
        for (v, s) in chunks.into_remainder().iter_mut().zip(&mut sums) {
            *v = exp1(*v - m);
            *s += *v;
        }
        let inv = 1.0 / sums.iter().sum::<f32>();
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

dispatched! {
    /// Σ x² in double precision (the statistic behind RMS normalisation).
    pub fn sum_squares(x: &[f32]) -> f64 {
        let mut sums = [0f64; LANES];
        for c in x.chunks(LANES) {
            for (s, v) in sums.iter_mut().zip(c) {
                *s += (*v as f64) * (*v as f64);
            }
        }
        sums.iter().sum()
    }
}

/// `out += Σᵢ w[i] · rows[i·stride .. i·stride + out.len()]`, added in the order of `i` with fused multiply-adds, so splitting
/// the rows over several calls changes nothing.
pub fn add_weighted(out: &mut [f32], w: &[f32], rows: &[f32], stride: usize) {
    if w.is_empty() {
        return;
    }
    assert!(rows.len() >= (w.len() - 1) * stride + out.len());
    #[cfg(target_arch = "x86_64")]
    if crate::simd::use_avx512() {
        // SAFETY: AVX-512 F verified; the assertion above bounds every row.
        let done = unsafe { add_weighted_avx512(out, w, rows, stride) };
        if done == out.len() {
            return;
        }
        // SAFETY: as below, for the columns that are left.
        return unsafe { add_weighted_avx2(&mut out[done..], w, &rows[done..], stride) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::use_avx2() {
        // SAFETY: AVX2 and FMA verified; the assertion above bounds every row.
        return unsafe { add_weighted_avx2(out, w, rows, stride) };
    }
    for (i, wi) in w.iter().enumerate() {
        for (o, v) in out.iter_mut().zip(&rows[i * stride..]) {
            *o = wi.mul_add(*v, *o);
        }
    }
}

/// # Safety
/// AVX2 and FMA must be available and `rows` must hold `w.len()` rows of `out.len()` values `stride` apart.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_weighted_avx2(out: &mut [f32], w: &[f32], rows: &[f32], stride: usize) {
    use std::arch::x86_64::*;
    let n = out.len();
    let (o, r) = (out.as_mut_ptr(), rows.as_ptr());
    let mut d = 0;
    // SAFETY: `d + 64 <= n` (then `d + 8 <= n`, then `d < n`) keeps every access inside `out` and inside its row.
    unsafe {
        // 64 columns at a time stay in registers over all rows
        while d + 64 <= n {
            let mut acc: [__m256; 8] = std::array::from_fn(|k| _mm256_loadu_ps(o.add(d + 8 * k)));
            for (i, wi) in w.iter().enumerate() {
                let (p, wv) = (r.add(i * stride + d), _mm256_set1_ps(*wi));
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p.add(8 * k)), *a);
                }
            }
            for (k, a) in acc.iter().enumerate() {
                _mm256_storeu_ps(o.add(d + 8 * k), *a);
            }
            d += 64;
        }
        while d + 8 <= n {
            let mut a = _mm256_loadu_ps(o.add(d));
            for (i, wi) in w.iter().enumerate() {
                a = _mm256_fmadd_ps(
                    _mm256_set1_ps(*wi),
                    _mm256_loadu_ps(r.add(i * stride + d)),
                    a,
                );
            }
            _mm256_storeu_ps(o.add(d), a);
            d += 8;
        }
        while d < n {
            let mut a = *o.add(d);
            for (i, wi) in w.iter().enumerate() {
                a = wi.mul_add(*r.add(i * stride + d), a);
            }
            *o.add(d) = a;
            d += 1;
        }
    }
}

/// The first `out.len() / 64 * 64` columns; returns how many it did.
///
/// # Safety
/// As [`add_weighted_avx2`], with AVX-512 F.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_weighted_avx512(out: &mut [f32], w: &[f32], rows: &[f32], stride: usize) -> usize {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx512f")]
    unsafe fn columns<const K: usize>(o: *mut f32, w: &[f32], r: *const f32, stride: usize) {
        // SAFETY: the caller guarantees 16·K columns in `o` and in every row.
        unsafe {
            let mut acc: [__m512; K] = std::array::from_fn(|k| _mm512_loadu_ps(o.add(16 * k)));
            for (i, wi) in w.iter().enumerate() {
                let (p, wv) = (r.add(i * stride), _mm512_set1_ps(*wi));
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = _mm512_fmadd_ps(wv, _mm512_loadu_ps(p.add(16 * k)), *a);
                }
            }
            for (k, a) in acc.iter().enumerate() {
                _mm512_storeu_ps(o.add(16 * k), *a);
            }
        }
    }
    let n = out.len() / 64 * 64;
    let (o, r) = (out.as_mut_ptr(), rows.as_ptr());
    let mut d = 0;
    // SAFETY: `d + 128 <= n`, then `d + 64 <= n`.
    unsafe {
        while d + 128 <= n {
            columns::<8>(o.add(d), w, r.add(d), stride);
            d += 128;
        }
        if d < n {
            columns::<4>(o.add(d), w, r.add(d), stride);
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_accurate_and_handles_the_extremes() {
        let mut worst = 0f64;
        for i in -86_000..88_000 {
            let x = i as f32 * 0.001 + 0.000_37;
            let (got, want) = (exp(x) as f64, (x as f64).exp());
            worst = worst.max(((got - want) / want).abs());
        }
        assert!(worst < 2.0 * f32::EPSILON as f64, "relative error {worst}");
        assert_eq!(
            (exp(0.0), exp(f32::NEG_INFINITY), exp(-200.0)),
            (1.0, 0.0, 0.0)
        );
        assert!(exp(500.0) > 1e38 && exp(f32::NAN).is_nan());
    }

    #[test]
    fn activations_match_their_definitions() {
        for i in -2000..2000 {
            let x = i as f32 * 0.01;
            let d = x as f64;
            let want = d / (1.0 + (-d).exp());
            assert!(
                (silu(x) as f64 - want).abs() < 3e-7 * (1.0 + want.abs()),
                "silu({x})"
            );
            let y = (2.0 / std::f64::consts::PI).sqrt() * (d + 0.044715 * d * d * d);
            let want = 0.5 * d * (1.0 + y.tanh());
            assert!(
                (gelu_tanh(x) as f64 - want).abs() < 6e-7 * (1.0 + want.abs()),
                "gelu({x})"
            );
        }
        assert_eq!((silu(1e30), silu(-1e30).abs() < 1e-7), (1e30, true));
    }

    #[test]
    fn whole_slices_equal_single_values_and_softmax_is_a_distribution() {
        let x: Vec<f32> = (0..77).map(|i| (i as f32 * 0.77).sin() * 9.0).collect();
        let up: Vec<f32> = (0..77).map(|i| i as f32 * 0.1 - 3.0).collect();
        let (mut a, mut b) = (x.clone(), x.clone());
        silu_gate(&mut a, &up);
        gelu_tanh_all(&mut b);
        for i in 0..77 {
            assert_eq!(a[i], silu(x[i]) * up[i]);
            assert_eq!(b[i], gelu_tanh(x[i]));
        }
        let mut p = x.clone();
        softmax(&mut p);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6 && p.iter().all(|v| *v >= 0.0));
        let mut inf = vec![f32::NEG_INFINITY; 5];
        softmax(&mut inf);
        assert_eq!(inf, [0.2; 5]);
        let mut masked = [1.0, f32::NEG_INFINITY, 1.0];
        softmax(&mut masked);
        assert_eq!(masked, [0.5, 0.0, 0.5]);
        assert!((sum_squares(&[3.0, 4.0]) - 25.0).abs() < 1e-12);
    }

    #[test]
    fn weighted_sums_do_not_depend_on_how_the_rows_are_split() {
        let (n, stride, rows) = (101, 120, 37);
        let data: Vec<f32> = (0..rows * stride).map(|i| (i as f32 * 1.3).cos()).collect();
        let w: Vec<f32> = (0..rows).map(|i| (i as f32 * 0.7).sin()).collect();
        let mut whole = vec![0.5; n];
        add_weighted(&mut whole, &w, &data, stride);
        let mut parts = vec![0.5; n];
        for i in 0..rows {
            add_weighted(&mut parts, &w[i..=i], &data[i * stride..], stride);
        }
        assert_eq!(whole, parts);
        #[cfg(target_arch = "x86_64")]
        if crate::simd::use_avx2() {
            let mut narrow = vec![0.5; n];
            // SAFETY: AVX2 is in use; the buffers have the sizes `add_weighted` just accepted.
            unsafe { add_weighted_avx2(&mut narrow, &w, &data, stride) };
            assert_eq!(whole, narrow, "both vector widths give the same bits");
        }
        for (d, v) in whole.iter().enumerate() {
            let want: f64 = 0.5
                + (0..rows)
                    .map(|i| w[i] as f64 * data[i * stride + d] as f64)
                    .sum::<f64>();
            assert!((*v as f64 - want).abs() < 1e-5);
        }
    }
}
