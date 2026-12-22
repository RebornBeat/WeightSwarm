//! Byte-oriented static rANS (range asymmetric numeral systems), 12-bit
//! probabilities, 32-bit state. Order-0: it codes each byte by its global
//! frequency, which is exactly what a skewed exponent plane needs.
//!
//! Stream layout: `n:u32 | freq[256]:u16×256 | payload`. Frequencies sum to
//! 4096 with every present symbol ≥ 1.

use crate::{Error, Result};

const SCALE_BITS: u32 = 12;
const M: u32 = 1 << SCALE_BITS;
const RANS_L: u32 = 1 << 23;

fn normalise(counts: &[u64; 256], total: u64) -> [u16; 256] {
    let mut f = [0u32; 256];
    let mut sum = 0u32;
    for (i, c) in counts.iter().enumerate() {
        if *c > 0 {
            f[i] = (((*c as u128 * M as u128) / total as u128) as u32).max(1);
            sum += f[i];
        }
    }
    // distribute the rounding error onto the most frequent symbols
    while sum != M {
        let idx = (0..256)
            .max_by_key(|i| (f[*i], std::cmp::Reverse(*i)))
            .expect("non-empty");
        if sum > M {
            // never drop a present symbol below 1
            let cand = (0..256)
                .filter(|i| f[*i] > 1)
                .max_by_key(|i| f[*i])
                .expect("some symbol can shrink");
            f[cand] -= 1;
            sum -= 1;
        } else {
            f[idx] += 1;
            sum += 1;
        }
    }
    let mut out = [0u16; 256];
    for i in 0..256 {
        out[i] = f[i] as u16;
    }
    out
}

pub fn encode(data: &[u8]) -> Vec<u8> {
    let mut counts = [0u64; 256];
    for b in data {
        counts[*b as usize] += 1;
    }
    let mut out = Vec::with_capacity(data.len() / 2 + 520);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    if data.is_empty() {
        return out;
    }
    let freq = normalise(&counts, data.len() as u64);
    for f in &freq {
        out.extend_from_slice(&f.to_le_bytes());
    }
    let mut cum = [0u32; 257];
    for i in 0..256 {
        cum[i + 1] = cum[i] + freq[i] as u32;
    }
    // encode in reverse so the decoder reads forward
    let mut x: u32 = RANS_L;
    let mut rev: Vec<u8> = Vec::with_capacity(data.len() / 2 + 8);
    for &s in data.iter().rev() {
        let f = freq[s as usize] as u32;
        let x_max = ((RANS_L >> SCALE_BITS) << 8) * f;
        while x >= x_max {
            rev.push((x & 0xFF) as u8);
            x >>= 8;
        }
        x = ((x / f) << SCALE_BITS) + (x % f) + cum[s as usize];
    }
    rev.extend_from_slice(&x.to_le_bytes()); // flushed, then the whole stream is reversed below
    rev.reverse();
    out.extend_from_slice(&rev);
    out
}

/// Default cap on decoded size. rANS can emit unlimited output from a tiny
/// input when one symbol dominates, so an attacker-supplied length must be
/// bounded *before* decoding; callers that know the true size pass it.
pub const DEFAULT_LIMIT: usize = 1 << 30;

pub fn decode(blob: &[u8]) -> Result<Vec<u8>> {
    decode_limited(blob, DEFAULT_LIMIT)
}

pub fn decode_limited(blob: &[u8], max_len: usize) -> Result<Vec<u8>> {
    if blob.len() < 4 {
        return Err(Error::Corrupt("truncated header"));
    }
    let n = u32::from_le_bytes(blob[..4].try_into().unwrap()) as usize;
    if n > max_len {
        return Err(Error::TooLarge(n, max_len));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if blob.len() < 4 + 512 + 4 {
        return Err(Error::Corrupt("truncated table"));
    }
    let mut freq = [0u32; 256];
    let mut sum = 0u32;
    for i in 0..256 {
        freq[i] = u16::from_le_bytes([blob[4 + 2 * i], blob[5 + 2 * i]]) as u32;
        sum += freq[i];
    }
    if sum != M {
        return Err(Error::Corrupt("frequency table does not sum to 4096"));
    }
    let mut cum = [0u32; 257];
    for i in 0..256 {
        cum[i + 1] = cum[i] + freq[i];
    }
    let mut slot_sym = vec![0u8; M as usize];
    for s in 0..256 {
        for slot in cum[s]..cum[s + 1] {
            slot_sym[slot as usize] = s as u8;
        }
    }
    let payload = &blob[4 + 512..];
    let mut pos = 0usize;
    let read = |pos: &mut usize| -> Result<u8> {
        let b = *payload
            .get(*pos)
            .ok_or(Error::Corrupt("payload ended early"))?;
        *pos += 1;
        Ok(b)
    };
    let mut x: u32 = 0;
    for _ in 0..4 {
        x = (x << 8) | read(&mut pos)? as u32;
    }
    let mut out = Vec::with_capacity(n.min(1 << 20));
    for _ in 0..n {
        let slot = x & (M - 1);
        let s = slot_sym[slot as usize];
        x = freq[s as usize] * (x >> SCALE_BITS) + slot - cum[s as usize];
        while x < RANS_L {
            x = (x << 8) | read(&mut pos)? as u32;
        }
        out.push(s);
    }
    Ok(out)
}

/// Shannon entropy in bits per byte, the floor any order-0 coder approaches.
pub fn entropy_bits_per_byte(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut c = [0u64; 256];
    for b in data {
        c[*b as usize] += 1;
    }
    let n = data.len() as f64;
    c.iter()
        .filter(|x| **x > 0)
        .map(|x| -(*x as f64 / n) * (*x as f64 / n).log2())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u64) -> impl FnMut() -> u8 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 56) as u8
        }
    }

    #[test]
    fn roundtrips_every_kind_of_input() {
        let mut r = lcg(1);
        let random: Vec<u8> = (0..100_000).map(|_| r()).collect();
        let skewed: Vec<u8> = (0..100_000)
            .map(|_| if r() < 200 { 0x3C } else { r() })
            .collect();
        for data in [
            vec![],
            vec![7],
            vec![1, 2, 3],
            vec![9; 50_000],
            random,
            skewed,
            (0..=255u8).cycle().take(70_000).collect(),
        ] {
            let enc = encode(&data);
            assert_eq!(decode(&enc).unwrap(), data, "len {}", data.len());
        }
    }

    #[test]
    fn approaches_the_entropy_bound_on_skewed_data() {
        let mut r = lcg(2);
        // a typical exponent plane: a handful of values dominate
        let data: Vec<u8> = (0..200_000)
            .map(|_| match r() {
                0..=120 => 0x3B,
                121..=190 => 0x3C,
                191..=230 => 0x3A,
                231..=245 => 0x3D,
                _ => 0x39 + (r() & 7),
            })
            .collect();
        let h = entropy_bits_per_byte(&data);
        let enc = encode(&data);
        let bits = (enc.len() - 4 - 512) as f64 * 8.0 / data.len() as f64;
        assert!(bits < h + 0.05, "{bits:.3} bits/byte vs entropy {h:.3}");
        assert!(bits < 3.0);
    }

    #[test]
    fn incompressible_data_costs_almost_nothing_extra() {
        let mut r = lcg(3);
        let data: Vec<u8> = (0..65_536).map(|_| r()).collect();
        let enc = encode(&data);
        assert!(
            enc.len() < data.len() + 1024,
            "{} vs {}",
            enc.len(),
            data.len()
        );
    }

    #[test]
    fn corrupt_streams_are_errors_not_panics() {
        let enc = encode(&vec![5u8; 10_000]);
        assert!(decode(&enc[..3]).is_err());
        assert!(decode(&enc[..100]).is_err());
        let mut bad = enc.clone();
        bad[10] ^= 0xFF; // damages the frequency table
        assert!(decode(&bad).is_err());
        let truncated = &enc[..enc.len() - 2];
        assert!(decode(truncated).is_err() || decode(truncated).unwrap() != vec![5u8; 10_000]);
        // an absurd length with a tiny payload fails cleanly
        let mut huge = enc.clone();
        huge[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let t = std::time::Instant::now();
        assert!(matches!(decode(&huge), Err(Error::TooLarge(..))));
        assert!(
            t.elapsed() < std::time::Duration::from_millis(50),
            "a decompression bomb must be refused up front"
        );
        // a caller that knows the real size can be stricter still
        assert!(matches!(
            decode_limited(&enc, 5_000),
            Err(Error::TooLarge(10_000, 5_000))
        ));
        assert_eq!(decode_limited(&enc, 10_000).unwrap(), vec![5u8; 10_000]);
    }
}
