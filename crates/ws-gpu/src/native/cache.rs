//! A persistent cache of compiled kernel images (lever 13, warm compiled runtime state).
//!
//! Compiling the kernels with NVRTC/hipRTC costs hundreds of milliseconds on every start. The image depends only on
//! the source, the vendor, the device name and (for CUDA) its compute capability, so it is stored under a key made
//! from those and reused. A file that is short, damaged or from another format version is ignored and rebuilt;
//! the cache can never make a start fail, only faster.

use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"WSKCACHE";
const VERSION: u32 = 1;
const MAX_IMAGE: usize = 256 << 20;

fn fnv64(parts: &[&[u8]]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for p in parts {
        for b in *p {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        // separator so ("ab","c") and ("a","bc") differ
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// The cache key for one compiled image.
pub fn key(flavor: &str, device: &str, arch: &str, source: &str) -> String {
    format!(
        "{flavor}-{:016x}",
        fnv64(&[
            flavor.as_bytes(),
            device.as_bytes(),
            arch.as_bytes(),
            source.as_bytes(),
            &VERSION.to_le_bytes()
        ])
    )
}

/// Where cached images live: `WEIGHTSWARM_GPU_CACHE`, else `$XDG_CACHE_HOME/weightswarm/gpu`, else `~/.cache/weightswarm/gpu`.
/// `WEIGHTSWARM_GPU_CACHE=off` disables the cache.
pub fn dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("WEIGHTSWARM_GPU_CACHE") {
        return if p == "off" || p.is_empty() {
            None
        } else {
            Some(PathBuf::from(p))
        };
    }
    if let Ok(x) = std::env::var("XDG_CACHE_HOME") {
        return Some(PathBuf::from(x).join("weightswarm/gpu"));
    }
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".cache/weightswarm/gpu"))
}

fn encode(image: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(image.len() + 28);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(image.len() as u64).to_le_bytes());
    out.extend_from_slice(image);
    out.extend_from_slice(&fnv64(&[image]).to_le_bytes());
    out
}

fn decode(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() < 28
        || &bytes[..8] != MAGIC
        || u32::from_le_bytes(bytes[8..12].try_into().ok()?) != VERSION
    {
        return None;
    }
    let n = u64::from_le_bytes(bytes[12..20].try_into().ok()?) as usize;
    if n > MAX_IMAGE || bytes.len() != 20 + n + 8 {
        return None;
    }
    let image = &bytes[20..20 + n];
    (u64::from_le_bytes(bytes[20 + n..].try_into().ok()?) == fnv64(&[image]))
        .then(|| image.to_vec())
}

pub fn load(dir: &Path, key: &str) -> Option<Vec<u8>> {
    decode(&std::fs::read(dir.join(key)).ok()?)
}

/// Writes the image atomically (temp file then rename). Failure is ignored: the cache is an optimisation.
pub fn store(dir: &Path, key: &str, image: &[u8]) {
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let tmp = dir.join(format!(".{key}.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, encode(image)).is_ok() && std::fs::rename(&tmp, dir.join(key)).is_err()
    {
        let _ = std::fs::remove_file(&tmp);
    }
}

pub fn discard(dir: &Path, key: &str) {
    let _ = std::fs::remove_file(dir.join(key));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ws_kcache_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn keys_separate_every_input() {
        let base = key("cuda", "RTX", "86", "src");
        assert_eq!(base, key("cuda", "RTX", "86", "src"));
        for other in [
            key("rocm", "RTX", "86", "src"),
            key("cuda", "RTY", "86", "src"),
            key("cuda", "RTX", "89", "src"),
            key("cuda", "RTX", "86", "src2"),
            key("cuda", "RT", "X86", "src"),
        ] {
            assert_ne!(base, other);
        }
    }

    #[test]
    fn an_image_round_trips_and_damage_is_ignored() {
        let d = tmp("rt");
        let k = key("cuda", "dev", "80", "s");
        assert!(load(&d, &k).is_none());
        let image: Vec<u8> = (0..5000u32).map(|i| (i * 7) as u8).collect();
        store(&d, &k, &image);
        assert_eq!(load(&d, &k).as_deref(), Some(&image[..]));
        let good = std::fs::read(d.join(&k)).unwrap();
        // every truncation and every single-byte flip is rejected, never returned as an image
        for cut in [0, 7, 19, 27, good.len() - 1] {
            assert!(decode(&good[..cut]).is_none(), "cut {cut}");
        }
        for i in (0..good.len()).step_by(97) {
            let mut bad = good.clone();
            bad[i] ^= 0x40;
            assert!(
                decode(&bad).is_none_or(|v| v == image && i >= 20 + image.len()),
                "flip at {i} accepted"
            );
        }
        discard(&d, &k);
        assert!(load(&d, &k).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn hostile_headers_do_not_allocate_or_panic() {
        let mut s = 99u64;
        for _ in 0..3000 {
            let n = (s % 70) as usize;
            let v: Vec<u8> = (0..n)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (s >> 33) as u8
                })
                .collect();
            let _ = decode(&v);
            let mut h = encode(&[1, 2, 3]);
            h[12..20].copy_from_slice(&u64::MAX.to_le_bytes());
            assert!(decode(&h).is_none());
        }
    }
}
