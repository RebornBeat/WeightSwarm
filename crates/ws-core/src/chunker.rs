//! Content-defined chunking (FastCDC-style, normalised, gear hash).
//!
//! The parameters and the gear table are part of the on-disk format: changing
//! them changes every chunk id, so they are frozen for schema version 1.

use std::io::{self, Read};

pub const MIN_CHUNK: usize = 64 * 1024;
pub const AVG_CHUNK: usize = 256 * 1024;
pub const MAX_CHUNK: usize = 1024 * 1024;

const AVG_BITS: u32 = 18; // log2(AVG_CHUNK)
const fn top_mask(bits: u32) -> u64 {
    (!0u64) << (64 - bits)
}
/// Stricter mask before the average size, looser after (normalisation level 2).
const MASK_S: u64 = top_mask(AVG_BITS + 2);
const MASK_L: u64 = top_mask(AVG_BITS - 2);

const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const fn make_gear() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut state = 0x5745_4947_4854_5357u64; // "WEIGHTSW"
    let mut i = 0;
    while i < 256 {
        table[i] = splitmix64(&mut state);
        i += 1;
    }
    table
}

static GEAR: [u64; 256] = make_gear();

/// Returns the length of the first chunk of `data` (`data` may be longer than
/// `MAX_CHUNK`; only the first `MAX_CHUNK` bytes are examined). Returns
/// `data.len()` when the data is shorter than the minimum chunk size.
pub fn find_cut(data: &[u8]) -> usize {
    let n = data.len().min(MAX_CHUNK);
    if n <= MIN_CHUNK {
        return n;
    }
    let normal = AVG_CHUNK.min(n);
    let mut fp: u64 = 0;
    let mut i = MIN_CHUNK;
    while i < normal {
        fp = (fp << 1).wrapping_add(GEAR[data[i] as usize]);
        if fp & MASK_S == 0 {
            return i + 1;
        }
        i += 1;
    }
    while i < n {
        fp = (fp << 1).wrapping_add(GEAR[data[i] as usize]);
        if fp & MASK_L == 0 {
            return i + 1;
        }
        i += 1;
    }
    n
}

/// Splits an in-memory buffer into chunk lengths.
pub fn chunk_lengths(mut data: &[u8]) -> Vec<usize> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let cut = find_cut(data);
        out.push(cut);
        data = &data[cut..];
    }
    out
}

/// Streaming chunker over any reader.
pub struct Chunker<R> {
    reader: R,
    buf: Vec<u8>,
    start: usize,
    end: usize,
    eof: bool,
}

impl<R: Read> Chunker<R> {
    pub fn new(reader: R) -> Self {
        Chunker {
            reader,
            buf: vec![0u8; MAX_CHUNK * 2],
            start: 0,
            end: 0,
            eof: false,
        }
    }

    fn fill(&mut self) -> io::Result<()> {
        while !self.eof && self.end - self.start < MAX_CHUNK {
            if self.end == self.buf.len() {
                self.buf.copy_within(self.start..self.end, 0);
                self.end -= self.start;
                self.start = 0;
            }
            match self.reader.read(&mut self.buf[self.end..]) {
                Ok(0) => self.eof = true,
                Ok(n) => self.end += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    pub fn next_chunk(&mut self) -> io::Result<Option<Vec<u8>>> {
        self.fill()?;
        if self.start == self.end {
            return Ok(None);
        }
        let cut = find_cut(&self.buf[self.start..self.end]);
        let chunk = self.buf[self.start..self.start + cut].to_vec();
        self.start += cut;
        Ok(Some(chunk))
    }
}

impl<R: Read> Iterator for Chunker<R> {
    type Item = io::Result<Vec<u8>>;
    fn next(&mut self) -> Option<Self::Item> {
        self.next_chunk().transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_random(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        (0..len).map(|_| (splitmix64(&mut s) >> 24) as u8).collect()
    }

    #[test]
    fn bounds_and_coverage() {
        let data = pseudo_random(8 * 1024 * 1024 + 123, 1);
        let lens = chunk_lengths(&data);
        assert_eq!(lens.iter().sum::<usize>(), data.len());
        for (i, l) in lens.iter().enumerate() {
            assert!(*l <= MAX_CHUNK);
            if i + 1 != lens.len() {
                assert!(*l >= MIN_CHUNK, "chunk {i} too small: {l}");
            }
        }
        let avg = data.len() / lens.len();
        assert!(avg > MIN_CHUNK && avg < MAX_CHUNK, "avg {avg}");
    }

    #[test]
    fn small_inputs() {
        assert!(chunk_lengths(&[]).is_empty());
        assert_eq!(chunk_lengths(&[1, 2, 3]), vec![3]);
        let d = vec![7u8; MIN_CHUNK];
        assert_eq!(chunk_lengths(&d), vec![MIN_CHUNK]);
    }

    #[test]
    fn streaming_matches_slice() {
        let data = pseudo_random(5 * 1024 * 1024 + 77, 2);
        let slice_lens = chunk_lengths(&data);
        let stream: Vec<usize> = Chunker::new(&data[..]).map(|c| c.unwrap().len()).collect();
        assert_eq!(slice_lens, stream);
    }

    #[test]
    fn streaming_handles_short_reads() {
        struct Dribble<'a>(&'a [u8]);
        impl Read for Dribble<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let n = buf.len().min(self.0.len()).min(4099);
                buf[..n].copy_from_slice(&self.0[..n]);
                self.0 = &self.0[n..];
                Ok(n)
            }
        }
        let data = pseudo_random(3 * 1024 * 1024, 3);
        let expect = chunk_lengths(&data);
        let got: Vec<usize> = Chunker::new(Dribble(&data))
            .map(|c| c.unwrap().len())
            .collect();
        assert_eq!(expect, got);
    }

    #[test]
    fn insertion_resynchronises() {
        // The point of CDC: an insertion near the start must leave most later
        // chunks (by content) unchanged.
        let base = pseudo_random(6 * 1024 * 1024, 4);
        let mut edited = pseudo_random(1000, 99);
        edited.extend_from_slice(&base);
        let ids = |d: &[u8]| -> std::collections::HashSet<[u8; 32]> {
            let mut off = 0;
            chunk_lengths(d)
                .into_iter()
                .map(|l| {
                    let h = *blake3::hash(&d[off..off + l]).as_bytes();
                    off += l;
                    h
                })
                .collect()
        };
        let a = ids(&base);
        let b = ids(&edited);
        let shared = a.intersection(&b).count();
        assert!(
            shared * 10 >= a.len() * 8,
            "only {shared}/{} chunks survived",
            a.len()
        );
    }

    #[test]
    fn deterministic_golden() {
        // Freezes the format: if this changes, every chunk id in existing
        // manifests changes too.
        let data = pseudo_random(2 * 1024 * 1024, 7);
        let lens = chunk_lengths(&data);
        let digest = blake3::hash(format!("{lens:?}").as_bytes())
            .to_hex()
            .to_string();
        assert_eq!(lens.iter().sum::<usize>(), data.len());
        assert_eq!(digest, GOLDEN, "chunker output changed: {lens:?}");
    }

    const GOLDEN: &str = "bfda6f6fb6de23331d25bc30bb14d857aa48e8cb0e50cdd027d5993cb45c021b";
}
