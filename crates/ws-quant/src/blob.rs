//! Immutable, cheaply clonable byte storage for weights.
//!
//! A `Blob` is a window onto shared backing memory: a `Vec` the process owns, a `Bytes` buffer, or a
//! memory-mapped file. Cloning shares the backing, and nothing here is mutable, so a matrix that
//! points into a mapped model file costs no resident copy of its weights.

use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

/// Anything that can lend out its bytes for as long as the `Blob` lives.
pub type Backing = Arc<dyn AsRef<[u8]> + Send + Sync>;

#[derive(Clone)]
pub struct Blob {
    backing: Backing,
    off: usize,
    len: usize,
}

impl Blob {
    pub fn from_vec(v: Vec<u8>) -> Blob {
        let len = v.len();
        Blob {
            backing: Arc::new(v),
            off: 0,
            len,
        }
    }

    pub fn from_bytes(b: bytes::Bytes) -> Blob {
        let len = b.len();
        Blob {
            backing: Arc::new(b),
            off: 0,
            len,
        }
    }

    /// A window of `len` bytes starting at `off` inside `backing`; `None` when it does not fit.
    pub fn window(backing: Backing, off: usize, len: usize) -> Option<Blob> {
        let total = (*backing).as_ref().len();
        (off.checked_add(len)? <= total).then_some(Blob { backing, off, len })
    }

    /// True when the bytes live in a shared mapping rather than a buffer private to this blob.
    pub fn is_window(&self) -> bool {
        self.off != 0 || self.len != (*self.backing).as_ref().len()
    }

    /// A sub-window sharing this blob's backing. Panics when the range is out of bounds, like slicing.
    pub fn slice(&self, range: std::ops::Range<usize>) -> Blob {
        assert!(
            range.start <= range.end && range.end <= self.len,
            "slice {range:?} out of a blob of {} bytes",
            self.len
        );
        Blob {
            backing: self.backing.clone(),
            off: self.off + range.start,
            len: range.end - range.start,
        }
    }

    pub fn to_vec(&self) -> Vec<u8> {
        self.as_ref().to_vec()
    }
}

impl Deref for Blob {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &(*self.backing).as_ref()[self.off..self.off + self.len]
    }
}

impl AsRef<[u8]> for Blob {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl From<bytes::Bytes> for Blob {
    fn from(b: bytes::Bytes) -> Blob {
        Blob::from_bytes(b)
    }
}

impl From<Vec<u8>> for Blob {
    fn from(v: Vec<u8>) -> Blob {
        Blob::from_vec(v)
    }
}

impl PartialEq for Blob {
    fn eq(&self, other: &Blob) -> bool {
        **self == **other
    }
}

impl Eq for Blob {}

impl PartialEq<Vec<u8>> for Blob {
    fn eq(&self, other: &Vec<u8>) -> bool {
        **self == other[..]
    }
}

impl fmt::Debug for Blob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Blob({} bytes)", self.len)
    }
}

/// 16-bit float storage (f16 or bf16 bit patterns): owned, or viewed in place inside a `Blob`.
#[derive(Clone, Debug)]
pub enum Halves {
    Owned(Vec<u16>),
    /// Little-endian 16-bit words inside a blob, checked to be aligned for direct reads.
    Viewed(Blob),
}

impl Halves {
    /// Views `blob` as 16-bit words without copying. `None` when the host is big-endian, the length is
    /// odd or the bytes are not 2-aligned; the caller then falls back to [`Halves::copied`].
    pub fn viewed(blob: Blob) -> Option<Halves> {
        if cfg!(target_endian = "big") {
            return None;
        }
        // SAFETY: any bit pattern is a valid u16; `align_to` only reports the aligned middle, and we require it to be everything.
        let (head, mid, tail) = unsafe { blob.align_to::<u16>() };
        (head.is_empty() && tail.is_empty() && !mid.is_empty() || blob.is_empty())
            .then_some(Halves::Viewed(blob))
    }

    pub fn copied(bytes: &[u8]) -> Halves {
        Halves::Owned(
            bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
        )
    }

    pub fn from_le_bytes(blob: &Blob) -> Halves {
        Halves::viewed(blob.clone()).unwrap_or_else(|| Halves::copied(blob))
    }
}

impl Deref for Halves {
    type Target = [u16];
    fn deref(&self) -> &[u16] {
        match self {
            Halves::Owned(v) => v,
            // Alignment and endianness were established in `viewed`, and the blob is immutable.
            Halves::Viewed(b) => unsafe { b.align_to::<u16>() }.1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_share_backing_and_reject_overruns() {
        let back: Backing = Arc::new((0u8..32).collect::<Vec<_>>());
        let w = Blob::window(back.clone(), 8, 16).unwrap();
        assert_eq!(&w[..], &(8u8..24).collect::<Vec<_>>()[..]);
        assert!(w.is_window());
        assert!(Blob::window(back.clone(), 30, 3).is_none());
        assert!(Blob::window(back, usize::MAX, 2).is_none());
        assert_eq!(w.clone(), w);
    }

    #[test]
    fn halves_view_in_place_when_aligned_and_copy_otherwise() {
        let words: Vec<u16> = (0..64).map(|i| 0x3c00 + i).collect();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let back: Backing = Arc::new(bytes);
        let even = Blob::window(back.clone(), 0, 128).unwrap();
        let h = Halves::from_le_bytes(&even);
        assert_eq!(&h[..], &words[..]);
        // a window starting one byte in cannot be viewed as aligned u16 and must be copied, not misread
        let odd = Blob::window(back, 1, 126).unwrap();
        let h = Halves::from_le_bytes(&odd);
        assert_eq!(h.len(), 63);
        assert_eq!(h[0], u16::from_le_bytes([odd[0], odd[1]]));
        assert!(matches!(h, Halves::Owned(_)) || (odd.as_ptr() as usize).is_multiple_of(2));
    }
}
