//! Decoding source tensors (F32 / F16 / BF16) into f32 for quantization.

use half::{bf16, f16};

/// Decodes little-endian float bytes; `None` for unsupported dtypes or
/// ragged lengths.
pub fn decode_float(dtype: &str, bytes: &[u8]) -> Option<Vec<f32>> {
    Some(match dtype.to_ascii_uppercase().as_str() {
        crate::mini::DTYPE => {
            let m =
                crate::mini::MiniMatrix::from_bytes(&crate::blob::Blob::from_vec(bytes.to_vec()))?;
            let mut out = vec![0.0; m.rows * m.cols];
            out.chunks_exact_mut(m.cols.max(1))
                .enumerate()
                .for_each(|(i, r)| m.row(i, r));
            out
        }
        "F32" => {
            if !bytes.len().is_multiple_of(4) {
                return None;
            }
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        "F16" => {
            if !bytes.len().is_multiple_of(2) {
                return None;
            }
            bytes
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        }
        "BF16" => {
            if !bytes.len().is_multiple_of(2) {
                return None;
            }
            bytes
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_each_float_type() {
        let f32s = [1.5f32, -2.0, 0.25];
        let bytes: Vec<u8> = f32s.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(decode_float("F32", &bytes).unwrap(), f32s);
        let h: Vec<u8> = f32s
            .iter()
            .flat_map(|x| f16::from_f32(*x).to_le_bytes())
            .collect();
        assert_eq!(decode_float("f16", &h).unwrap(), f32s);
        let b: Vec<u8> = f32s
            .iter()
            .flat_map(|x| bf16::from_f32(*x).to_le_bytes())
            .collect();
        assert_eq!(decode_float("BF16", &b).unwrap(), f32s);
        assert!(decode_float("F32", &[0, 0, 0]).is_none());
        assert!(decode_float("I8", &[0]).is_none());
    }
}
