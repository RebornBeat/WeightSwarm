//! The IQ1/IQ2/IQ3 decoders against the `gguf` Python package's dequantisers (an independent port of
//! ggml's), on random blocks. Fixtures come from `scripts/gen_iq_fixtures.py`. Results must be bit-identical.

use ws_quant::kquants::{KFormat, dequantize_block};

fn check(file: &str, fmt: KFormat) {
    let path = format!("{}/tests/fixtures/{file}.bin", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(&path).unwrap();
    let n = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let bs = fmt.block_bytes();
    assert_eq!(
        bytes.len(),
        4 + n * bs + n * 256 * 4,
        "{file}: fixture size"
    );
    let (blocks, want) = bytes[4..].split_at(n * bs);
    for i in 0..n {
        let mut got = vec![0f32; 256];
        dequantize_block(fmt, &blocks[i * bs..(i + 1) * bs], &mut got);
        for (j, g) in got.iter().enumerate() {
            let w = f32::from_le_bytes(
                want[(i * 256 + j) * 4..(i * 256 + j) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{file} block {i} element {j}: {g} vs {w}"
            );
        }
    }
}

#[test]
fn iq2_xxs_matches_the_reference() {
    check("iq2_xxs", KFormat::Iq2Xxs);
}
#[test]
fn iq2_xs_matches_the_reference() {
    check("iq2_xs", KFormat::Iq2Xs);
}
#[test]
fn iq2_s_matches_the_reference() {
    check("iq2_s", KFormat::Iq2S);
}
#[test]
fn iq3_xxs_matches_the_reference() {
    check("iq3_xxs", KFormat::Iq3Xxs);
}
#[test]
fn iq3_s_matches_the_reference() {
    check("iq3_s", KFormat::Iq3S);
}
#[test]
fn iq1_s_matches_the_reference() {
    check("iq1_s", KFormat::Iq1S);
}
#[test]
fn iq1_m_matches_the_reference() {
    check("iq1_m", KFormat::Iq1M);
}
