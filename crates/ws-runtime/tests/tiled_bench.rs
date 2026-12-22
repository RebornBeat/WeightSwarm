//! Decode speed with tiled keys against plain float keys at a long context (lever 105).
//! `cargo test --release -p ws-runtime --test tiled_bench -- --ignored --nocapture`

use std::time::Instant;
use ws_runtime::loader::Scheme;
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, KvCache, KvFormat, Want};

#[test]
#[ignore = "a benchmark: run in release with --ignored"]
fn tiled_keys_against_plain_keys_at_long_context() {
    for (hd, heads, kv) in [(64usize, 8usize, 2usize), (128, 8, 2)] {
        let cfg = Config {
            layers: 4,
            dim: hd * heads,
            heads,
            kv_heads: kv,
            head_dim: hd,
            ffn: 512,
            vocab: 512,
            max_seq: 8192,
            ..tiny_config()
        };
        let model = random_tensors(&cfg, 3, Scheme::Hf).model(None, 1);
        for ctx in [1024usize, 4096, 8000] {
            let toks: Vec<u32> = (0..ctx as u32).map(|i| (i * 7 + 3) % 512).collect();
            let mut results = Vec::new();
            for fmt in [
                KvFormat::F32,
                KvFormat::Tiled,
                KvFormat::F32,
                KvFormat::Tiled,
            ] {
                let mut cache = KvCache::new(&cfg, fmt);
                model.forward(&toks, &mut cache, Want::None).unwrap();
                let t = Instant::now();
                let mut tok = 5u32;
                for _ in 0..32 {
                    let l = model
                        .forward(&[tok], &mut cache, Want::Last)
                        .unwrap()
                        .remove(0);
                    tok = l
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i as u32)
                        .unwrap();
                }
                results.push(t.elapsed().as_secs_f64() / 32.0 * 1e3);
            }
            let (f, t) = (results[0].min(results[2]), results[1].min(results[3]));
            println!(
                "head_dim {hd:>3} context {ctx:>5}: f32 {f:>7.2} ms/token, tiled {t:>7.2} ms/token ({:.2}x)",
                f / t
            );
        }
    }
}
