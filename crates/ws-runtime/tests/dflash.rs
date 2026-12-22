//! DFlash block-diffusion drafting (lever 92): exactness, bookkeeping, and hostile configuration.

use std::sync::Arc;
use ws_runtime::dflash::{DFlashConfig, DFlashDraft};
use ws_runtime::loader::Scheme;
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, Engine, GenParams, KvFormat, Matrix, Model, Sampler, SamplerConfig};

fn target() -> (Config, Arc<Model>) {
    let cfg = tiny_config();
    (
        cfg.clone(),
        Arc::new(random_tensors(&cfg, 3, Scheme::Hf).model(None, 1)),
    )
}

fn drafter(main: &Config, seed: u64, ids: Vec<usize>, block: usize) -> DFlashDraft {
    let mut dcfg = main.clone();
    dcfg.layers = 2;
    dcfg.arch.qk_norm = true;
    let donor = random_tensors(&dcfg, seed, Scheme::Hf).model(None, 1);
    let layers = (0..2).map(|i| donor.source.get(i).unwrap()).collect();
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut r = move || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let fc = Matrix::from_f32(
        main.dim,
        ids.len() * main.dim,
        (0..main.dim * ids.len() * main.dim)
            .map(|_| r() * 0.15)
            .collect(),
    );
    let norm =
        |r: &mut dyn FnMut() -> f32| (0..main.dim).map(|_| 1.0 + 0.1 * r()).collect::<Vec<f32>>();
    let (hn, n) = (norm(&mut r), norm(&mut r));
    let d = DFlashConfig {
        block_size: block,
        mask_token: (main.vocab - 1) as u32,
        target_layer_ids: ids,
    };
    DFlashDraft::new(main, dcfg, layers, fc, hn, n, &d, 1).unwrap()
}

fn prompt(n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7 + 3) % vocab) as u32).collect()
}

#[test]
fn greedy_output_is_identical_to_plain_generation() {
    let (cfg, m) = target();
    for (ids, block) in [(vec![0usize, 2], 4usize), (vec![1], 6), (vec![0, 1, 2], 2)] {
        let d = drafter(&cfg, 21, ids.clone(), block);
        for plen in [1usize, 3, 9] {
            let p = prompt(plen, cfg.vocab);
            let params = GenParams {
                max_new: 26,
                stop: vec![],
            };
            let want = Engine::new(m.clone(), KvFormat::F32)
                .generate(&p, &params, &mut Sampler::new(SamplerConfig::greedy()))
                .unwrap();
            let mut e = Engine::new(m.clone(), KvFormat::F32);
            let got = e
                .generate_dflash(&p, &params, &mut Sampler::new(SamplerConfig::greedy()), &d)
                .unwrap();
            assert_eq!(got, want, "ids {ids:?} block {block} prompt {plen}");
            assert!(e.stats.drafted > 0);
        }
    }
}

#[test]
fn sampling_is_reproducible_and_stop_and_limits_hold() {
    let (cfg, m) = target();
    let d = drafter(&cfg, 22, vec![0, 2], 5);
    let p = prompt(4, cfg.vocab);
    let sc = SamplerConfig {
        temperature: 0.8,
        top_k: 20,
        top_p: 0.95,
        repetition_penalty: 1.0,
        seed: 9,
    };
    let run = || {
        Engine::new(m.clone(), KvFormat::F32)
            .generate_dflash(
                &p,
                &GenParams {
                    max_new: 20,
                    stop: vec![],
                },
                &mut Sampler::new(sc.clone()),
                &d,
            )
            .unwrap()
    };
    let (a, b) = (run(), run());
    assert_eq!(a, b);
    assert_eq!(a.len(), 20);
    let g = || Sampler::new(SamplerConfig::greedy());
    let full = Engine::new(m.clone(), KvFormat::F32)
        .generate(
            &p,
            &GenParams {
                max_new: 14,
                stop: vec![],
            },
            &mut g(),
        )
        .unwrap();
    for stop_at in [0usize, 1, 5] {
        let params = GenParams {
            max_new: 14,
            stop: vec![full[stop_at]],
        };
        let want = Engine::new(m.clone(), KvFormat::F32)
            .generate(&p, &params, &mut g())
            .unwrap();
        let mut e = Engine::new(m.clone(), KvFormat::F32);
        assert_eq!(
            e.generate_dflash(&p, &params, &mut g(), &d).unwrap(),
            want,
            "stop at {stop_at}"
        );
        // the engine is reusable afterwards
        assert_eq!(
            e.generate_dflash(
                &p,
                &GenParams {
                    max_new: 14,
                    stop: vec![]
                },
                &mut g(),
                &d
            )
            .unwrap(),
            full
        );
    }
    assert!(
        Engine::new(m.clone(), KvFormat::F32)
            .generate_dflash(
                &p,
                &GenParams {
                    max_new: 0,
                    stop: vec![]
                },
                &mut g(),
                &d
            )
            .unwrap()
            .is_empty()
    );
    assert!(
        Engine::new(m, KvFormat::F32)
            .generate_dflash(
                &[],
                &GenParams {
                    max_new: 3,
                    stop: vec![]
                },
                &mut g(),
                &d
            )
            .is_err()
    );
}

#[test]
fn the_context_cache_grows_by_exactly_the_confirmed_positions() {
    let (cfg, m) = target();
    let d = drafter(&cfg, 23, vec![0, 2], 4);
    let p = prompt(5, cfg.vocab);
    let mut cache = ws_runtime::KvCache::new(&cfg, KvFormat::F32);
    let (feats, logits) = m
        .forward_features(&p, &mut cache, &d.target_layer_ids)
        .unwrap();
    assert_eq!(feats.len(), 5);
    assert!(feats.iter().all(|f| f.len() == 2 * cfg.dim));
    let first = logits
        .last()
        .unwrap()
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let mut st = d.new_state();
    let a = d.draft(&m, &mut st, &feats, first).unwrap();
    assert_eq!((st.len(), a.len()), (5, 3));
    // the noise block leaves nothing behind: drafting again with no new context repeats the answer
    assert_eq!(d.draft(&m, &mut st, &[], first).unwrap(), a);
    assert_eq!(st.len(), 5);
    // a wrong-width feature or an out-of-vocabulary token is refused, not run
    assert!(d.draft(&m, &mut st, &[vec![0.0; 3]], first).is_err());
    assert!(d.draft(&m, &mut st, &[], cfg.vocab as u32).is_err());
}

#[test]
fn bad_configurations_are_refused() {
    let (cfg, _) = target();
    let mut dcfg = cfg.clone();
    dcfg.layers = 2;
    dcfg.arch.qk_norm = true;
    let donor = random_tensors(&dcfg, 5, Scheme::Hf).model(None, 1);
    let layers = || -> Vec<Arc<_>> { (0..2).map(|i| donor.source.get(i).unwrap()).collect() };
    let ok = |n: usize| vec![1.0f32; n];
    let fc = |cols: usize| Matrix::from_f32(cfg.dim, cols, vec![0.01; cfg.dim * cols]);
    let d = |ids: Vec<usize>, mask: u32| DFlashConfig {
        block_size: 4,
        mask_token: mask,
        target_layer_ids: ids,
    };
    let new = |ids: Vec<usize>, mask: u32, fc: Matrix| {
        DFlashDraft::new(
            &cfg,
            dcfg.clone(),
            layers(),
            fc,
            ok(cfg.dim),
            ok(cfg.dim),
            &d(ids, mask),
            1,
        )
    };
    assert!(new(vec![0, 1], 5, fc(2 * cfg.dim)).is_ok());
    assert!(
        new(vec![0, 1], 5, fc(cfg.dim)).is_err(),
        "fc width must be ids × dim"
    );
    assert!(
        new(vec![0, 99], 5, fc(2 * cfg.dim)).is_err(),
        "a target layer that does not exist"
    );
    assert!(
        new(vec![0, 1], cfg.vocab as u32, fc(2 * cfg.dim)).is_err(),
        "mask token outside the vocabulary"
    );
    // a drafter without query/key norms is not a DFlash layer
    let plain = random_tensors(
        &Config {
            layers: 2,
            ..cfg.clone()
        },
        6,
        Scheme::Hf,
    )
    .model(None, 1);
    let bad: Vec<Arc<_>> = (0..2).map(|i| plain.source.get(i).unwrap()).collect();
    assert!(
        DFlashDraft::new(
            &cfg,
            Config {
                layers: 2,
                ..cfg.clone()
            },
            bad,
            fc(cfg.dim),
            ok(cfg.dim),
            ok(cfg.dim),
            &d(vec![0], 5),
            1
        )
        .is_err()
    );
}

#[test]
fn drafter_config_json_survives_corruption() {
    let good = br#"{"block_size":16,"dflash_config":{"mask_token_id":151669,"target_layer_ids":[1,9,17,25,33]},"model_type":"qwen3"}"#;
    let c = DFlashConfig::from_hf_json(std::str::from_utf8(good).unwrap()).unwrap();
    assert_eq!(
        (c.block_size, c.mask_token, c.target_layer_ids.len()),
        (16, 151669, 5)
    );
    for bad in [
        r#"{}"#,
        r#"{"block_size":16}"#,
        r#"{"block_size":1,"dflash_config":{"mask_token_id":1,"target_layer_ids":[0]}}"#,
        r#"{"block_size":100000,"dflash_config":{"mask_token_id":1,"target_layer_ids":[0]}}"#,
        r#"{"block_size":4,"dflash_config":{"mask_token_id":1,"target_layer_ids":[]}}"#,
        r#"{"block_size":4,"dflash_config":{"mask_token_id":99999999999,"target_layer_ids":[0]}}"#,
        r#"{"block_size":4,"dflash_config":{"mask_token_id":1,"target_layer_ids":["a"]}}"#,
        r#"{"block_size":-4,"dflash_config":{"mask_token_id":1,"target_layer_ids":[0]}}"#,
    ] {
        assert!(DFlashConfig::from_hf_json(bad).is_err(), "{bad}");
    }
    // seeded random byte mutations never panic
    let mut x = 0x1234_5678_9abc_def1u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for _ in 0..3000 {
        let mut b = good.to_vec();
        for _ in 0..(1 + next() % 4) {
            let i = (next() % b.len() as u64) as usize;
            b[i] = (next() & 0xff) as u8;
        }
        let _ =
            std::panic::catch_unwind(|| DFlashConfig::from_hf_json(&String::from_utf8_lossy(&b)))
                .expect("no panic");
    }
}
