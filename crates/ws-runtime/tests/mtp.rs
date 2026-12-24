//! The model's own multi-token-prediction head as a drafter (lever 91): exactness and bookkeeping.

use std::sync::Arc;
use ws_runtime::loader::Scheme;
use ws_runtime::mtp::MtpHead;
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, Engine, GenParams, KvFormat, Matrix, Model, Sampler, SamplerConfig};

fn main_model(cfg: &Config) -> Arc<Model> {
    Arc::new(random_tensors(cfg, 3, Scheme::Hf).model(None, 1))
}

/// A head built from a second random model's first layer and fresh random projections.
fn head(cfg: &Config, seed: u64) -> MtpHead {
    let mut one = cfg.clone();
    one.layers = 1;
    let donor = random_tensors(&one, seed, Scheme::Hf).model(None, 1);
    let layer = donor.source.get(0).unwrap();
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut r = move || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let norm =
        |r: &mut dyn FnMut() -> f32| (0..cfg.dim).map(|_| 1.0 + 0.1 * r()).collect::<Vec<f32>>();
    let (tn, hn, fnorm) = (norm(&mut r), norm(&mut r), norm(&mut r));
    let proj = Matrix::from_f32(
        cfg.dim,
        2 * cfg.dim,
        (0..cfg.dim * 2 * cfg.dim).map(|_| r() * 0.2).collect(),
    );
    MtpHead::new(cfg, tn, hn, proj, layer, fnorm, 1).unwrap()
}

fn prompt(n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7 + 3) % vocab) as u32).collect()
}

#[test]
fn greedy_output_is_identical_to_plain_generation() {
    let cfg = tiny_config();
    let m = main_model(&cfg);
    let h = head(&cfg, 11);
    for plen in [1usize, 2, 5, 9] {
        for gamma in [1usize, 2, 4] {
            let p = prompt(plen, cfg.vocab);
            let params = GenParams {
                max_new: 24,
                stop: vec![],
            };
            let mut plain = Engine::new(m.clone(), KvFormat::F32);
            let want = plain
                .generate(&p, &params, &mut Sampler::new(SamplerConfig::greedy()))
                .unwrap();
            let mut e = Engine::new(m.clone(), KvFormat::F32);
            let got = e
                .generate_mtp(
                    &p,
                    &params,
                    &mut Sampler::new(SamplerConfig::greedy()),
                    &h,
                    gamma,
                )
                .unwrap();
            assert_eq!(got, want, "prompt {plen} gamma {gamma}");
            assert!(
                e.stats.drafted > 0 || plen == 0,
                "the head proposed something"
            );
            assert!(
                e.stats.forwards <= plain.stats.forwards + 1,
                "never more passes than plain decoding"
            );
        }
    }
}

#[test]
fn sampled_output_is_a_valid_sample_and_is_reproducible() {
    let cfg = tiny_config();
    let m = main_model(&cfg);
    let h = head(&cfg, 12);
    let p = prompt(4, cfg.vocab);
    let params = GenParams {
        max_new: 20,
        stop: vec![],
    };
    let sc = SamplerConfig {
        temperature: 0.8,
        top_k: 20,
        top_p: 0.95,
        repetition_penalty: 1.0,
        seed: 7,
    };
    let run = || {
        Engine::new(m.clone(), KvFormat::F32)
            .generate_mtp(&p, &params, &mut Sampler::new(sc.clone()), &h, 3)
            .unwrap()
    };
    let (a, b) = (run(), run());
    assert_eq!(a, b);
    assert_eq!(a.len(), 20);
    assert!(a.iter().all(|t| (*t as usize) < cfg.vocab));
}

#[test]
fn stop_tokens_and_the_length_limit_hold_and_the_cache_stays_consistent() {
    let cfg = tiny_config();
    let m = main_model(&cfg);
    let h = head(&cfg, 13);
    let p = prompt(3, cfg.vocab);
    let full = Engine::new(m.clone(), KvFormat::F32)
        .generate(
            &p,
            &GenParams {
                max_new: 12,
                stop: vec![],
            },
            &mut Sampler::new(SamplerConfig::greedy()),
        )
        .unwrap();
    let stop = full[4];
    let params = GenParams {
        max_new: 12,
        stop: vec![stop],
    };
    let want = Engine::new(m.clone(), KvFormat::F32)
        .generate(&p, &params, &mut Sampler::new(SamplerConfig::greedy()))
        .unwrap();
    let mut e = Engine::new(m.clone(), KvFormat::F32);
    let got = e
        .generate_mtp(
            &p,
            &params,
            &mut Sampler::new(SamplerConfig::greedy()),
            &h,
            4,
        )
        .unwrap();
    assert_eq!(got, want);
    // a second request on the same engine is unaffected by leftovers
    let again = e
        .generate_mtp(
            &p,
            &GenParams {
                max_new: 12,
                stop: vec![],
            },
            &mut Sampler::new(SamplerConfig::greedy()),
            &h,
            4,
        )
        .unwrap();
    assert_eq!(again, full);
    assert_eq!(
        e.generate_mtp(
            &p,
            &GenParams {
                max_new: 0,
                stop: vec![]
            },
            &mut Sampler::new(SamplerConfig::greedy()),
            &h,
            4
        )
        .unwrap(),
        Vec::<u32>::new()
    );
}

#[test]
fn bad_shapes_and_tokens_are_refused() {
    let cfg = tiny_config();
    let mut one = cfg.clone();
    one.layers = 1;
    let donor = random_tensors(&one, 5, Scheme::Hf).model(None, 1);
    let layer = donor.source.get(0).unwrap();
    let ok = vec![1.0f32; cfg.dim];
    let proj = || Matrix::from_f32(cfg.dim, 2 * cfg.dim, vec![0.01; cfg.dim * 2 * cfg.dim]);
    assert!(
        MtpHead::new(
            &cfg,
            vec![1.0; 3],
            ok.clone(),
            proj(),
            layer.clone(),
            ok.clone(),
            1
        )
        .is_err()
    );
    assert!(
        MtpHead::new(
            &cfg,
            ok.clone(),
            ok.clone(),
            Matrix::from_f32(cfg.dim, cfg.dim, vec![0.0; cfg.dim * cfg.dim]),
            layer.clone(),
            ok.clone(),
            1
        )
        .is_err()
    );
    let h = MtpHead::new(&cfg, ok.clone(), ok.clone(), proj(), layer, ok, 1).unwrap();
    let m = main_model(&cfg);
    let mut e = Engine::new(m, KvFormat::F32);
    let params = GenParams {
        max_new: 4,
        stop: vec![],
    };
    assert!(
        e.generate_mtp(
            &[],
            &params,
            &mut Sampler::new(SamplerConfig::greedy()),
            &h,
            2
        )
        .is_err()
    );
    assert!(
        e.generate_mtp(
            &[1, cfg.vocab as u32 + 5],
            &params,
            &mut Sampler::new(SamplerConfig::greedy()),
            &h,
            2
        )
        .is_err()
    );
}

mod loading {
    use super::*;
    use ws_core::builder::{ImportOptions, import_path};
    use ws_provider::{ProviderConfig, WeightProvider};
    use ws_runtime::loader::{LoadOptions, has_mtp, load_mtp};

    fn provider_for(dir: &std::path::Path, store: &ws_store::ObjectStore) -> WeightProvider {
        let mut sink = ws_store::StoreSink(store);
        let opts = ImportOptions {
            name: "tiny-mtp".into(),
            revision: "1".into(),
            license: None,
            source: None,
            created_unix: 1,
            base: None,
        };
        let imp = import_path(dir, &opts, &mut sink).unwrap();
        WeightProvider::new(
            imp.manifest,
            ws_store::local_sources(store).unwrap(),
            Some(store.clone()),
            ProviderConfig::default(),
        )
        .unwrap()
    }

    /// The tiny model's tensors plus an MTP head laid out the way MiMo stores it.
    fn with_head(cfg: &Config, proj_cols: usize) -> ws_runtime::testing::TensorSet {
        let mut set = random_tensors(cfg, 71, Scheme::Hf);
        let mut one = cfg.clone();
        one.layers = 1;
        let donor = random_tensors(&one, 72, Scheme::Hf);
        for (name, shape, v) in &donor.tensors {
            if let Some(rest) = name.strip_prefix("model.layers.0.") {
                set.tensors.push((
                    format!("model.mtp_layers.0.{rest}"),
                    shape.clone(),
                    v.clone(),
                ));
            }
        }
        let d = cfg.dim;
        for n in ["token_layernorm", "hidden_layernorm", "final_layernorm"] {
            set.tensors.push((
                format!("model.mtp_layers.0.{n}.weight"),
                vec![d as u64],
                vec![1.0; d],
            ));
        }
        set.tensors.push((
            "model.mtp_layers.0.input_proj.weight".into(),
            vec![d as u64, proj_cols as u64],
            (0..d * proj_cols)
                .map(|i| ((i * 31 % 17) as f32 - 8.0) * 0.01)
                .collect(),
        ));
        set
    }

    async fn load(set: &ws_runtime::testing::TensorSet) -> (Option<MtpHead>, bool, Arc<Model>) {
        let home = tempfile::tempdir().unwrap();
        let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
        let src = home.path().join("model");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("model.safetensors"), set.safetensors("F32")).unwrap();
        let p = provider_for(&src, &store);
        let o = LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: None,
        };
        let model = Arc::new(
            ws_runtime::loader::load_model(&p, &set.cfg, &o)
                .await
                .unwrap(),
        );
        (
            load_mtp(&p, &set.cfg, &o).await.unwrap(),
            has_mtp(&p),
            model,
        )
    }

    #[tokio::test]
    async fn a_checkpoint_with_a_head_loads_it_and_drafting_with_it_is_exact() {
        let cfg = tiny_config();
        let set = with_head(&cfg, 2 * cfg.dim);
        let (h, present, m) = load(&set).await;
        assert!(present);
        let h = h.expect("head loaded");
        let p = prompt(5, cfg.vocab);
        let params = GenParams {
            max_new: 20,
            stop: vec![],
        };
        let want = Engine::new(m.clone(), KvFormat::F32)
            .generate(&p, &params, &mut Sampler::new(SamplerConfig::greedy()))
            .unwrap();
        let mut e = Engine::new(m, KvFormat::F32);
        assert_eq!(
            e.generate_mtp(
                &p,
                &params,
                &mut Sampler::new(SamplerConfig::greedy()),
                &h,
                3
            )
            .unwrap(),
            want
        );
        assert!(e.stats.drafted > 0);
    }

    #[tokio::test]
    async fn a_checkpoint_without_a_head_yields_none() {
        let cfg = tiny_config();
        let (h, present, _) = load(&random_tensors(&cfg, 71, Scheme::Hf)).await;
        assert!(h.is_none() && !present);
    }

    #[tokio::test]
    async fn a_misshaped_projection_is_refused_by_name() {
        let cfg = tiny_config();
        let set = with_head(&cfg, cfg.dim);
        let home = tempfile::tempdir().unwrap();
        let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
        let src = home.path().join("model");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("model.safetensors"), set.safetensors("F32")).unwrap();
        let p = provider_for(&src, &store);
        let e = load_mtp(
            &p,
            &cfg,
            &LoadOptions {
                prepack: false,
                quantize: None,
                threads: 1,
                adapter: None,
            },
        )
        .await
        .err()
        .expect("refused");
        assert!(e.to_string().contains("input_proj"), "{e}");
    }
}

mod eagle {
    use super::*;
    use ws_core::builder::{ImportOptions, import_path};
    use ws_provider::{ProviderConfig, WeightProvider};
    use ws_runtime::loader::{LoadOptions, has_eagle, load_eagle};
    use ws_runtime::mtp::HeadKind;

    fn eagle_set(cfg: &Config, seed: u64, fc_cols: usize) -> ws_runtime::testing::TensorSet {
        let mut one = cfg.clone();
        one.layers = 1;
        let donor = random_tensors(&one, seed, Scheme::Hf);
        let mut set = random_tensors(cfg, 1, Scheme::Hf);
        set.tensors.clear();
        for (name, shape, v) in &donor.tensors {
            // EAGLE layers carry no input norm and no embedding/head/final norm of their own here
            if let Some(rest) = name.strip_prefix("model.layers.0.")
                && rest != "input_layernorm.weight"
            {
                set.tensors
                    .push((format!("layers.0.{rest}"), shape.clone(), v.clone()));
            }
        }
        let d = cfg.dim;
        set.tensors.push((
            "fc.weight".into(),
            vec![d as u64, fc_cols as u64],
            (0..d * fc_cols)
                .map(|i| ((i * 29 % 19) as f32 - 9.0) * 0.01)
                .collect(),
        ));
        set.tensors.push((
            "fc.bias".into(),
            vec![d as u64],
            (0..d).map(|i| (i % 5) as f32 * 0.01).collect(),
        ));
        set
    }

    async fn provider(set: &ws_runtime::testing::TensorSet) -> (tempfile::TempDir, WeightProvider) {
        let home = tempfile::tempdir().unwrap();
        let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
        let src = home.path().join("model");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("model.safetensors"), set.safetensors("F32")).unwrap();
        let mut sink = ws_store::StoreSink(&store);
        let opts = ImportOptions {
            name: "tiny-eagle".into(),
            revision: "1".into(),
            license: None,
            source: None,
            created_unix: 1,
            base: None,
        };
        let imp = import_path(&src, &opts, &mut sink).unwrap();
        let p = WeightProvider::new(
            imp.manifest,
            ws_store::local_sources(&store).unwrap(),
            Some(store.clone()),
            ProviderConfig::default(),
        )
        .unwrap();
        (home, p)
    }

    #[tokio::test]
    async fn an_eagle_head_loads_and_drafting_with_it_is_exact() {
        let cfg = tiny_config();
        let (_h, p) = provider(&eagle_set(&cfg, 91, 2 * cfg.dim)).await;
        assert!(has_eagle(&p));
        let head = load_eagle(
            &p,
            &cfg,
            &LoadOptions {
                prepack: false,
                quantize: None,
                threads: 1,
                adapter: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(head.kind, HeadKind::Eagle);
        let m = main_model(&cfg);
        for plen in [1usize, 4, 8] {
            let pr = prompt(plen, cfg.vocab);
            let params = GenParams {
                max_new: 24,
                stop: vec![],
            };
            let want = Engine::new(m.clone(), KvFormat::F32)
                .generate(&pr, &params, &mut Sampler::new(SamplerConfig::greedy()))
                .unwrap();
            let mut e = Engine::new(m.clone(), KvFormat::F32);
            assert_eq!(
                e.generate_mtp(
                    &pr,
                    &params,
                    &mut Sampler::new(SamplerConfig::greedy()),
                    &head,
                    3
                )
                .unwrap(),
                want,
                "prompt {plen}"
            );
            assert!(e.stats.drafted > 0);
        }
    }

    #[tokio::test]
    async fn eagle_differs_from_the_mtp_layout_and_bad_files_are_refused() {
        let cfg = tiny_config();
        let (_h, p) = provider(&eagle_set(&cfg, 92, cfg.dim)).await;
        let e = load_eagle(
            &p,
            &cfg,
            &LoadOptions {
                prepack: false,
                quantize: None,
                threads: 1,
                adapter: None,
            },
        )
        .await
        .err()
        .expect("refused");
        assert!(e.to_string().contains("fc.weight"), "{e}");
        let (_h2, plain) = provider(&random_tensors(&cfg, 3, Scheme::Hf)).await;
        assert!(!has_eagle(&plain));
        assert!(
            load_eagle(
                &plain,
                &cfg,
                &LoadOptions {
                    prepack: false,
                    quantize: None,
                    threads: 1,
                    adapter: None
                }
            )
            .await
            .is_err()
        );
    }
}
