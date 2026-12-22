//! Draft heads: training, exact verification, and the heads file format (levers 2 and 3).

use std::sync::Arc;
use ws_runtime::loader::Scheme;
use ws_runtime::medusa::{MedusaHeads, TrainConfig, self_generate};
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{
    Config, Engine, GenParams, KvCache, KvFormat, Model, Sampler, SamplerConfig, Want,
};

fn model_with(cfg: &Config, seed: u64) -> Arc<Model> {
    Arc::new(random_tensors(cfg, seed, Scheme::Hf).model(None, 1))
}

fn prompts(vocab: usize, n: usize) -> Vec<Vec<u32>> {
    (0..n)
        .map(|i| {
            (0..4)
                .map(|j| ((i * 11 + j * 5 + 1) % vocab) as u32)
                .collect()
        })
        .collect()
}

#[test]
fn hidden_states_and_logits_come_from_the_same_pass_as_plain_forward() {
    let cfg = tiny_config();
    let m = model_with(&cfg, 3);
    let toks: Vec<u32> = (0..9).map(|i| (i * 7 + 2) % cfg.vocab as u32).collect();
    let plain = m
        .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
        .unwrap();
    let (hidden, logits) = m
        .forward_with_hidden(&toks, &mut KvCache::new(&cfg, KvFormat::F32))
        .unwrap();
    assert_eq!(logits, plain, "bit for bit");
    for (h, l) in hidden.iter().zip(&plain) {
        assert_eq!(
            &m.logits_of_hidden(h),
            l,
            "the head applied to the hidden state gives the logits"
        );
    }
}

#[test]
fn head_backward_matches_finite_differences_with_multiplier_and_softcap() {
    for (mult, cap) in [
        (None, None),
        (Some(0.5f32), None),
        (None, Some(3.0f32)),
        (Some(0.7), Some(4.0)),
    ] {
        let mut cfg = tiny_config();
        cfg.arch.output_multiplier = mult;
        cfg.arch.logit_softcap = cap;
        let m = model_with(&cfg, 5);
        let h: Vec<f32> = (0..cfg.dim)
            .map(|i| ((i * 13 % 7) as f32 - 3.0) * 0.4)
            .collect();
        let target = 5usize;
        let loss = |h: &[f32]| {
            let l = m.logits_of_hidden(h);
            let mx = l.iter().cloned().fold(f32::MIN, f32::max);
            let z: f32 = l.iter().map(|x| (x - mx).exp()).sum();
            -((l[target] - mx).exp() / z).ln() as f64 as f32
        };
        let l = m.logits_of_hidden(&h);
        let mx = l.iter().cloned().fold(f32::MIN, f32::max);
        let z: f32 = l.iter().map(|x| (x - mx).exp()).sum();
        let mut dl: Vec<f32> = l.iter().map(|x| (x - mx).exp() / z).collect();
        dl[target] -= 1.0;
        let mut g = vec![0f32; cfg.dim];
        m.head_backward(&l, &dl, &mut g);
        for k in [0usize, 3, cfg.dim - 1] {
            let eps = 1e-2f32;
            let (mut hp, mut hm) = (h.clone(), h.clone());
            hp[k] += eps;
            hm[k] -= eps;
            let fd = (loss(&hp) - loss(&hm)) / (2.0 * eps);
            assert!(
                (fd - g[k]).abs() < 2e-3 + 0.02 * fd.abs(),
                "mult {mult:?} cap {cap:?} dim {k}: analytic {} vs numeric {fd}",
                g[k]
            );
        }
    }
}

#[test]
fn training_lowers_every_heads_loss_and_the_output_stays_exactly_greedy() {
    let cfg = Config {
        vocab: 48,
        ..tiny_config()
    };
    let model = model_with(&cfg, 21);
    let seqs = self_generate(&model, &prompts(cfg.vocab, 50), 40).unwrap();
    assert!(seqs.iter().all(|s| s.len() == 40));
    let held_out = self_generate(&model, &prompts(cfg.vocab, 100)[70..], 40).unwrap();
    let mut heads = MedusaHeads::zeros(cfg.dim, 3);
    let (hl0, ht0) = heads.evaluate(&model, &held_out).unwrap();
    let report = heads
        .train(
            &model,
            &seqs,
            &TrainConfig {
                lr: 0.01,
                epochs: 6,
                batch: 16,
                seed: 7,
                ..Default::default()
            },
        )
        .unwrap();
    eprintln!(
        "report: val loss {:?} -> {:?}, best epochs {:?}",
        report.val_loss_before, report.val_loss_after, report.best_epoch
    );
    for j in 0..3 {
        assert!(
            report.val_loss_after[j] <= report.val_loss_before[j],
            "head {j}: held-out loss {} -> {} may never get worse",
            report.val_loss_before[j],
            report.val_loss_after[j]
        );
    }

    let (hl1, ht1) = heads.evaluate(&model, &held_out).unwrap();
    eprintln!(
        "held-out loss {hl0:?} -> {hl1:?}, top-1 {ht0:?} -> {ht1:?}; train top-1 {:?} -> {:?}",
        report.top1_before, report.top1_after
    );
    // generation with the heads reproduces plain greedy decoding token for token, for many prompts
    let params = GenParams {
        max_new: 40,
        stop: vec![],
    };
    let zero = MedusaHeads::zeros(cfg.dim, 3);
    let (mut tr, mut un, mut plain_passes) = ((0, 0, 0), (0, 0, 0), 0);
    for prompt in prompts(cfg.vocab, 100)[70..].iter().step_by(2) {
        let want = Engine::new(model.clone(), KvFormat::F32)
            .generate(prompt, &params, &mut Sampler::new(SamplerConfig::greedy()))
            .unwrap();
        plain_passes += want.len();
        for (h, tally) in [(&heads, &mut tr), (&zero, &mut un)] {
            let mut e = Engine::new(model.clone(), KvFormat::F32);
            let got = e
                .generate_medusa(
                    prompt,
                    &params,
                    &mut Sampler::new(SamplerConfig::greedy()),
                    h,
                    3,
                )
                .unwrap();
            assert_eq!(got, want, "heads change the speed, never the tokens");
            *tally = (
                tally.0 + e.stats.accepted,
                tally.1 + e.stats.drafted,
                tally.2 + e.stats.forwards,
            );
        }
    }
    eprintln!(
        "medusa on held-out prompts: trained {}/{} drafts accepted in {} passes; untrained {}/{} in {}; plain decoding needs {plain_passes} passes",
        tr.0, tr.1, tr.2, un.0, un.1, un.2
    );
    assert!(
        tr.0 as f64 / tr.1 as f64 > un.0 as f64 / un.1 as f64,
        "training raises the acceptance rate"
    );
    assert!(
        tr.2 < plain_passes,
        "and the heads save passes over plain decoding"
    );
}

#[test]
fn sampled_generation_with_heads_is_valid_and_reproducible() {
    let cfg = Config {
        vocab: 48,
        ..tiny_config()
    };
    let model = model_with(&cfg, 21);
    let heads = MedusaHeads::zeros(cfg.dim, 2);
    let params = GenParams {
        max_new: 30,
        stop: vec![],
    };
    let run = || {
        let s = SamplerConfig {
            temperature: 0.9,
            top_k: 20,
            top_p: 0.95,
            repetition_penalty: 1.0,
            seed: 4,
        };
        Engine::new(model.clone(), KvFormat::F32)
            .generate_medusa(&[1, 2, 3], &params, &mut Sampler::new(s), &heads, 2)
            .unwrap()
    };
    let (a, b) = (run(), run());
    assert_eq!(a, b);
    assert_eq!(a.len(), 30);
    assert!(a.iter().all(|t| (*t as usize) < cfg.vocab));
}

#[test]
fn training_needs_matching_width_and_enough_text() {
    let cfg = tiny_config();
    let model = model_with(&cfg, 3);
    assert!(
        MedusaHeads::zeros(cfg.dim + 1, 1)
            .train(&model, &[vec![1, 2, 3, 4, 5]], &TrainConfig::default())
            .is_err()
    );
    assert!(
        MedusaHeads::zeros(cfg.dim, 4)
            .train(&model, &[vec![1, 2, 3]], &TrainConfig::default())
            .is_err(),
        "too short for any head"
    );
}

#[test]
fn heads_files_round_trip_and_hostile_bytes_are_rejected_without_panics() {
    let mut h = MedusaHeads::zeros(6, 2);
    h.heads[1].w[7] = 0.5;
    h.heads[0].b[2] = -1.25;
    let bytes = h.to_bytes();
    assert_eq!(MedusaHeads::from_bytes(&bytes).unwrap(), h);
    // truncations, extensions, bad magic/version, absurd sizes, non-finite weights
    for cut in [0, 7, 19, 20, bytes.len() - 1] {
        assert!(MedusaHeads::from_bytes(&bytes[..cut]).is_err(), "cut {cut}");
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(MedusaHeads::from_bytes(&longer).is_err());
    let mut v = bytes.clone();
    v[0] ^= 1;
    assert!(MedusaHeads::from_bytes(&v).is_err());
    let mut v = bytes.clone();
    v[8] = 9;
    assert!(MedusaHeads::from_bytes(&v).is_err());
    let mut v = bytes.clone();
    v[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(MedusaHeads::from_bytes(&v).is_err());
    let mut v = bytes.clone();
    v[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(MedusaHeads::from_bytes(&v).is_err());
    let mut v = bytes.clone();
    v[20..24].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(MedusaHeads::from_bytes(&v).is_err());
    // seeded mutation: flip random bytes; the parser may accept or reject but must never panic
    let mut s = 0x1234_5678u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..4000 {
        let mut m = bytes.clone();
        for _ in 0..(1 + next() % 4) {
            let i = (next() % m.len() as u64) as usize;
            m[i] = next() as u8;
        }
        if next() % 5 == 0 {
            m.truncate((next() % m.len() as u64) as usize);
        }
        let _ = MedusaHeads::from_bytes(&m);
    }
}
