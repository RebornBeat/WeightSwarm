//! The device-resident decoder, run on host memory ([`HostDevice`]), must agree with the ordinary forward pass:
//! same greedy tokens, logits within f32 reassociation noise, across the architecture features it claims.

use std::sync::Arc;
use ws_runtime::config::{Activation, LocalLayers};
use ws_runtime::engine::{Engine, GenParams};
use ws_runtime::kv::KvFormat;
use ws_runtime::loader::Scheme;
use ws_runtime::model::{Model, Want};
use ws_runtime::resident::{HostDevice, ResidentDecoder};
use ws_runtime::sampler::{Sampler, SamplerConfig};
use ws_runtime::testing::{random_tensors, tiny_config};

fn model_with(f: impl FnOnce(&mut ws_runtime::Config)) -> Arc<Model> {
    let mut cfg = tiny_config();
    f(&mut cfg);
    Arc::new(random_tensors(&cfg, 41, Scheme::Hf).model(None, 1))
}

fn greedy() -> Sampler {
    Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..SamplerConfig::default()
    })
}

fn agree(model: Arc<Model>, label: &str) {
    let prompt: Vec<u32> = (0..9).map(|i| (i * 7 + 3) % 90).collect();
    let params = GenParams {
        max_new: 24,
        stop: vec![],
    };
    // reference: the host forward pass
    let mut eng = Engine::new(model.clone(), KvFormat::F32);
    let want = eng.generate(&prompt, &params, &mut greedy()).unwrap();
    // logits after the prompt
    let mut cache = ws_runtime::kv::KvCache::new(&model.cfg, KvFormat::F32);
    let ref_logits = model
        .forward(&prompt, &mut cache, Want::Last)
        .unwrap()
        .remove(0);

    let mut dec = ResidentDecoder::new(model.clone(), HostDevice::new(1), 128).unwrap();
    let logits = dec.forward(&prompt).unwrap();
    let worst = logits
        .iter()
        .zip(&ref_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(worst < 2e-3, "{label}: logits differ by {worst}");
    dec.reset();
    let mut history = Vec::new();
    let got = dec
        .generate_streaming(&prompt, &params, &mut greedy(), &mut history, &mut |_| true)
        .unwrap();
    assert_eq!(got, want, "{label}: greedy tokens differ");
    // a second request sharing the prompt reuses the device cache and gives the same answer
    let again = dec
        .generate_streaming(&prompt, &params, &mut greedy(), &mut history, &mut |_| true)
        .unwrap();
    assert_eq!(again, want, "{label}: prefix reuse changed the output");
}

#[test]
fn plain_llama_style() {
    agree(model_with(|_| {}), "plain");
}

#[test]
fn rotary_variants() {
    agree(model_with(|c| c.rope_interleaved = true), "interleaved");
    agree(
        model_with(|c| c.arch.rotary_dim = Some(8)),
        "partial rotary",
    );
}

#[test]
fn gemma_style_norms_windows_and_softcap() {
    agree(
        model_with(|c| {
            c.arch.activation = Activation::GeluTanh;
            c.arch.post_norms = true;
            c.arch.qk_norm = true;
            c.arch.norm_plus_one = true;
            c.arch.embed_scale = Some((c.dim as f32).sqrt());
            c.arch.sliding_window = Some(6);
            c.arch.local_layers = LocalLayers::EvenOnly;
            c.arch.rope_local_theta = Some(1000.0);
            c.arch.attn_softcap = Some(30.0);
            c.arch.logit_softcap = Some(20.0);
        }),
        "gemma-like",
    );
}

#[test]
fn exact_gelu_and_untied_or_tied_heads() {
    agree(
        model_with(|c| {
            c.arch.activation = Activation::Gelu;
            c.tie_embeddings = true;
        }),
        "gelu, tied",
    );
}

#[test]
fn what_it_cannot_run_is_refused_with_a_reason() {
    let m = model_with(|c| c.arch.layer_norm = true);
    let why = ResidentDecoder::<HostDevice>::unsupported(&m).expect("LayerNorm models are outside");
    assert!(why.contains("LayerNorm"), "{why}");
    assert!(ResidentDecoder::new(m, HostDevice::new(1), 16).is_err());
    let relu = model_with(|c| c.arch.activation = Activation::Relu);
    assert!(ResidentDecoder::<HostDevice>::unsupported(&relu).is_some());
}

#[test]
fn context_limits_are_enforced() {
    let m = model_with(|_| {});
    let mut dec = ResidentDecoder::new(m, HostDevice::new(1), 5).unwrap();
    assert_eq!(dec.capacity(), 5);
    dec.forward(&[1, 2, 3, 4, 5]).unwrap();
    assert!(dec.forward(&[6]).is_err(), "a sixth position does not fit");
    assert!(dec.forward(&[]).is_err());
    dec.reset();
    assert!(dec.forward(&[500]).is_err(), "out-of-vocabulary token");
}
