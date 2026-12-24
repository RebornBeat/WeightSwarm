//! Latent attention with DeepSeek's routing: the invariants every attention kind here has to keep. That the numbers are
//! DeepSeek's is checked against transformers by `scripts/verify_deepseek.py`.

use ws_core::builder::{ImportOptions, NullSink, import_path};
use ws_core::format::{StTensor, safetensors};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_runtime::loader::{LoadOptions, load_model, load_streamed_moe};
use ws_runtime::{Config, KvCache, KvFormat, Want};
use ws_store::{LinkFile, LinkRecord, ObjectStore};

const JSON: &str = r#"{"model_type":"deepseek_v3","vocab_size":90,"hidden_size":32,"intermediate_size":64,
 "moe_intermediate_size":32,"num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":4,"qk_nope_head_dim":16,
 "qk_rope_head_dim":8,"v_head_dim":12,"kv_lora_rank":24,"q_lora_rank":20,"first_k_dense_replace":1,"n_routed_experts":8,
 "num_experts_per_tok":2,"n_shared_experts":1,"n_group":4,"topk_group":2,"routed_scaling_factor":1.5,"rms_norm_eps":1e-6,
 "rope_theta":10000.0,"max_position_embeddings":512,"tie_word_embeddings":false}"#;

/// GLM-5.4 in small: layer 0, then layers 1 and 2 three times over, then layer 3. Layers 0 and 2 pick 9 positions to look at.
fn looped_json() -> String {
    JSON.replace("deepseek_v3", "glm_loop_text")
        .replace("\"num_hidden_layers\":3", "\"num_hidden_layers\":4")
        .replace("\"n_group\":4,\"topk_group\":2", "\"n_group\":1,\"topk_group\":1")
        .replace(
            "\"tie_word",
            r#""loop_prelude_layers":1,"loop_layers":2,"loop_coda_layers":1,"loop_cycles":3,"loop_swa_window":6,"index_topk":9,
            "index_n_heads":16,"index_head_dim":32,"indexer_types":["full","shared","full","shared"],"tie_word"#,
        )
}

fn write(dir: &std::path::Path, json: &str, layers: u64) {
    let glm = json.contains("glm");
    let mut seed = 5u64;
    let mut t: Vec<(String, Vec<u64>)> = vec![
        ("model.embed_tokens.weight".into(), vec![90, 32]),
        ("lm_head.weight".into(), vec![90, 32]),
        ("model.norm.weight".into(), vec![32]),
    ];
    if glm {
        for round in 0..3 {
            t.push((format!("loop_region_gate_1_{round}.weight"), vec![1, 32]));
            t.push((format!("loop_region_gate_1_{round}.bias"), vec![1]));
        }
    }
    for l in 0..layers {
        let mut add = |n: &str, s: &[u64]| t.push((format!("model.layers.{l}.{n}"), s.to_vec()));
        add("input_layernorm.weight", &[32]);
        add("post_attention_layernorm.weight", &[32]);
        add("self_attn.q_a_proj.weight", &[20, 32]);
        add("self_attn.q_a_layernorm.weight", &[20]);
        add("self_attn.q_b_proj.weight", &[96, 20]);
        add("self_attn.kv_a_proj_with_mqa.weight", &[32, 32]);
        add("self_attn.kv_a_layernorm.weight", &[24]);
        add("self_attn.kv_b_proj.weight", &[112, 24]);
        add("self_attn.o_proj.weight", &[32, 48]);
        if glm && l % 2 == 0 {
            add("self_attn.indexer.wq_b.weight", &[16 * 32, 20]);
            add("self_attn.indexer.wk.weight", &[32, 32]);
            add("self_attn.indexer.k_norm.weight", &[32]);
            add("self_attn.indexer.k_norm.bias", &[32]);
            add("self_attn.indexer.weights_proj.weight", &[16, 32]);
        }
        let mut ffn = |p: &str, w: u64| {
            add(&format!("{p}.gate_proj.weight"), &[w, 32]);
            add(&format!("{p}.up_proj.weight"), &[w, 32]);
            add(&format!("{p}.down_proj.weight"), &[32, w]);
        };
        if l == 0 {
            ffn("mlp", 64);
        } else {
            ffn("mlp.shared_experts", 32);
            for e in 0..8 {
                ffn(&format!("mlp.experts.{e}"), 32);
            }
            add("mlp.gate.weight", &[8, 32]);
            add("mlp.gate.e_score_correction_bias", &[8]);
        }
    }
    let tensors: Vec<StTensor<'_>> = t
        .iter()
        .map(|(n, s)| StTensor {
            name: n,
            dtype: "F32",
            shape: s.clone(),
            data: (0..s.iter().product::<u64>())
                .flat_map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                    (if n.contains("norm") { 1.0 + v * 0.2 } else { v }).to_le_bytes()
                })
                .collect(),
        })
        .collect();
    std::fs::write(dir.join("model.safetensors"), safetensors(&tensors, &[])).unwrap();
    std::fs::write(dir.join("config.json"), json).unwrap();
}

fn provider(dir: &std::path::Path) -> (tempfile::TempDir, WeightProvider) {
    let home = tempfile::tempdir().unwrap();
    let store = ObjectStore::open(home.path()).unwrap();
    let opts = ImportOptions {
        name: "ds".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let r = import_path(dir, &opts, &mut NullSink).unwrap();
    let root = store
        .save_envelope(&ws_core::Envelope::unsigned(r.manifest))
        .unwrap();
    let files = r
        .files
        .iter()
        .map(|f| LinkFile {
            path: f.rel.clone(),
            size: f.size,
            mtime_ns: f.mtime_ns,
        })
        .collect();
    store
        .save_link(&LinkRecord {
            manifest: root,
            base: dir.to_path_buf(),
            files,
        })
        .unwrap();
    let p = WeightProvider::open_local(&store, &root, ProviderConfig::default()).unwrap();
    (home, p)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn latent_attention_keeps_every_cache_invariant() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), JSON, 3);
    let (_home, p) = provider(dir.path());
    let cfg = Config::from_hf_json(JSON).unwrap();
    let opts = LoadOptions {
        prepack: false,
        quantize: None,
        threads: 2,
        adapter: None,
    };
    let model = load_model(&p, &cfg, &opts).await.unwrap();
    let toks: Vec<u32> = (0..100).map(|i| (i * 37 + 11) % 90).collect();
    let kinds = [
        KvFormat::F32,
        KvFormat::Q8_0,
        KvFormat::Tiled,
        KvFormat::Fp8E4M3,
        KvFormat::F16,
    ];
    let mut plain = Vec::new();
    for f in kinds {
        let mut whole = KvCache::new(&cfg, f);
        let want = model.forward(&toks, &mut whole, Want::All).unwrap();
        // one token at a time
        let mut c = KvCache::new(&cfg, f);
        let single: Vec<Vec<f32>> = toks
            .iter()
            .flat_map(|t| model.forward(&[*t], &mut c, Want::All).unwrap())
            .collect();
        assert_eq!(single, want, "{f:?}: batched and single passes agree");
        // rollback
        c.truncate(71);
        let again = model.forward(&toks[71..], &mut c, Want::Last).unwrap();
        assert_eq!(again[0], want[99], "{f:?}: rollback");
        // blocks taken out and joined again
        let mut joined = KvCache::from_blocks(&[whole.block(0).unwrap()]).unwrap();
        let rest = model.forward(&toks[64..], &mut joined, Want::Last).unwrap();
        assert_eq!(rest[0], want[99], "{f:?}: a restored block");
        if f == KvFormat::F32 {
            // one row of kv_rank + rope_dim floats per position, not heads × (key + value)
            assert_eq!(whole.bytes(), 3 * 100 * (24 + 8) * 4);
            plain = want;
        } else {
            let (a, b) = (&plain[99], &want[99]);
            let d = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            let top = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(d < 0.2 * top, "{f:?}: {d} against {top}");
        }
    }
    let plan = ws_runtime::kv::plan(&model, &toks, 3 * 512 * 36).unwrap();
    assert_ne!(plan, KvFormat::F32);

    // experts read on demand, a budget of a few at a time
    let (streamed, ..) = load_streamed_moe(&p, &cfg, &opts, 1 << 20, 1, 40 << 10)
        .await
        .unwrap();
    let got = streamed
        .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
        .unwrap();
    assert_eq!(got, plain, "streamed experts give the same bits");
}

#[test]
fn impossible_latent_configurations_are_refused() {
    for (a, b) in [
        ("\"qk_rope_head_dim\":8", "\"qk_rope_head_dim\":7"),
        ("\"qk_rope_head_dim\":8", "\"qk_rope_head_dim\":0"),
        ("\"kv_lora_rank\":24", "\"x\":24"),
        ("\"v_head_dim\":12", "\"v_head_dim\":0"),
        ("\"n_group\":4", "\"n_group\":3"),
        ("\"topk_group\":2", "\"topk_group\":9"),
        ("\"num_experts_per_tok\":2", "\"num_experts_per_tok\":5"),
        ("\"tie_word", "\"attention_bias\":true,\"tie_word"),
    ] {
        assert!(JSON.contains(a));
        let c = Config::from_hf_json(&JSON.replace(a, b)).and_then(|c| c.validate());
        assert!(c.is_err(), "{b}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn repeated_layers_with_sparse_attention_keep_every_cache_invariant() {
    let json = looped_json();
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &json, 4);
    let (_home, p) = provider(dir.path());
    let cfg = Config::from_hf_json(&json).unwrap();
    assert_eq!((cfg.layers, cfg.slots()), (4, 8));
    let order: Vec<_> = (0..8).map(|s| cfg.slot(s)).collect();
    let rounds = [(1, 0), (2, 0), (1, 1), (2, 1), (1, 2), (2, 2)];
    assert_eq!(order[1..7], rounds);
    assert_eq!((order[0], order[7]), ((0, 0), (3, 0)));
    let opts = LoadOptions {
        prepack: false,
        quantize: None,
        threads: 2,
        adapter: None,
    };
    let model = load_model(&p, &cfg, &opts).await.unwrap();
    let toks: Vec<u32> = (0..100).map(|i| (i * 37 + 11) % 90).collect();
    for f in [
        KvFormat::F32,
        KvFormat::Q8_0,
        KvFormat::Tiled,
        KvFormat::F16,
    ] {
        let mut whole = KvCache::new(&cfg, f);
        let want = model.forward(&toks, &mut whole, Want::All).unwrap();
        let mut c = KvCache::new(&cfg, f);
        let single: Vec<Vec<f32>> = toks
            .iter()
            .flat_map(|t| model.forward(&[*t], &mut c, Want::All).unwrap())
            .collect();
        assert_eq!(single, want, "{f:?}: batched and single passes agree");
        if f == KvFormat::F32 {
            // eight banks, and the index keys of two layers
            assert_eq!(whole.bytes(), 100 * (8 * (24 + 8) + 2 * 32) * 4);
        }
        c.truncate(71);
        let again = model.forward(&toks[71..], &mut c, Want::Last).unwrap();
        assert_eq!(again[0], want[99], "{f:?}: rollback");
        let mut joined = KvCache::from_blocks(&[whole.block(0).unwrap()]).unwrap();
        let rest = model.forward(&toks[64..], &mut joined, Want::Last).unwrap();
        assert_eq!(rest[0], want[99], "{f:?}: a restored block");

        // two branches after 80 tokens: the true continuation as nodes 0, 2, 4, 5 and another as 1, 3
        let mut tree = KvCache::new(&cfg, f);
        model.forward(&toks[..80], &mut tree, Want::Last).unwrap();
        let nodes = [toks[80], 5, toks[81], 6, toks[82], toks[83]];
        let parents = [usize::MAX, usize::MAX, 0, 1, 2, 4];
        let got = model.forward_tree(&nodes, &parents, &mut tree).unwrap();
        for (node, at) in [(0, 80), (2, 81), (4, 82), (5, 83)] {
            assert_eq!(got[node], want[at], "{f:?}: node {node} of a tree");
        }
        tree.keep_path(80, &[0, 2, 4, 5]);
        let rest = model.forward(&toks[84..], &mut tree, Want::Last).unwrap();
        assert_eq!(rest[0], want[99], "{f:?}: after keeping a branch");
    }

    // layers read on demand with room for one or two
    let want = model
        .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
        .unwrap();
    let (streamed, ..) = load_streamed_moe(&p, &cfg, &opts, 40 << 10, 1, 40 << 10)
        .await
        .unwrap();
    let got = streamed
        .forward(&toks, &mut KvCache::new(&cfg, KvFormat::F32), Want::All)
        .unwrap();
    assert_eq!(got, want, "streamed layers give the same bits");

    // a context that never exceeds the number of chosen positions needs no scorer, and gives the same start
    let mut short = cfg.clone();
    short.max_seq = 9;
    let small = load_model(&p, &short, &opts).await.unwrap();
    let mut c = KvCache::new(&short, KvFormat::F32);
    let got = small.forward(&toks[..9], &mut c, Want::All).unwrap();
    assert_eq!(got[..], want[..9]);
    assert_eq!(c.bytes(), 9 * 8 * (24 + 8) * 4);
}

#[test]
fn impossible_loops_and_scorers_are_refused() {
    let json = looped_json();
    for (a, b) in [
        ("\"loop_layers\":2", "\"loop_layers\":0"),
        ("\"loop_layers\":2", "\"loop_layers\":4"),
        ("\"loop_cycles\":3", "\"loop_cycles\":1"),
        ("\"loop_cycles\":3", "\"loop_cycles\":1000000"),
        ("\"loop_swa_window\":6", "\"loop_swa_window\":0"),
        ("\"index_topk\":9", "\"index_topk\":0"),
        ("\"index_head_dim\":32", "\"index_head_dim\":4"),
        ("[\"full\",\"shared\",", "[\"shared\",\"full\","),
        ("[\"full\",\"shared\",", "[\"full\","),
    ] {
        assert!(json.contains(a), "{a}");
        let c = Config::from_hf_json(&json.replace(a, b)).and_then(|c| c.validate());
        assert!(c.is_err(), "{b}");
    }
}

#[test]
fn eight_bit_floats_decode_exactly_with_power_of_two_scales() {
    use ws_runtime::loader::decode_fp8;
    // 1.0, -1.5, the smallest and the largest value
    let row = [0x38u8, 0xBC, 0x01, 0x7E];
    let values: Vec<u8> = row.iter().chain(&row).copied().collect();
    let out = decode_fp8(&[2, 4], &values, "U8", &[2, 2], &[127, 128, 120, 7]).unwrap();
    let got: Vec<f32> = out
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
        .collect();
    let small = 2f32.powi(-9);
    let tiny = 2f32.powi(-120);
    let want = [
        1.0,
        -1.5,
        2.0 * small,
        896.0,
        1.0 / 128.0,
        -1.5 / 128.0,
        small * tiny,
        448.0 * tiny,
    ];
    assert_eq!(got, want);
    // one float scale over a 2 × 4 block
    let s = 0.5f32.to_le_bytes();
    assert!(decode_fp8(&[2, 4], &values, "F32", &[1, 1], &s).is_some());
    for (shape, dtype, scales) in [
        ([2u64, 3], "U8", vec![127u8; 4]), // does not match the bytes
        ([2, 4], "U8", vec![127; 3]),
        ([2, 4], "U8", vec![255; 4]), // not a number
    ] {
        assert!(decode_fp8(&shape, &values, dtype, &[2, 2], &scales).is_none());
    }
}
