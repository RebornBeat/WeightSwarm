//! The session half of the C ABI: swap, speculator, route feedback and recommendations.
use std::ffi::{CStr, CString, c_char};

use weightswarm::*;
use ws_core::builder::{ImportOptions, import_path};
use ws_core::format::{StTensor, safetensors};
use ws_store::{ObjectStore, StoreSink};

const LAYERS: u32 = 3;
const EXPERTS: u32 = 8;

fn import(store: &ObjectStore, name: &str, fill: u8, moe: bool) {
    let mut names = vec!["model.embed_tokens.weight".to_string()];
    if moe {
        for l in 0..LAYERS {
            for e in 0..EXPERTS {
                for w in ["w1", "w2", "w3"] {
                    names.push(format!(
                        "model.layers.{l}.block_sparse_moe.experts.{e}.{w}.weight"
                    ));
                }
            }
        }
    }
    let tensors: Vec<StTensor<'_>> = names
        .iter()
        .map(|n| StTensor {
            name: n,
            dtype: "F32",
            shape: vec![64, 256],
            data: vec![fill; 64 * 256 * 4],
        })
        .collect();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("model.safetensors"),
        safetensors(&tensors, &[]),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"mixtral","num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":4,
            "hidden_size":256,"num_local_experts":8,"num_experts_per_tok":2}"#,
    )
    .unwrap();
    let opts = ImportOptions {
        name: name.into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let m = import_path(dir.path(), &opts, &mut StoreSink(store))
        .unwrap()
        .manifest;
    store
        .save_envelope(&ws_core::Envelope::unsigned(m))
        .unwrap();
}

fn json(p: *mut c_char) -> serde_json::Value {
    assert!(!p.is_null(), "{}", err());
    // SAFETY: a string the library just returned, freed once.
    unsafe {
        let v = serde_json::from_slice(CStr::from_ptr(p).to_bytes()).unwrap();
        ws_string_free(p);
        v
    }
}

fn err() -> String {
    // SAFETY: always a valid string.
    unsafe { CStr::from_ptr(ws_last_error()) }
        .to_string_lossy()
        .into_owned()
}

unsafe fn first_byte(p: *const WsProvider) -> u8 {
    let mut buf = vec![0u8; 64 * 256 * 4];
    let r = unsafe {
        ws_tensor_read(
            p,
            c"model.embed_tokens.weight".as_ptr(),
            buf.as_mut_ptr().cast(),
            buf.len(),
            0,
            0,
        )
    };
    assert_eq!(r, WsStatus::Ok, "{}", err());
    buf[0]
}

#[test]
fn a_session_swaps_models_learns_routes_and_recommends() {
    let home = tempfile::tempdir().unwrap();
    let store = ObjectStore::open(home.path()).unwrap();
    import(&store, "moe", 1, true);
    import(&store, "small", 2, false);
    let path = CString::new(home.path().to_str().unwrap()).unwrap();
    // SAFETY: every pointer below comes from the library or a live buffer, and each handle is freed once.
    unsafe {
        let s = ws_store_open(path.as_ptr());
        let h = ws_session_begin(s, c"moe".as_ptr(), 0);
        assert!(!h.is_null(), "{}", err());
        assert!(ws_session_begin(s, c"nothing".as_ptr(), 0).is_null());

        // every token takes experts 3 and 5: they come to the front of what is known, and layer 1's are read ahead
        for step in 0..40u32 {
            let toks = [step, step + 1];
            ws_route_begin(h, toks.as_ptr(), 2);
            for l in 0..LAYERS {
                let routes = [3u32, 5, 5, 3];
                assert_eq!(
                    ws_route_stats(h, l, routes.as_ptr(), 2, 2, 2),
                    WsStatus::Ok,
                    "{}",
                    err()
                );
            }
        }
        let j = json(ws_session_json(h));
        let usage = j["experts"]["usage"]["usage"][1].as_array().unwrap();
        let mut order: Vec<usize> = (0..usage.len()).collect();
        order.sort_by(|a, b| {
            let v = |i: usize| usage[i].as_f64().unwrap();
            v(*b).total_cmp(&v(*a))
        });
        assert!(
            order[..2].contains(&3) && order[..2].contains(&5),
            "{usage:?}"
        );
        let p = ws_session_provider(h);
        let mut near = false;
        for _ in 0..200 {
            let mut r = std::mem::zeroed::<WsResidency>();
            let n = c"model.layers.1.block_sparse_moe.experts.3.w1.weight";
            assert_eq!(ws_tensor_residency(p, n.as_ptr(), &mut r), WsStatus::Ok);
            near = r.in_ram == r.total_chunks;
            if near {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(near, "a predicted expert was read ahead");

        // hostile or mistaken numbers are refused, not indexed with
        let bad = [99u32];
        assert_eq!(
            ws_route_stats(h, 0, bad.as_ptr(), 1, 1, 0),
            WsStatus::InvalidArgument
        );
        assert_eq!(
            ws_route_stats(h, 0, bad.as_ptr(), usize::MAX, 2, 0),
            WsStatus::InvalidArgument
        );

        // a swap changes the session; a handle taken before keeps its model
        assert_eq!(ws_session_swap(h, c"gone".as_ptr(), 1), WsStatus::NotFound);
        assert_eq!(first_byte(p), 1);
        assert_eq!(
            ws_session_swap(h, c"small".as_ptr(), 1),
            WsStatus::Ok,
            "{}",
            err()
        );
        let q = ws_session_provider(h);
        assert_eq!((first_byte(p), first_byte(q)), (1, 2));
        assert_eq!(json(ws_session_json(h))["model"]["name"], "small");
        assert_eq!(
            ws_route_stats(h, 0, [1u32].as_ptr(), 1, 1, 0),
            WsStatus::InvalidArgument,
            "a dense model has no routes"
        );

        assert!(ws_session_speculator(h).is_null());
        assert_eq!(
            ws_session_attach_speculator(h, c"small".as_ptr()),
            WsStatus::Ok
        );
        let d = ws_session_speculator(h);
        assert_eq!(first_byte(d), 2);
        assert_eq!(
            ws_session_attach_speculator(h, std::ptr::null()),
            WsStatus::Ok
        );
        assert!(ws_session_speculator(h).is_null());
        ws_session_end(h);
        assert_eq!(first_byte(q), 2, "a handle outlives its session");

        let m = json(ws_manifest_json(p));
        assert!(
            m["files"]
                .as_array()
                .unwrap()
                .iter()
                .any(|f| f["path"] == "config.json")
        );
        for x in [p, q, d] {
            ws_provider_free(x);
        }
        let r = json(ws_recommend_config_json(
            s,
            c"moe".as_ptr(),
            std::ptr::null(),
            0,
        ));
        assert!(r.is_object() && !r.as_object().unwrap().is_empty(), "{r}");
        assert!(ws_recommend_config_json(s, c"moe".as_ptr(), c"fastest".as_ptr(), 0).is_null());
        ws_store_free(s);
    }
}
