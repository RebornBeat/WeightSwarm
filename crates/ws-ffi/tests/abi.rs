use std::ffi::{CStr, CString, c_char, c_void};

use weightswarm::*;
use ws_core::builder::{ImportOptions, import_path};
use ws_core::format::testing::*;
use ws_store::{ObjectStore, StoreSink};

fn setup() -> (tempfile::TempDir, CString, Vec<u8>) {
    let home = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    let data = random_bytes(1_500_000, 5);
    let file = safetensors(
        &[StTensor {
            name: "w",
            dtype: "U8",
            shape: vec![1_500_000],
            data: data.clone(),
        }],
        &[],
    );
    std::fs::write(src.path().join("m.safetensors"), file).unwrap();
    let store = ObjectStore::open(home.path()).unwrap();
    let opts = ImportOptions {
        name: "abi".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let m = import_path(src.path(), &opts, &mut StoreSink(&store))
        .unwrap()
        .manifest;
    store
        .save_envelope(&ws_core::Envelope::unsigned(m))
        .unwrap();
    let path = CString::new(home.path().to_str().unwrap()).unwrap();
    (home, path, data)
}

fn err() -> String {
    unsafe { CStr::from_ptr(ws_last_error()) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn full_abi_roundtrip() {
    let (_home, path, data) = setup();
    unsafe {
        let s = ws_store_open(path.as_ptr());
        assert!(!s.is_null());
        let p = ws_provider_open(s, c"abi".as_ptr(), 0);
        assert!(!p.is_null(), "{}", err());
        assert_eq!(ws_tensor_count(p), 1);

        let mut name = [0 as c_char; 64];
        assert_eq!(
            ws_tensor_name(p, 0, name.as_mut_ptr(), name.len()),
            WsStatus::Ok
        );
        assert_eq!(CStr::from_ptr(name.as_ptr()).to_str().unwrap(), "w");
        assert_eq!(
            ws_tensor_name(p, 5, name.as_mut_ptr(), name.len()),
            WsStatus::OutOfRange
        );

        let mut info = std::mem::zeroed::<WsTensorInfo>();
        assert_eq!(
            ws_tensor_info_get(p, c"w".as_ptr(), &mut info),
            WsStatus::Ok
        );
        assert_eq!(info.byte_len, 1_500_000);
        assert_eq!((info.n_dims, info.shape[0]), (1, 1_500_000));
        assert_eq!(CStr::from_ptr(info.dtype.as_ptr()).to_str().unwrap(), "U8");

        let mut res = std::mem::zeroed::<WsResidency>();
        assert_eq!(
            ws_tensor_residency(p, c"w".as_ptr(), &mut res),
            WsStatus::Ok
        );
        assert_eq!(res.state, 2); // local, not yet in RAM

        let mut buf = vec![0u8; 1_500_000];
        assert_eq!(
            ws_tensor_read(
                p,
                c"w".as_ptr(),
                buf.as_mut_ptr() as *mut c_void,
                buf.len(),
                0,
                0
            ),
            WsStatus::Ok,
            "{}",
            err()
        );
        assert_eq!(buf, data);
        assert_eq!(
            ws_tensor_residency(p, c"w".as_ptr(), &mut res),
            WsStatus::Ok
        );
        assert_eq!(res.state, 3);

        // wrong destination size and unknown names are reported, not UB
        let mut small = vec![0u8; 10];
        assert_eq!(
            ws_tensor_read(
                p,
                c"w".as_ptr(),
                small.as_mut_ptr() as *mut c_void,
                10,
                0,
                0
            ),
            WsStatus::OutOfRange
        );
        assert_eq!(
            ws_tensor_read(
                p,
                c"nope".as_ptr(),
                small.as_mut_ptr() as *mut c_void,
                10,
                0,
                0
            ),
            WsStatus::NotFound
        );
        assert_eq!(
            ws_tensor_read(
                p,
                c"w".as_ptr(),
                small.as_mut_ptr() as *mut c_void,
                10,
                9,
                0
            ),
            WsStatus::InvalidArgument
        );
        assert_eq!(
            ws_tensor_read(
                p,
                std::ptr::null(),
                small.as_mut_ptr() as *mut c_void,
                10,
                0,
                0
            ),
            WsStatus::InvalidArgument
        );

        // arbitrary range
        let mut r = vec![0u8; 1000];
        let file_off = info.file_offset + 12345;
        assert_eq!(
            ws_range_read(
                p,
                c"m.safetensors".as_ptr(),
                file_off,
                1000,
                r.as_mut_ptr() as *mut c_void,
                1000,
                0,
                0
            ),
            WsStatus::Ok
        );
        assert_eq!(&r[..], &data[12345..13345]);

        // prefetch
        let names = [c"w".as_ptr()];
        let h = ws_prefetch_start(p, names.as_ptr(), 1, 1);
        assert!(!h.is_null(), "{}", err());
        let (mut rq, mut done, mut failed) = (0u64, 0u64, 0u64);
        for _ in 0..200 {
            if ws_prefetch_progress(h, &mut rq, &mut done, &mut failed) == 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!((failed, done), (0, rq));
        ws_prefetch_cancel(h);
        ws_prefetch_free(h);
        assert!(ws_prefetch_start(p, names.as_ptr(), 1, 77).is_null());

        let json = ws_provider_stats_json(p);
        let v: serde_json::Value =
            serde_json::from_str(CStr::from_ptr(json).to_str().unwrap()).unwrap();
        assert!(v["fetched_chunks"].as_u64().unwrap() > 0);
        ws_string_free(json);

        ws_provider_free(p);
        ws_store_free(s);
    }
}

#[test]
fn null_and_missing_inputs_are_safe() {
    unsafe {
        assert_eq!(ws_tensor_count(std::ptr::null()), 0);
        assert!(ws_provider_open(std::ptr::null(), c"x".as_ptr(), 0).is_null());
        assert!(ws_provider_stats_json(std::ptr::null()).is_null());
        ws_provider_free(std::ptr::null_mut());
        ws_store_free(std::ptr::null_mut());
        ws_prefetch_free(std::ptr::null_mut());
        ws_prefetch_cancel(std::ptr::null_mut());
        ws_string_free(std::ptr::null_mut());
        let (_h, path, _) = setup();
        let s = ws_store_open(path.as_ptr());
        assert!(ws_provider_open(s, c"does-not-exist".as_ptr(), 0).is_null());
        assert!(err().contains("not found"), "{}", err());
        ws_store_free(s);
    }
}
