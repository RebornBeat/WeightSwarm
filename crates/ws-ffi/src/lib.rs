//! C ABI over the WeightSwarm provider. See `include/weightswarm.h`.
#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::Duration;

use tokio::runtime::Runtime;
use ws_core::Error;
use ws_provider::{
    Lane, PrefetchHandle, ProviderConfig, ReadOptions, ResidencyState, WeightProvider,
};
use ws_store::ObjectStore;

mod session;
pub use session::*;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WsStatus {
    Ok = 0,
    InvalidArgument = 1,
    NotFound = 2,
    Unavailable = 3,
    Integrity = 4,
    Deadline = 5,
    Cancelled = 6,
    Io = 7,
    OutOfRange = 8,
    Internal = 9,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: impl Into<Vec<u8>>) {
    let c = CString::new(
        msg.into()
            .into_iter()
            .filter(|b| *b != 0)
            .collect::<Vec<u8>>(),
    )
    .unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = c);
}

fn status_of(e: &Error) -> WsStatus {
    match e {
        Error::NotFound(_) | Error::TensorNotFound(_) => WsStatus::NotFound,
        Error::Unavailable(_) => WsStatus::Unavailable,
        Error::Integrity { .. } => WsStatus::Integrity,
        Error::DeadlineExceeded => WsStatus::Deadline,
        Error::Cancelled => WsStatus::Cancelled,
        Error::Io(_) => WsStatus::Io,
        Error::OutOfRange(_) => WsStatus::OutOfRange,
        Error::Ambiguous(_) => WsStatus::InvalidArgument,
        _ => WsStatus::Internal,
    }
}

fn fail(e: Error) -> WsStatus {
    set_error(e.to_string());
    status_of(&e)
}

fn invalid(msg: &str) -> WsStatus {
    set_error(msg);
    WsStatus::InvalidArgument
}

/// Runs `f`, converting panics into `Internal` so they never unwind into C.
fn guarded<T>(default: T, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => {
            set_error("internal panic");
            default
        }
    }
}

unsafe fn cstr<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(p) }.to_str().ok()
    }
}

fn lane_of(v: c_int) -> Option<Lane> {
    Some(match v {
        0 => Lane::Inference,
        1 => Lane::Prefetch,
        2 => Lane::Background,
        3 => Lane::Seeding,
        _ => return None,
    })
}

fn opts(lane: c_int, deadline_ms: u64) -> Option<ReadOptions> {
    let mut o = ReadOptions::lane(lane_of(lane)?);
    if deadline_ms > 0 {
        o = o.with_deadline(Duration::from_millis(deadline_ms));
    }
    Some(o)
}

fn runtime() -> Result<Arc<Runtime>, Error> {
    Ok(Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .thread_name("ws-ffi")
            .build()?,
    ))
}

fn json_out(v: &serde_json::Value) -> *mut c_char {
    CString::new(v.to_string()).map_or(std::ptr::null_mut(), CString::into_raw)
}

pub struct WsStore {
    store: ObjectStore,
}

pub struct WsProvider {
    rt: Arc<Runtime>,
    provider: WeightProvider,
}

pub struct WsPrefetch {
    rt: Arc<Runtime>,
    handle: Option<PrefetchHandle>,
}

#[repr(C)]
pub struct WsTensorInfo {
    pub file_offset: u64,
    pub byte_len: u64,
    pub file_index: u32,
    pub n_dims: u32,
    pub shape: [u64; 8],
    pub dtype: [c_char; 32],
}

#[repr(C)]
pub struct WsResidency {
    pub state: c_int,
    pub total_chunks: u64,
    pub in_ram: u64,
    pub on_local_disk: u64,
    pub in_flight: u64,
}

#[unsafe(no_mangle)]
pub extern "C" fn ws_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_store_open(home: *const c_char) -> *mut WsStore {
    guarded(std::ptr::null_mut(), || {
        let path = if home.is_null() {
            ws_store::fsutil::default_home()
        } else {
            match unsafe { cstr(home) } {
                Some(s) => s.into(),
                None => {
                    invalid("home is not valid UTF-8");
                    return std::ptr::null_mut();
                }
            }
        };
        match ObjectStore::open(path) {
            Ok(store) => Box::into_raw(Box::new(WsStore { store })),
            Err(e) => {
                fail(e);
                std::ptr::null_mut()
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_store_free(s: *mut WsStore) {
    if !s.is_null() {
        drop(unsafe { Box::from_raw(s) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_provider_open(
    s: *const WsStore,
    reference: *const c_char,
    ram_budget: u64,
) -> *mut WsProvider {
    guarded(std::ptr::null_mut(), || {
        let (Some(s), Some(reference)) = (unsafe { s.as_ref() }, unsafe { cstr(reference) }) else {
            invalid("null store or invalid reference");
            return std::ptr::null_mut();
        };
        let root = match s.store.resolve(reference) {
            Ok(r) => r,
            Err(e) => {
                fail(e);
                return std::ptr::null_mut();
            }
        };
        let mut cfg = ProviderConfig::default();
        if ram_budget > 0 {
            cfg.ram_budget = ram_budget;
        }
        let rt = match runtime() {
            Ok(rt) => rt,
            Err(e) => {
                fail(e);
                return std::ptr::null_mut();
            }
        };
        match WeightProvider::open_local(&s.store, &root, cfg) {
            Ok(provider) => Box::into_raw(Box::new(WsProvider { rt, provider })),
            Err(e) => {
                fail(e);
                std::ptr::null_mut()
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_provider_free(p: *mut WsProvider) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_tensor_count(p: *const WsProvider) -> u64 {
    guarded(0, || {
        unsafe { p.as_ref() }.map_or(0, |p| p.provider.manifest().tensors.len() as u64)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_tensor_name(
    p: *const WsProvider,
    index: u64,
    buf: *mut c_char,
    cap: usize,
) -> WsStatus {
    guarded(WsStatus::Internal, || {
        let Some(p) = (unsafe { p.as_ref() }) else {
            return invalid("null provider");
        };
        if buf.is_null() || cap == 0 {
            return invalid("null or empty buffer");
        }
        let Some(t) = p.provider.manifest().tensors.get(index as usize) else {
            set_error("tensor index out of range");
            return WsStatus::OutOfRange;
        };
        let n = t.name.len().min(cap - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(t.name.as_ptr(), buf as *mut u8, n);
            *buf.add(n) = 0;
        }
        WsStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_tensor_info_get(
    p: *const WsProvider,
    name: *const c_char,
    out: *mut WsTensorInfo,
) -> WsStatus {
    guarded(WsStatus::Internal, || {
        let (Some(p), Some(name)) = (unsafe { p.as_ref() }, unsafe { cstr(name) }) else {
            return invalid("null provider or bad name");
        };
        if out.is_null() {
            return invalid("null out");
        }
        match p.provider.tensor_info(name) {
            Ok(t) => {
                let mut info = WsTensorInfo {
                    file_offset: t.offset,
                    byte_len: t.len,
                    file_index: t.file,
                    n_dims: t.shape.len().min(8) as u32,
                    shape: [0; 8],
                    dtype: [0; 32],
                };
                for (i, d) in t.shape.iter().take(8).enumerate() {
                    info.shape[i] = *d;
                }
                for (i, b) in t.dtype.bytes().take(31).enumerate() {
                    info.dtype[i] = b as c_char;
                }
                unsafe { out.write(info) };
                WsStatus::Ok
            }
            Err(e) => fail(e),
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_tensor_read(
    p: *const WsProvider,
    name: *const c_char,
    dst: *mut c_void,
    dst_len: usize,
    lane: c_int,
    deadline_ms: u64,
) -> WsStatus {
    guarded(WsStatus::Internal, || {
        let (Some(p), Some(name)) = (unsafe { p.as_ref() }, unsafe { cstr(name) }) else {
            return invalid("null provider or bad name");
        };
        let Some(o) = opts(lane, deadline_ms) else {
            return invalid("bad lane");
        };
        if dst.is_null() {
            return invalid("null destination");
        }
        match p.rt.block_on(p.provider.read_tensor(name, o)) {
            Ok(view) => {
                if view.data.len() != dst_len {
                    set_error(format!(
                        "destination is {dst_len} bytes, tensor is {}",
                        view.data.len()
                    ));
                    return WsStatus::OutOfRange;
                }
                let slice = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, dst_len) };
                match view.data.copy_into(slice) {
                    Ok(()) => WsStatus::Ok,
                    Err(e) => fail(e),
                }
            }
            Err(e) => fail(e),
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_range_read(
    p: *const WsProvider,
    file: *const c_char,
    offset: u64,
    len: u64,
    dst: *mut c_void,
    dst_len: usize,
    lane: c_int,
    deadline_ms: u64,
) -> WsStatus {
    guarded(WsStatus::Internal, || {
        let (Some(p), Some(file)) = (unsafe { p.as_ref() }, unsafe { cstr(file) }) else {
            return invalid("null provider or bad file");
        };
        let Some(o) = opts(lane, deadline_ms) else {
            return invalid("bad lane");
        };
        if (dst.is_null() && len > 0) || dst_len as u64 != len {
            return invalid("destination must be non-null and exactly len bytes");
        }
        match p.rt.block_on(p.provider.read_range(file, offset, len, o)) {
            Ok(seg) => {
                if len == 0 {
                    return WsStatus::Ok;
                }
                let slice = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, dst_len) };
                match seg.copy_into(slice) {
                    Ok(()) => WsStatus::Ok,
                    Err(e) => fail(e),
                }
            }
            Err(e) => fail(e),
        }
    })
}

/// Size in bytes of a file of the manifest (the file a ranged read addresses).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_file_size_get(
    p: *const WsProvider,
    file: *const c_char,
    out: *mut u64,
) -> WsStatus {
    guarded(WsStatus::Internal, || {
        let (Some(p), Some(file)) = (unsafe { p.as_ref() }, unsafe { cstr(file) }) else {
            return invalid("null provider or bad file");
        };
        if out.is_null() {
            return invalid("null out");
        }
        match p.provider.manifest().files.iter().find(|f| f.path == file) {
            Some(f) => {
                unsafe { *out = f.size };
                WsStatus::Ok
            }
            None => {
                set_error(format!("no file named {file:?} in the manifest"));
                WsStatus::NotFound
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_tensor_residency(
    p: *const WsProvider,
    name: *const c_char,
    out: *mut WsResidency,
) -> WsStatus {
    guarded(WsStatus::Internal, || {
        let (Some(p), Some(name)) = (unsafe { p.as_ref() }, unsafe { cstr(name) }) else {
            return invalid("null provider or bad name");
        };
        if out.is_null() {
            return invalid("null out");
        }
        match p.provider.residency(name) {
            Ok(r) => {
                let state = match r.state {
                    ResidencyState::Missing => 0,
                    ResidencyState::Fetching => 1,
                    ResidencyState::Local => 2,
                    ResidencyState::Resident => 3,
                };
                unsafe {
                    out.write(WsResidency {
                        state,
                        total_chunks: r.total_chunks as u64,
                        in_ram: r.in_ram as u64,
                        on_local_disk: r.on_local_disk as u64,
                        in_flight: r.in_flight as u64,
                    })
                };
                WsStatus::Ok
            }
            Err(e) => fail(e),
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_prefetch_start(
    p: *const WsProvider,
    names: *const *const c_char,
    n: usize,
    lane: c_int,
) -> *mut WsPrefetch {
    guarded(std::ptr::null_mut(), || {
        let Some(p) = (unsafe { p.as_ref() }) else {
            invalid("null provider");
            return std::ptr::null_mut();
        };
        let Some(lane) = lane_of(lane) else {
            invalid("bad lane");
            return std::ptr::null_mut();
        };
        if names.is_null() && n > 0 {
            invalid("null names");
            return std::ptr::null_mut();
        }
        let mut list = Vec::with_capacity(n);
        for i in 0..n {
            match unsafe { cstr(*names.add(i)) } {
                Some(s) => list.push(s),
                None => {
                    invalid("invalid tensor name");
                    return std::ptr::null_mut();
                }
            }
        }
        let _guard = p.rt.enter(); // prefetch spawns onto this provider's runtime
        match p.provider.prefetch_tensors(&list, lane) {
            Ok(h) => Box::into_raw(Box::new(WsPrefetch {
                rt: p.rt.clone(),
                handle: Some(h),
            })),
            Err(e) => {
                fail(e);
                std::ptr::null_mut()
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_prefetch_progress(
    h: *const WsPrefetch,
    requested: *mut u64,
    completed: *mut u64,
    failed: *mut u64,
) -> c_int {
    guarded(0, || {
        let Some(h) = (unsafe { h.as_ref() }) else {
            return 0;
        };
        let Some(handle) = h.handle.as_ref() else {
            return 1;
        };
        let r = handle.progress();
        unsafe {
            if !requested.is_null() {
                *requested = r.requested as u64;
            }
            if !completed.is_null() {
                *completed = r.completed as u64;
            }
            if !failed.is_null() {
                *failed = r.failed as u64;
            }
        }
        c_int::from(handle.is_finished())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_prefetch_cancel(h: *mut WsPrefetch) {
    if let Some(h) = unsafe { h.as_ref() }
        && let Some(handle) = &h.handle
    {
        handle.cancel();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_prefetch_free(h: *mut WsPrefetch) {
    if !h.is_null() {
        let h = unsafe { Box::from_raw(h) };
        let _enter = h.rt.enter();
        drop(h);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_provider_stats_json(p: *const WsProvider) -> *mut c_char {
    guarded(std::ptr::null_mut(), || {
        let Some(p) = (unsafe { p.as_ref() }) else {
            invalid("null provider");
            return std::ptr::null_mut();
        };
        let v = serde_json::json!({
            "ram": p.provider.stats().ram,
            "scheduler": p.provider.stats().scheduler,
            "chunk_requests": p.provider.stats().chunk_requests,
            "ram_hits": p.provider.stats().ram_hits,
            "coalesced": p.provider.stats().coalesced,
            "fetched_chunks": p.provider.stats().fetched_chunks,
            "fetched_bytes": p.provider.stats().fetched_bytes,
            "corrupt_chunks": p.provider.stats().corrupt_chunks,
            "source_errors": p.provider.stats().source_errors,
            "per_source": p.provider.stats().per_source,
        });
        CString::new(v.to_string()).map_or(std::ptr::null_mut(), CString::into_raw)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}
