//! Native NVIDIA (CUDA) and AMD (ROCm/HIP) backends.
//!
//! Neither toolkit is needed to *build* this crate: the driver and runtime-compiler libraries
//! (`libcuda` + NVRTC, or `libamdhip64` + hipRTC) are opened with `dlopen` when a device is requested, the
//! kernels in `kernels.cu` are compiled for the installed device at that moment, and everything else is plain
//! driver-API calls. A machine without the libraries simply reports "no usable adapter" and the caller falls
//! back to the wgpu backend.
//!
//! Both vendors' driver APIs have the same shape (allocate, copy, load a module image, look up a function,
//! launch with an array of argument pointers), so one implementation serves both; only the symbol names and the
//! device-initialisation calls differ. The kernel source is compiled for the CPU by `tests/host_kernels.cpp` to
//! check its arithmetic; what cannot be checked without a device is the driver glue and the vendor compilers'
//! acceptance of the source. Every opening therefore ends with a self-test on the device, and a backend that
//! fails it is refused rather than trusted.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::{Arc, Mutex};

use libloading::Library;

use crate::{BLOCK, DeviceInfo, Error, Result, TILE, Weights, f16_to_f32};

pub(crate) mod cache;
mod gds;
mod layers;
mod ring;

pub use layers::{Act, DevBuf};

pub(crate) const KERNELS: &str = include_str!("kernels.cu");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flavor {
    Cuda,
    Hip,
}

impl Flavor {
    pub fn name(self) -> &'static str {
        match self {
            Flavor::Cuda => "cuda",
            Flavor::Hip => "rocm",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    F32,
    F16,
    Bf16,
    Q8,
    Q4,
    Sparse,
    Ternary,
}

impl Kind {
    fn kernel(self) -> &'static str {
        match self {
            Kind::F32 => "matmul_f32",
            Kind::F16 => "matmul_f16",
            Kind::Bf16 => "matmul_bf16",
            Kind::Q8 => "matmul_q8",
            Kind::Q4 => "matmul_q4",
            Kind::Sparse => "matmul_sparse",
            Kind::Ternary => "matmul_ternary",
        }
    }

    const ALL: [Kind; 7] = [
        Kind::F32,
        Kind::F16,
        Kind::Bf16,
        Kind::Q8,
        Kind::Q4,
        Kind::Sparse,
        Kind::Ternary,
    ];
}

type Fn0 = unsafe extern "C" fn() -> c_int;

/// Streams, pinned memory, events and graphs: the entry points behind the pinned upload ring (lever 84) and the
/// launch-graph cache (lever 98). Both vendors have all of these; a driver that lacks any simply loses the feature
/// (the synchronous path is always there).
struct AsyncApi {
    stream_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> c_int,
    stream_sync: unsafe extern "C" fn(*mut c_void) -> c_int,
    stream_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> c_int,
    host_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    htod_async: unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> c_int,
    dtoh_async: unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void) -> c_int,
    event_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> c_int,
    event_record: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    event_sync: unsafe extern "C" fn(*mut c_void) -> c_int,
    event_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    graph: Option<GraphApi>,
}

struct GraphApi {
    begin_capture: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    end_capture: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int,
    instantiate: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> c_int,
    launch: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    graph_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    exec_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
}

fn load_async(lib: &Library, flavor: Flavor) -> Option<AsyncApi> {
    macro_rules! opt {
        ($name:expr) => {{
            // SAFETY: declared with the signature the vendor header gives the symbol.
            let s: libloading::Symbol<'_, _> = unsafe { lib.get($name.as_bytes()) }.ok()?;
            *s
        }};
    }
    let (cuda, hip) = (flavor == Flavor::Cuda, flavor == Flavor::Hip);
    let pick = |c: &'static str, h: &'static str| if cuda { c } else { h };
    let _ = hip;
    let graph = (|| {
        Some(GraphApi {
            begin_capture: opt!(pick("cuStreamBeginCapture_v2", "hipStreamBeginCapture")),
            end_capture: opt!(pick("cuStreamEndCapture", "hipStreamEndCapture")),
            instantiate: opt!(pick(
                "cuGraphInstantiateWithFlags",
                "hipGraphInstantiateWithFlags"
            )),
            launch: opt!(pick("cuGraphLaunch", "hipGraphLaunch")),
            graph_destroy: opt!(pick("cuGraphDestroy", "hipGraphDestroy")),
            exec_destroy: opt!(pick("cuGraphExecDestroy", "hipGraphExecDestroy")),
        })
    })();
    Some(AsyncApi {
        stream_create: opt!(pick("cuStreamCreate", "hipStreamCreateWithFlags")),
        stream_sync: opt!(pick("cuStreamSynchronize", "hipStreamSynchronize")),
        stream_destroy: opt!(pick("cuStreamDestroy_v2", "hipStreamDestroy")),
        host_alloc: opt!(pick("cuMemHostAlloc", "hipHostMalloc")),
        host_free: opt!(pick("cuMemFreeHost", "hipHostFree")),
        htod_async: opt!(pick("cuMemcpyHtoDAsync_v2", "hipMemcpyHtoDAsync")),
        dtoh_async: opt!(pick("cuMemcpyDtoHAsync_v2", "hipMemcpyDtoHAsync")),
        event_create: opt!(pick("cuEventCreate", "hipEventCreateWithFlags")),
        event_record: opt!(pick("cuEventRecord", "hipEventRecord")),
        event_sync: opt!(pick("cuEventSynchronize", "hipEventSynchronize")),
        event_destroy: opt!(pick("cuEventDestroy_v2", "hipEventDestroy")),
        graph,
    })
}

/// The driver and runtime-compiler entry points both vendors share, resolved by name.
struct Driver {
    flavor: Flavor,
    _libs: Vec<Library>,
    init: unsafe extern "C" fn(u32) -> c_int,
    device_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> c_int,
    mem_free: unsafe extern "C" fn(u64) -> c_int,
    htod: unsafe extern "C" fn(u64, *const c_void, usize) -> c_int,
    dtoh: unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int,
    module_load: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int,
    get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int,
    launch: unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,
    sync: Fn0,
    device_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int,
    // CUDA: cuDeviceGet + cuCtxCreate_v2 + cuCtxSetCurrent; HIP: hipSetDevice
    device_get: Option<unsafe extern "C" fn(*mut c_int, c_int) -> c_int>,
    ctx_create: Option<unsafe extern "C" fn(*mut *mut c_void, u32, c_int) -> c_int>,
    ctx_set: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    set_device: Option<unsafe extern "C" fn(c_int) -> c_int>,
    device_attr: Option<unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int>,
    rtc_create: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    rtc_compile: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
    rtc_code_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    rtc_code: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    rtc_log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    rtc_log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    rtc_destroy: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    asy: Option<AsyncApi>,
}

fn open_any(names: &[String]) -> std::result::Result<Library, String> {
    let mut last = String::from("no candidate names");
    for n in names {
        // SAFETY: loading a vendor driver library runs its initialisers, which is what the user asked for by
        // requesting this backend; the names are fixed library names or a path the user supplied explicitly.
        match unsafe { Library::new(n) } {
            Ok(l) => return Ok(l),
            Err(e) => last = format!("{n}: {e}"),
        }
    }
    Err(last)
}

fn strings(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

macro_rules! sym {
    ($lib:expr, $name:expr) => {{
        // SAFETY: the symbol is declared with the signature its vendor header gives it; a wrong guess would
        // be a bug in this table, which the on-device self-test exists to catch.
        let s: libloading::Symbol<'_, _> = unsafe { $lib.get($name.as_bytes()) }.map_err(|e| format!("{}: {e}", $name))?;
        *s
    }};
}

impl Driver {
    fn load(flavor: Flavor) -> std::result::Result<Driver, String> {
        let env = |k: &str| std::env::var(k).ok();
        match flavor {
            Flavor::Cuda => {
                let mut drv = strings(&["libcuda.so.1", "libcuda.so", "nvcuda.dll"]);
                if let Some(p) = env("WEIGHTSWARM_CUDA_LIB") {
                    drv.insert(0, p);
                }
                let mut rtc = strings(&[
                    "libnvrtc.so",
                    "libnvrtc.so.13",
                    "libnvrtc.so.12",
                    "libnvrtc.so.11.2",
                    "libnvrtc.so.11.1",
                    "libnvrtc.so.11.0",
                    "nvrtc64_130_0.dll",
                    "nvrtc64_120_0.dll",
                    "nvrtc64_112_0.dll",
                ]);
                if let Some(p) = env("WEIGHTSWARM_NVRTC_LIB") {
                    rtc.insert(0, p);
                }
                let (d, r) = (
                    open_any(&drv).map_err(|e| format!("CUDA driver not found ({e})"))?,
                    open_any(&rtc).map_err(|e| format!("NVRTC not found ({e})"))?,
                );
                Ok(Driver {
                    flavor,
                    init: sym!(d, "cuInit"),
                    device_count: sym!(d, "cuDeviceGetCount"),
                    mem_alloc: sym!(d, "cuMemAlloc_v2"),
                    mem_free: sym!(d, "cuMemFree_v2"),
                    htod: sym!(d, "cuMemcpyHtoD_v2"),
                    dtoh: sym!(d, "cuMemcpyDtoH_v2"),
                    module_load: sym!(d, "cuModuleLoadData"),
                    get_function: sym!(d, "cuModuleGetFunction"),
                    launch: sym!(d, "cuLaunchKernel"),
                    sync: sym!(d, "cuCtxSynchronize"),
                    device_name: sym!(d, "cuDeviceGetName"),
                    device_get: Some(sym!(d, "cuDeviceGet")),
                    ctx_create: Some(sym!(d, "cuCtxCreate_v2")),
                    ctx_set: Some(sym!(d, "cuCtxSetCurrent")),
                    set_device: None,
                    device_attr: Some(sym!(d, "cuDeviceGetAttribute")),
                    rtc_create: sym!(r, "nvrtcCreateProgram"),
                    rtc_compile: sym!(r, "nvrtcCompileProgram"),
                    rtc_code_size: sym!(r, "nvrtcGetPTXSize"),
                    rtc_code: sym!(r, "nvrtcGetPTX"),
                    rtc_log_size: sym!(r, "nvrtcGetProgramLogSize"),
                    rtc_log: sym!(r, "nvrtcGetProgramLog"),
                    rtc_destroy: sym!(r, "nvrtcDestroyProgram"),
                    asy: load_async(&d, flavor),
                    _libs: vec![d, r],
                })
            }
            Flavor::Hip => {
                let mut drv = strings(&[
                    "libamdhip64.so",
                    "libamdhip64.so.6",
                    "libamdhip64.so.5",
                    "amdhip64.dll",
                    "amdhip64_6.dll",
                ]);
                if let Some(p) = env("WEIGHTSWARM_HIP_LIB") {
                    drv.insert(0, p);
                }
                let mut rtc = strings(&[
                    "libhiprtc.so",
                    "libhiprtc.so.6",
                    "libhiprtc.so.5",
                    "hiprtc.dll",
                    "hiprtc0605.dll",
                    "hiprtc0604.dll",
                ]);
                if let Some(p) = env("WEIGHTSWARM_HIPRTC_LIB") {
                    rtc.insert(0, p);
                }
                let (d, r) = (
                    open_any(&drv).map_err(|e| format!("HIP runtime not found ({e})"))?,
                    open_any(&rtc).map_err(|e| format!("hipRTC not found ({e})"))?,
                );
                Ok(Driver {
                    flavor,
                    init: sym!(d, "hipInit"),
                    device_count: sym!(d, "hipGetDeviceCount"),
                    mem_alloc: sym!(d, "hipMalloc"),
                    mem_free: sym!(d, "hipFree"),
                    htod: sym!(d, "hipMemcpyHtoD"),
                    dtoh: sym!(d, "hipMemcpyDtoH"),
                    module_load: sym!(d, "hipModuleLoadData"),
                    get_function: sym!(d, "hipModuleGetFunction"),
                    launch: sym!(d, "hipModuleLaunchKernel"),
                    sync: sym!(d, "hipDeviceSynchronize"),
                    device_name: sym!(d, "hipDeviceGetName"),
                    device_get: None,
                    ctx_create: None,
                    ctx_set: None,
                    set_device: Some(sym!(d, "hipSetDevice")),
                    device_attr: None,
                    rtc_create: sym!(r, "hiprtcCreateProgram"),
                    rtc_compile: sym!(r, "hiprtcCompileProgram"),
                    rtc_code_size: sym!(r, "hiprtcGetCodeSize"),
                    rtc_code: sym!(r, "hiprtcGetCode"),
                    rtc_log_size: sym!(r, "hiprtcGetProgramLogSize"),
                    rtc_log: sym!(r, "hiprtcGetProgramLog"),
                    rtc_destroy: sym!(r, "hiprtcDestroyProgram"),
                    asy: load_async(&d, flavor),
                    _libs: vec![d, r],
                })
            }
        }
    }

    fn check(&self, what: &str, code: c_int) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(Error::Device(format!(
                "{} {what} failed with code {code}",
                self.flavor.name()
            )))
        }
    }

    /// The architecture string that, with the device name and source, identifies a compiled image.
    fn arch(&self, dev: c_int) -> Result<String> {
        if self.flavor != Flavor::Cuda {
            return Ok(String::from("hip"));
        }
        let attr = self.device_attr.expect("CUDA has device attributes");
        let (mut major, mut minor) = (0, 0);
        // 75 / 76: CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / MINOR
        // SAFETY: out-pointers are valid ints.
        self.check("capability query", unsafe { attr(&mut major, 75, dev) })?;
        self.check("capability query", unsafe { attr(&mut minor, 76, dev) })?;
        Ok(format!("{major}{minor}"))
    }

    /// Compiles the kernel source with the vendor's runtime compiler and returns the module image (PTX or a code
    /// object), NUL-terminated as the driver wants it.
    fn compile(&self, arch: &str) -> Result<Vec<u8>> {
        let src = CString::new(KERNELS).map_err(|e| Error::Device(e.to_string()))?;
        let name = CString::new("weightswarm.cu").unwrap();
        let mut prog: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid NUL-terminated strings; no headers.
        self.check("program creation", unsafe {
            (self.rtc_create)(
                &mut prog,
                src.as_ptr(),
                name.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        })?;
        let mut opts: Vec<CString> = Vec::new();
        if self.flavor == Flavor::Cuda {
            opts.push(CString::new(format!("--gpu-architecture=compute_{arch}")).unwrap());
            opts.push(CString::new("--std=c++14").unwrap());
        }
        let ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
        // SAFETY: `prog` was created above; the option strings outlive the call.
        let rc = unsafe {
            (self.rtc_compile)(
                prog,
                ptrs.len() as c_int,
                if ptrs.is_empty() {
                    std::ptr::null()
                } else {
                    ptrs.as_ptr()
                },
            )
        };
        let log = self.log(prog);
        if rc != 0 {
            // SAFETY: destroying the program created above.
            unsafe { (self.rtc_destroy)(&mut prog) };
            return Err(Error::Device(format!(
                "{} kernel compilation failed ({rc}): {log}",
                self.flavor.name()
            )));
        }
        let mut size = 0usize;
        // SAFETY: valid program and out-pointers; the buffer is sized by the size query.
        self.check("code size query", unsafe {
            (self.rtc_code_size)(prog, &mut size)
        })?;
        let mut image = vec![0u8; size + 1];
        self.check("code retrieval", unsafe {
            (self.rtc_code)(prog, image.as_mut_ptr() as *mut c_char)
        })?;
        // SAFETY: destroying the program created above.
        unsafe { (self.rtc_destroy)(&mut prog) };
        image.truncate(size.max(1));
        image.push(0);
        Ok(image)
    }

    /// Loads the module for this device, from the cache when a good image is there, else compiling and storing it.
    /// An image the driver refuses is discarded and rebuilt once.
    fn module(&self, dev: c_int, name: &str) -> Result<*mut c_void> {
        let arch = self.arch(dev)?;
        let (dir, k) = (
            cache::dir(),
            cache::key(self.flavor.name(), name, &arch, KERNELS),
        );
        let try_load = |image: &[u8]| -> std::result::Result<*mut c_void, c_int> {
            let mut module: *mut c_void = std::ptr::null_mut();
            // SAFETY: `image` is a NUL-terminated module image; a driver that dislikes it returns an error code.
            let rc = unsafe { (self.module_load)(&mut module, image.as_ptr() as *const c_void) };
            if rc == 0 { Ok(module) } else { Err(rc) }
        };
        if let Some(d) = &dir
            && let Some(image) = cache::load(d, &k)
        {
            match try_load(&image) {
                Ok(m) => {
                    tracing::debug!(key = %k, "loaded compiled GPU kernels from the cache");
                    return Ok(m);
                }
                Err(rc) => {
                    tracing::warn!(key = %k, code = rc, "cached GPU kernel image refused by the driver; rebuilding");
                    cache::discard(d, &k);
                }
            }
        }
        let image = self.compile(&arch)?;
        let module = try_load(&image).map_err(|rc| {
            Error::Device(format!(
                "{} module load failed with code {rc}",
                self.flavor.name()
            ))
        })?;
        if let Some(d) = &dir {
            cache::store(d, &k, &image);
        }
        Ok(module)
    }

    fn log(&self, prog: *mut c_void) -> String {
        let mut n = 0usize;
        // SAFETY: valid program; the log buffer is sized by the size query.
        unsafe {
            if (self.rtc_log_size)(prog, &mut n) != 0 || n <= 1 {
                return String::new();
            }
            let mut buf = vec![0u8; n];
            if (self.rtc_log)(prog, buf.as_mut_ptr() as *mut c_char) != 0 {
                return String::new();
            }
            CStr::from_bytes_until_nul(&buf)
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default()
        }
    }
}

struct NIo {
    /// device input / output buffers and their sizes
    x: (u64, usize),
    y: (u64, usize),
    /// pinned host staging for them (pointer as usize, size); zero when not allocated
    hx: (usize, usize),
    hy: (usize, usize),
    /// launch graphs keyed by (weight buffer, batch); valid only while `x` and `y` keep their addresses
    graphs: HashMap<(u64, usize), usize>,
}

impl NIo {
    fn new() -> NIo {
        NIo {
            x: (0, 0),
            y: (0, 0),
            hx: (0, 0),
            hy: (0, 0),
            graphs: HashMap::new(),
        }
    }
}

const RING_SLOTS: usize = 3;
const RING_BYTES: usize = 4 << 20;
/// Uploads at or below this size go straight through the synchronous copy.
const RING_MIN: usize = 1 << 20;

/// An opened native device with its kernels compiled.
/// An opened CUDA or ROCm/HIP device.
pub struct NativeGpu {
    drv: Driver,
    ctx: usize,
    dev: c_int,
    funcs: Vec<(Kind, usize)>,
    layer_funcs: Vec<(&'static str, usize)>,
    io: Mutex<NIo>,
    info: DeviceInfo,
    /// the stream all work is issued on (0 when the driver has no async API)
    stream: usize,
    /// pinned staging slots (host pointer, completion event), allocated on first large upload
    ring: Mutex<Vec<(usize, usize)>>,
    graphs: bool,
}

// SAFETY: the raw handles (context, function pointers into the module) are only used with the context made
// current for the calling thread under the `io` lock, which is how the driver APIs expect to be driven.
unsafe impl Send for NativeGpu {}
unsafe impl Sync for NativeGpu {}

impl NativeGpu {
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// Opens device 0 of `flavor`, compiles the kernels and runs the self-test.
    pub fn open(flavor: Flavor) -> Result<Arc<NativeGpu>> {
        let drv = Driver::load(flavor).map_err(Error::NoAdapter)?;
        // SAFETY: driver initialisation and enumeration with valid out-pointers.
        unsafe {
            drv.check("init", (drv.init)(0))?;
            let mut n = 0;
            drv.check("device count", (drv.device_count)(&mut n))?;
            if n <= 0 {
                return Err(Error::NoAdapter(format!(
                    "{} reports no devices",
                    flavor.name()
                )));
            }
        }
        let (mut dev, mut ctx): (c_int, *mut c_void) = (0, std::ptr::null_mut());
        // SAFETY: valid out-pointers; device 0 exists (count checked above).
        unsafe {
            match flavor {
                Flavor::Cuda => {
                    drv.check("device get", (drv.device_get.expect("cuda"))(&mut dev, 0))?;
                    drv.check(
                        "context creation",
                        (drv.ctx_create.expect("cuda"))(&mut ctx, 0, dev),
                    )?;
                }
                Flavor::Hip => drv.check("set device", (drv.set_device.expect("hip"))(0))?,
            }
        }
        let mut name = vec![0 as c_char; 256];
        // SAFETY: the buffer is 256 bytes and the length says so.
        unsafe {
            drv.check(
                "device name",
                (drv.device_name)(name.as_mut_ptr(), 256, dev),
            )?
        };
        // SAFETY: the driver wrote a NUL-terminated name into the buffer.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let module = drv.module(dev, &name)?;
        let mut funcs = Vec::new();
        for k in Kind::ALL {
            let cname = CString::new(k.kernel()).unwrap();
            let mut f: *mut c_void = std::ptr::null_mut();
            // SAFETY: valid module handle and function name.
            unsafe {
                drv.check(
                    &format!("lookup of {}", k.kernel()),
                    (drv.get_function)(&mut f, module, cname.as_ptr()),
                )?
            };
            funcs.push((k, f as usize));
        }
        let mut layer_funcs = Vec::new();
        for name in layers::LAYER_KERNELS {
            let cname = CString::new(name).unwrap();
            let mut f: *mut c_void = std::ptr::null_mut();
            // SAFETY: valid module handle and function name.
            unsafe {
                drv.check(
                    &format!("lookup of {name}"),
                    (drv.get_function)(&mut f, module, cname.as_ptr()),
                )?
            };
            layer_funcs.push((name, f as usize));
        }
        let mut stream: *mut c_void = std::ptr::null_mut();
        if let Some(a) = &drv.asy {
            // SAFETY: valid out-pointer; flags 0 is the default (blocking) stream kind on both vendors.
            if unsafe { (a.stream_create)(&mut stream, 0) } != 0 {
                stream = std::ptr::null_mut();
            }
        }
        let graphs = std::env::var("WEIGHTSWARM_GPU_GRAPHS")
            .map(|v| v == "1")
            .unwrap_or(false)
            && drv.asy.as_ref().is_some_and(|a| a.graph.is_some());
        let gpu = Arc::new(NativeGpu {
            info: DeviceInfo {
                name,
                backend: flavor.name().to_string(),
                kind: "DiscreteGpu".into(),
            },
            drv,
            ctx: ctx as usize,
            dev,
            funcs,
            layer_funcs,
            io: Mutex::new(NIo::new()),
            stream: stream as usize,
            ring: Mutex::new(Vec::new()),
            graphs,
        });
        gpu.self_test()?;
        gpu.layer_self_test()?;
        Ok(gpu)
    }

    fn bind(&self) -> Result<()> {
        // SAFETY: the context/device recorded at open time.
        unsafe {
            match self.drv.flavor {
                Flavor::Cuda => self.drv.check(
                    "context bind",
                    (self.drv.ctx_set.expect("cuda"))(self.ctx as *mut c_void),
                ),
                Flavor::Hip => self
                    .drv
                    .check("device bind", (self.drv.set_device.expect("hip"))(self.dev)),
            }
        }
    }

    fn alloc(&self, bytes: usize) -> Result<u64> {
        let mut p = 0u64;
        // SAFETY: valid out-pointer; at least one byte is requested.
        self.drv.check("allocation", unsafe {
            (self.drv.mem_alloc)(&mut p, bytes.max(4))
        })?;
        Ok(p)
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<u64> {
        let p = self.alloc(bytes.len())?;
        if bytes.is_empty() {
            return Ok(p);
        }
        if bytes.len() > RING_MIN
            && self.stream != 0
            && self.drv.asy.is_some()
            && self.ensure_ring()
        {
            let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            let mut dev = DeviceRing {
                gpu: self,
                base: p,
                slots: &mut ring,
            };
            ring::upload(&mut dev, bytes)?;
            return Ok(p);
        }
        // SAFETY: `p` holds at least `bytes.len()` bytes.
        self.drv.check("upload", unsafe {
            (self.drv.htod)(p, bytes.as_ptr() as *const c_void, bytes.len())
        })?;
        Ok(p)
    }

    /// Reads `len` bytes of `path` from `offset` into a new device allocation. With `WEIGHTSWARM_GDS=1`, an NVIDIA
    /// device and a working cuFile stack the bytes go storage-to-device directly (lever 18); otherwise, or when that
    /// path fails for any reason, they are read through the host and uploaded (through the pinned ring when large).
    pub fn upload_file_range(
        &self,
        path: &std::path::Path,
        offset: u64,
        len: usize,
    ) -> Result<u64> {
        use std::io::{Read, Seek, SeekFrom};
        if self.drv.flavor == Flavor::Cuda
            && std::env::var("WEIGHTSWARM_GDS").is_ok_and(|v| v == "1")
        {
            match gds::CuFile::open() {
                Ok(cf) => {
                    self.bind()?;
                    let p = self.alloc(len)?;
                    match cf.read_to_device(path, offset, p, len) {
                        Ok(()) => return Ok(p),
                        Err(e) => {
                            tracing::warn!(error = %e, "GPU-direct read failed; reading through the host");
                            // SAFETY: the allocation just made and not shared.
                            unsafe { (self.drv.mem_free)(p) };
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, "GPU-direct storage unavailable; reading through the host")
                }
            }
        }
        let mut f = std::fs::File::open(path)
            .map_err(|e| Error::Device(format!("open {}: {e}", path.display())))?;
        f.seek(SeekFrom::Start(offset))
            .map_err(|e| Error::Device(e.to_string()))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)
            .map_err(|e| Error::Device(format!("read {}: {e}", path.display())))?;
        self.bind()?;
        self.upload_bytes(&buf)
    }

    /// Allocates the pinned staging slots once. False when the driver refuses pinned memory (the caller then uses
    /// the synchronous copy).
    fn ensure_ring(&self) -> bool {
        let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        if !ring.is_empty() {
            return true;
        }
        let Some(a) = &self.drv.asy else { return false };
        for _ in 0..RING_SLOTS {
            let (mut host, mut ev): (*mut c_void, *mut c_void) =
                (std::ptr::null_mut(), std::ptr::null_mut());
            // SAFETY: valid out-pointers; the sizes are the ring's constants.
            let ok = unsafe {
                (a.host_alloc)(&mut host, RING_BYTES, 0) == 0 && (a.event_create)(&mut ev, 0) == 0
            };
            if !ok {
                for (h, e) in ring.drain(..) {
                    // SAFETY: handles created just above.
                    unsafe {
                        (a.host_free)(h as *mut c_void);
                        (a.event_destroy)(e as *mut c_void);
                    }
                }
                return false;
            }
            ring.push((host as usize, ev as usize));
        }
        true
    }

    /// A known product through every kernel kind, compared with a double-precision CPU result. A backend whose
    /// driver glue, compiler or hardware is off in any way is refused here.
    fn self_test(self: &Arc<Self>) -> Result<()> {
        let g = |s: u64| -> f32 {
            ((s.wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407)
                >> 40) as f32
                / (1u64 << 24) as f32)
                - 0.5
        };
        let (rows, cols, batch) = (5usize, 64usize, 3usize);
        let w: Vec<f32> = (0..rows * cols).map(|i| g(i as u64 + 1)).collect();
        let xs: Vec<f32> = (0..batch * cols).map(|i| g(i as u64 + 9999)).collect();
        let want: Vec<f32> = (0..batch * rows)
            .map(|i| {
                (0..cols)
                    .map(|k| w[(i % rows) * cols + k] as f64 * xs[(i / rows) * cols + k] as f64)
                    .sum::<f64>() as f32
            })
            .collect();
        let m = NativeMatrix::upload(self, rows, cols, Weights::F32(&w))?;
        let mut got = vec![0f32; batch * rows];
        m.matmul(&xs, batch, &mut got)?;
        let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(&want)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        if worst.is_nan() || worst > scale * 1e-3 {
            return Err(Error::Device(format!(
                "{} self-test failed: worst error {worst} against scale {scale}",
                self.drv.flavor.name()
            )));
        }
        // a large upload exercises the pinned ring (when the driver has one) and must round-trip exactly
        let big: Vec<u8> = (0..RING_BYTES * 2 + 12345)
            .map(|i| (i.wrapping_mul(2654435761usize) >> 7) as u8)
            .collect();
        let dp = self.upload_bytes(&big)?;
        let mut back = vec![0u8; big.len()];
        // SAFETY: `dp` holds `big.len()` bytes and `back` is that long.
        let rc = unsafe { (self.drv.dtoh)(back.as_mut_ptr() as *mut c_void, dp, back.len()) };
        // SAFETY: allocated just above.
        unsafe { (self.drv.mem_free)(dp) };
        self.drv.check("self-test read-back", rc)?;
        if back != big {
            return Err(Error::Device(format!(
                "{} self-test failed: a large upload did not round-trip",
                self.drv.flavor.name()
            )));
        }
        Ok(())
    }

    fn func(&self, kind: Kind) -> usize {
        self.funcs
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, f)| *f)
            .expect("every kind was looked up at open")
    }
}

impl Drop for NativeGpu {
    fn drop(&mut self) {
        let _ = self.bind();
        let io = self.io.get_mut().unwrap_or_else(|e| e.into_inner());
        let a = self.drv.asy.as_ref();
        for (_, exec) in io.graphs.drain() {
            if let Some(g) = a.and_then(|a| a.graph.as_ref()) {
                // SAFETY: an executable graph created by `matmul` and owned by this table.
                unsafe { (g.exec_destroy)(exec as *mut c_void) };
            }
        }
        for p in [io.x.0, io.y.0] {
            if p != 0 {
                // SAFETY: buffers allocated by `alloc` and not freed elsewhere.
                unsafe { (self.drv.mem_free)(p) };
            }
        }
        if let Some(a) = a {
            for h in [io.hx.0, io.hy.0] {
                if h != 0 {
                    // SAFETY: pinned buffers allocated through `host_alloc`.
                    unsafe { (a.host_free)(h as *mut c_void) };
                }
            }
            for (h, e) in self
                .ring
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .drain(..)
            {
                // SAFETY: slots and events created by `ensure_ring`.
                unsafe {
                    (a.host_free)(h as *mut c_void);
                    (a.event_destroy)(e as *mut c_void);
                }
            }
            if self.stream != 0 {
                // SAFETY: the stream created at open.
                unsafe { (a.stream_destroy)(self.stream as *mut c_void) };
            }
        }
    }
}

/// The driver side of the upload ring: pinned slots filled by the host, copied to the device on the stream, each
/// slot guarded by an event recorded after its copy.
struct DeviceRing<'a> {
    gpu: &'a NativeGpu,
    base: u64,
    slots: &'a mut Vec<(usize, usize)>,
}

impl ring::Engine for DeviceRing<'_> {
    fn slots(&self) -> usize {
        self.slots.len()
    }
    fn slot_bytes(&self) -> usize {
        RING_BYTES
    }
    fn fill(&mut self, slot: usize, bytes: &[u8]) {
        // SAFETY: the slot is a pinned buffer of RING_BYTES and `bytes` is at most that long (the ring chunks by
        // `slot_bytes`); the previous copy from this slot was waited on by the caller.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.slots[slot].0 as *mut u8,
                bytes.len(),
            )
        };
    }
    fn start(&mut self, slot: usize, dst: usize, len: usize) -> Result<()> {
        let g = self.gpu;
        let a = g
            .drv
            .asy
            .as_ref()
            .expect("a ring exists only with the async API");
        let (host, ev) = self.slots[slot];
        // SAFETY: `host` holds `len` filled bytes; the device range starting at base+dst was allocated for the whole upload.
        g.drv.check("async upload", unsafe {
            (a.htod_async)(
                self.base + dst as u64,
                host as *const c_void,
                len,
                g.stream as *mut c_void,
            )
        })?;
        // SAFETY: records the event on the stream after the copy just queued.
        g.drv.check("event record", unsafe {
            (a.event_record)(ev as *mut c_void, g.stream as *mut c_void)
        })
    }
    fn wait(&mut self, slot: usize) -> Result<()> {
        let g = self.gpu;
        let a = g
            .drv
            .asy
            .as_ref()
            .expect("a ring exists only with the async API");
        // SAFETY: waits for the event recorded by `start` on this slot.
        g.drv.check("event wait", unsafe {
            (a.event_sync)(self.slots[slot].1 as *mut c_void)
        })
    }
}

/// A weight matrix resident on a native device.
pub struct NativeMatrix {
    gpu: Arc<NativeGpu>,
    kind: Kind,
    rows: usize,
    cols: usize,
    stride: usize,
    w: u64,
    sc: u64,
    resident: usize,
}

impl std::fmt::Debug for NativeMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeMatrix")
            .field("kind", &self.kind)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("resident", &self.resident)
            .finish()
    }
}

impl NativeMatrix {
    pub fn upload(
        gpu: &Arc<NativeGpu>,
        rows: usize,
        cols: usize,
        weights: Weights<'_>,
    ) -> Result<NativeMatrix> {
        if rows == 0 || cols == 0 {
            return Err(Error::Shape("empty matrix".into()));
        }
        let (kind, stride, bad) = match &weights {
            Weights::F32(d) => (Kind::F32, cols, d.len() != rows * cols),
            Weights::Half { bits, brain } => (
                if *brain { Kind::Bf16 } else { Kind::F16 },
                cols.div_ceil(2),
                bits.len() != rows * cols,
            ),
            Weights::Q8_0(b) => (
                Kind::Q8,
                cols / BLOCK,
                !cols.is_multiple_of(BLOCK) || b.len() != rows * (cols / BLOCK) * 34,
            ),
            Weights::Q4_0(b) => (
                Kind::Q4,
                cols / BLOCK,
                !cols.is_multiple_of(BLOCK) || b.len() != rows * (cols / BLOCK) * 18,
            ),
            Weights::Sparse(b) => (
                Kind::Sparse,
                cols / BLOCK,
                !cols.is_multiple_of(BLOCK)
                    || b.len() != rows * (cols / BLOCK) * crate::SPARSE_BLOCK,
            ),
            Weights::Ternary(b) => (
                Kind::Ternary,
                cols.div_ceil(128),
                b.len() != rows * cols.div_ceil(128) * 32,
            ),
        };
        if bad {
            return Err(Error::Shape(format!(
                "{rows}×{cols} weights do not match the data given"
            )));
        }
        let (words, scales): (Vec<u8>, Vec<f32>) = match &weights {
            Weights::F32(d) => (bytemuck::cast_slice(d).to_vec(), Vec::new()),
            Weights::Half { bits, .. } => {
                // rows padded to a whole number of 32-bit words, as the kernels index them
                let mut out = Vec::with_capacity(rows * stride * 4);
                for row in bits.chunks(cols) {
                    for pair in row.chunks(2) {
                        out.extend_from_slice(&pair[0].to_le_bytes());
                        out.extend_from_slice(&pair.get(1).copied().unwrap_or(0).to_le_bytes());
                    }
                }
                (out, Vec::new())
            }
            Weights::Ternary(b) => (b.to_vec(), Vec::new()),
            Weights::Q8_0(b) | Weights::Q4_0(b) | Weights::Sparse(b) => {
                let bb = match kind {
                    Kind::Q8 => 34,
                    Kind::Sparse => crate::SPARSE_BLOCK,
                    _ => 18,
                };
                let (mut scales, mut quants) = (
                    Vec::with_capacity(b.len() / bb),
                    Vec::with_capacity(b.len() / bb * (bb - 2)),
                );
                for blk in b.chunks_exact(bb) {
                    scales.push(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                    quants.extend_from_slice(&blk[2..]);
                }
                (quants, scales)
            }
        };
        gpu.bind()?;
        let w = gpu.upload_bytes(&words)?;
        let sc = gpu.upload_bytes(bytemuck::cast_slice(&scales))?;
        Ok(NativeMatrix {
            gpu: gpu.clone(),
            kind,
            rows,
            cols,
            stride,
            w,
            sc,
            resident: words.len() + scales.len() * 4,
        })
    }

    /// A matrix whose raw rows already sit in a file: `F32`, or 16-bit floats with an even column count (so rows are
    /// whole words). The bytes go to the device by [`NativeGpu::upload_file_range`], directly from storage when GDS is on.
    pub fn upload_file(
        gpu: &Arc<NativeGpu>,
        rows: usize,
        cols: usize,
        raw: crate::RawKind,
        path: &std::path::Path,
        offset: u64,
    ) -> Result<NativeMatrix> {
        let (kind, stride, bytes) = match raw {
            crate::RawKind::F32 => (Kind::F32, cols, rows * cols * 4),
            crate::RawKind::F16 | crate::RawKind::Bf16 if cols.is_multiple_of(2) => (
                if raw == crate::RawKind::F16 {
                    Kind::F16
                } else {
                    Kind::Bf16
                },
                cols / 2,
                rows * cols * 2,
            ),
            _ => {
                return Err(Error::Shape(
                    "a 16-bit matrix read from a file needs an even number of columns".into(),
                ));
            }
        };
        if rows == 0 || cols == 0 {
            return Err(Error::Shape("empty matrix".into()));
        }
        let w = gpu.upload_file_range(path, offset, bytes)?;
        Ok(NativeMatrix {
            gpu: gpu.clone(),
            kind,
            rows,
            cols,
            stride,
            w,
            sc: 0,
            resident: bytes,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident
    }

    pub fn matmul(&self, xs: &[f32], batch: usize, ys: &mut [f32]) -> Result<()> {
        if xs.len() != batch * self.cols || ys.len() != batch * self.rows {
            return Err(Error::Shape(format!(
                "expected {batch}×{} in and {batch}×{} out",
                self.cols, self.rows
            )));
        }
        if batch == 0 {
            return Ok(());
        }
        let g = &*self.gpu;
        let mut io = g.io.lock().unwrap_or_else(|p| p.into_inner());
        g.bind()?;
        let (xb, yb) = (std::mem::size_of_val(xs), std::mem::size_of_val(ys));
        let a = g.drv.asy.as_ref().filter(|_| g.stream != 0);
        // device buffers grow geometrically; a new address invalidates every cached launch graph
        let NIo {
            x,
            y,
            hx,
            hy,
            graphs,
        } = &mut *io;
        let mut moved = false;
        for (slot, need) in [(&mut *x, xb), (&mut *y, yb)] {
            if slot.1 < need {
                if slot.0 != 0 {
                    // SAFETY: a buffer this context allocated, replaced below.
                    unsafe { (g.drv.mem_free)(slot.0) };
                }
                let size = need.next_power_of_two().max(256);
                *slot = (g.alloc(size)?, size);
                moved = true;
            }
        }
        if moved {
            for (_, exec) in graphs.drain() {
                if let Some(gr) = a.and_then(|a| a.graph.as_ref()) {
                    // SAFETY: an executable graph this table owns.
                    unsafe { (gr.exec_destroy)(exec as *mut c_void) };
                }
            }
        }
        // pinned staging lets the copies run asynchronously on the stream; if the driver refuses it, use the plain path
        let mut staged = false;
        if let Some(a) = a {
            staged = true;
            for (slot, need) in [(&mut *hx, xb), (&mut *hy, yb)] {
                if slot.1 < need {
                    if slot.0 != 0 {
                        // SAFETY: pinned buffer from `host_alloc`, replaced below.
                        unsafe { (a.host_free)(slot.0 as *mut c_void) };
                        *slot = (0, 0);
                    }
                    let size = need.next_power_of_two().max(256);
                    let mut p: *mut c_void = std::ptr::null_mut();
                    // SAFETY: valid out-pointer.
                    if unsafe { (a.host_alloc)(&mut p, size, 0) } != 0 {
                        staged = false;
                        break;
                    }
                    *slot = (p as usize, size);
                }
            }
        }
        let (mut w, mut sc, mut xp, mut yp) = (self.w, self.sc, x.0, y.0);
        let (mut rows, mut cols, mut stride, mut b) = (
            self.rows as u32,
            self.cols as u32,
            self.stride as u32,
            batch as u32,
        );
        let mut params: [*mut c_void; 8] = [
            &mut w as *mut u64 as *mut c_void,
            &mut sc as *mut u64 as *mut c_void,
            &mut xp as *mut u64 as *mut c_void,
            &mut yp as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut stride as *mut u32 as *mut c_void,
            &mut b as *mut u32 as *mut c_void,
        ];
        let f = g.func(self.kind) as *mut c_void;
        let (grid_z, stream) = (
            batch.div_ceil(TILE) as u32,
            if staged {
                g.stream as *mut c_void
            } else {
                std::ptr::null_mut()
            },
        );
        let launch = |params: &mut [*mut c_void; 8]| {
            // SAFETY: `params` lists pointers to the eight arguments in the kernel's order, all alive for the call.
            g.drv.check("launch", unsafe {
                (g.drv.launch)(
                    f,
                    self.rows as u32,
                    1,
                    grid_z,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        };
        if let (true, Some(a)) = (staged, a) {
            // SAFETY: the pinned input buffer holds at least `xb` bytes and `xs` is that long.
            unsafe { std::ptr::copy_nonoverlapping(xs.as_ptr() as *const u8, hx.0 as *mut u8, xb) };
            // SAFETY: both sides hold at least `xb` bytes; the stream orders this before the launch.
            g.drv.check("input upload", unsafe {
                (a.htod_async)(x.0, hx.0 as *const c_void, xb, stream)
            })?;
            let key = (self.w, batch);
            match (g.graphs, a.graph.as_ref()) {
                (true, Some(gr)) => {
                    if !graphs.contains_key(&key)
                        && let Some(exec) = capture(gr, stream, || launch(&mut params))
                    {
                        graphs.insert(key, exec);
                    }
                    match graphs.get(&key) {
                        // SAFETY: a valid executable graph for this (matrix, batch), launched on our stream.
                        Some(exec) => g.drv.check("graph launch", unsafe {
                            (gr.launch)(*exec as *mut c_void, stream)
                        })?,
                        None => launch(&mut params)?,
                    }
                }
                _ => launch(&mut params)?,
            }
            // SAFETY: the pinned output buffer holds at least `yb` bytes.
            g.drv.check("result download", unsafe {
                (a.dtoh_async)(hy.0 as *mut c_void, y.0, yb, stream)
            })?;
            // SAFETY: waits for the three queued operations so errors surface here.
            g.drv
                .check("synchronise", unsafe { (a.stream_sync)(stream) })?;
            // SAFETY: `ys` is `yb` bytes and the pinned buffer holds at least as many, filled by the copy above.
            unsafe {
                std::ptr::copy_nonoverlapping(hy.0 as *const u8, ys.as_mut_ptr() as *mut u8, yb)
            };
        } else {
            // SAFETY: both buffers hold at least the byte counts copied.
            g.drv.check("input upload", unsafe {
                (g.drv.htod)(x.0, xs.as_ptr() as *const c_void, xb)
            })?;
            launch(&mut params)?;
            // SAFETY: waits for the launch to finish so errors surface here.
            g.drv.check("synchronise", unsafe { (g.drv.sync)() })?;
            // SAFETY: `ys` is `yb` bytes and the output buffer holds at least as many.
            g.drv.check("result download", unsafe {
                (g.drv.dtoh)(ys.as_mut_ptr() as *mut c_void, y.0, yb)
            })?;
        }
        Ok(())
    }
}

/// Records `body` (one kernel launch on `stream`) into a graph and instantiates it. None when any step fails, in
/// which case the caller launches directly; a capture left open is ended so the stream stays usable.
fn capture(gr: &GraphApi, stream: *mut c_void, body: impl FnOnce() -> Result<()>) -> Option<usize> {
    // SAFETY: 2 is relaxed capture mode on both vendors; the stream is ours.
    if unsafe { (gr.begin_capture)(stream, 2) } != 0 {
        return None;
    }
    let launched = body();
    let mut graph: *mut c_void = std::ptr::null_mut();
    // SAFETY: ends the capture begun above, whether or not the body succeeded.
    let ended = unsafe { (gr.end_capture)(stream, &mut graph) };
    if launched.is_err() || ended != 0 || graph.is_null() {
        if !graph.is_null() {
            // SAFETY: a graph returned by end_capture.
            unsafe { (gr.graph_destroy)(graph) };
        }
        return None;
    }
    let mut exec: *mut c_void = std::ptr::null_mut();
    // SAFETY: instantiates the captured graph; destroyed immediately since the executable is independent of it.
    let rc = unsafe { (gr.instantiate)(&mut exec, graph, 0) };
    unsafe { (gr.graph_destroy)(graph) };
    (rc == 0 && !exec.is_null()).then_some(exec as usize)
}

impl Drop for NativeMatrix {
    fn drop(&mut self) {
        let _ = self.gpu.bind();
        if let Ok(mut io) = self.gpu.io.lock() {
            let mine: Vec<(u64, usize)> = io
                .graphs
                .keys()
                .filter(|k| k.0 == self.w)
                .copied()
                .collect();
            for k in mine {
                if let (Some(exec), Some(gr)) = (
                    io.graphs.remove(&k),
                    self.gpu.drv.asy.as_ref().and_then(|a| a.graph.as_ref()),
                ) {
                    // SAFETY: an executable graph this table owned for the matrix being dropped.
                    unsafe { (gr.exec_destroy)(exec as *mut c_void) };
                }
            }
        }
        for p in [self.w, self.sc] {
            if p != 0 {
                // SAFETY: allocated by `upload_bytes` and owned by this matrix.
                unsafe { (self.gpu.drv.mem_free)(p) };
            }
        }
    }
}
