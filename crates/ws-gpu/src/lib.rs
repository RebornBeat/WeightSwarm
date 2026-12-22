//! GPU matrix products through three backends behind one API: native CUDA (NVIDIA), native ROCm/HIP (AMD),
//! and wgpu (Vulkan, Metal, DX12; a software Vulkan device such as lavapipe also works, which is how the
//! wgpu path is tested without a physical GPU). The CUDA and HIP paths load their driver libraries at run
//! time and are described in `native`.
//!
//! A [`GpuMatrix`] keeps one weight matrix resident on the device. [`GpuMatrix::matmul`] computes
//! `Y = X·Wᵀ` for a batch of input vectors: the inputs are uploaded, one workgroup per output row
//! reduces the dot products for up to [`TILE`] batch columns, and the result is read back.
//!
//! Kernels read the weights in their stored form: `F32`, 16-bit floats (IEEE half or bfloat16,
//! two per 32-bit word), `Q8_0` and `Q4_0` (per-block scales widened to `f32` at upload, quants
//! packed four or eight to a word). Every other format is dequantized to `f32` by the caller
//! before upload ([`Weights::F32`]), which costs memory but not correctness.
//!
//! The reduction order differs from the CPU's canonical dot, so GPU results agree with the CPU to
//! rounding error, not bit for bit.

/// Batch columns computed per dispatch.
pub const TILE: usize = 4;
pub(crate) const BLOCK: usize = 32;

mod native;
mod wgpu_backend;

pub use native::Flavor;
use native::{NativeGpu, NativeMatrix};
use wgpu_backend::{WgpuGpu, WgpuMatrix};

use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("no usable GPU adapter: {0}")]
    NoAdapter(String),
    #[error("GPU device request failed: {0}")]
    Device(String),
    #[error("GPU read-back failed: {0}")]
    Readback(String),
    #[error("{0}")]
    Shape(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// What the chosen adapter is.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub backend: String,
    /// "DiscreteGpu", "IntegratedGpu", "VirtualGpu", "Cpu" (a software device) or "Other".
    pub kind: String,
}

/// Weights in a form a kernel reads directly.
pub enum Weights<'a> {
    F32(&'a [f32]),
    /// 16-bit float bit patterns; `brain` selects bfloat16 over IEEE half.
    Half {
        bits: &'a [u16],
        brain: bool,
    },
    /// ggml `Q8_0` rows: per 32 weights a little-endian f16 scale and 32 signed bytes.
    Q8_0(&'a [u8]),
    /// ggml `Q4_0` rows: per 32 weights a little-endian f16 scale and 16 bytes of nibbles.
    Q4_0(&'a [u8]),
}

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// Raw little-endian element types a file can hold rows of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawKind {
    F32,
    F16,
    Bf16,
}

/// Which backend to open.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BackendChoice {
    /// CUDA, then ROCm, then wgpu; the first that opens and passes its self-test.
    #[default]
    Auto,
    Cuda,
    Rocm,
    Wgpu,
}

impl std::str::FromStr for BackendChoice {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cuda" | "nvidia" => Ok(Self::Cuda),
            "rocm" | "hip" | "amd" => Ok(Self::Rocm),
            "wgpu" | "vulkan" | "metal" | "dx12" => Ok(Self::Wgpu),
            other => Err(format!(
                "unknown GPU backend '{other}' (auto, cuda, rocm, wgpu)"
            )),
        }
    }
}

enum Inner {
    Wgpu(Arc<WgpuGpu>),
    Native(Arc<NativeGpu>),
}

/// An opened GPU device.
pub struct Gpu {
    inner: Inner,
}

impl Gpu {
    /// Opens the wgpu backend (the portable one). `allow_software` accepts a CPU Vulkan device.
    pub fn new(allow_software: bool) -> Result<Arc<Gpu>> {
        Self::new_with(BackendChoice::Wgpu, allow_software)
    }

    /// Opens the requested backend. `Auto` tries CUDA, ROCm, then wgpu and reports every failure if none opens.
    pub fn new_with(choice: BackendChoice, allow_software: bool) -> Result<Arc<Gpu>> {
        let native = |f: Flavor| {
            NativeGpu::open(f).map(|g| {
                Arc::new(Gpu {
                    inner: Inner::Native(g),
                })
            })
        };
        let portable = || {
            WgpuGpu::new(allow_software).map(|g| {
                Arc::new(Gpu {
                    inner: Inner::Wgpu(g),
                })
            })
        };
        match choice {
            BackendChoice::Cuda => native(Flavor::Cuda),
            BackendChoice::Rocm => native(Flavor::Hip),
            BackendChoice::Wgpu => portable(),
            BackendChoice::Auto => {
                let mut why = Vec::new();
                for attempt in [
                    native(Flavor::Cuda).map_err(|e| format!("cuda: {e}")),
                    native(Flavor::Hip).map_err(|e| format!("rocm: {e}")),
                    portable().map_err(|e| format!("wgpu: {e}")),
                ] {
                    match attempt {
                        Ok(g) => return Ok(g),
                        Err(e) => why.push(e),
                    }
                }
                Err(Error::NoAdapter(why.join("; ")))
            }
        }
    }

    pub fn info(&self) -> &DeviceInfo {
        match &self.inner {
            Inner::Wgpu(g) => g.info(),
            Inner::Native(g) => g.info(),
        }
    }
}

enum MatrixInner {
    Wgpu(WgpuMatrix),
    Native(NativeMatrix),
}

/// One weight matrix resident on a device.
pub struct GpuMatrix {
    inner: MatrixInner,
}

impl std::fmt::Debug for GpuMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.inner {
            MatrixInner::Wgpu(m) => m.fmt(f),
            MatrixInner::Native(m) => m.fmt(f),
        }
    }
}

impl GpuMatrix {
    /// Uploads `rows × cols` weights. Fails on a shape the bytes do not match.
    pub fn upload(
        gpu: &Arc<Gpu>,
        rows: usize,
        cols: usize,
        weights: Weights<'_>,
    ) -> Result<GpuMatrix> {
        let inner = match &gpu.inner {
            Inner::Wgpu(g) => MatrixInner::Wgpu(WgpuMatrix::upload(g, rows, cols, weights)?),
            Inner::Native(g) => MatrixInner::Native(NativeMatrix::upload(g, rows, cols, weights)?),
        };
        Ok(GpuMatrix { inner })
    }

    /// Uploads `rows × cols` raw elements stored in `path` at `offset`. On NVIDIA with `WEIGHTSWARM_GDS=1` and a
    /// working cuFile stack they go storage-to-device without touching host memory; everywhere else the file is read
    /// into host memory first. Same results either way.
    pub fn upload_file(
        gpu: &Arc<Gpu>,
        rows: usize,
        cols: usize,
        raw: RawKind,
        path: &std::path::Path,
        offset: u64,
    ) -> Result<GpuMatrix> {
        if let Inner::Native(g) = &gpu.inner {
            return Ok(GpuMatrix {
                inner: MatrixInner::Native(NativeMatrix::upload_file(
                    g, rows, cols, raw, path, offset,
                )?),
            });
        }
        use std::io::{Read, Seek, SeekFrom};
        let width = if raw == RawKind::F32 { 4 } else { 2 };
        let n = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(width))
            .ok_or_else(|| Error::Shape("matrix too large".into()))?;
        let mut f = std::fs::File::open(path)
            .map_err(|e| Error::Shape(format!("open {}: {e}", path.display())))?;
        f.seek(SeekFrom::Start(offset))
            .map_err(|e| Error::Shape(e.to_string()))?;
        let mut buf = vec![0u8; n];
        f.read_exact(&mut buf)
            .map_err(|e| Error::Shape(format!("read {}: {e}", path.display())))?;
        match raw {
            RawKind::F32 => {
                let v: Vec<f32> = buf
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                GpuMatrix::upload(gpu, rows, cols, Weights::F32(&v))
            }
            RawKind::F16 | RawKind::Bf16 => {
                let v: Vec<u16> = buf
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect();
                GpuMatrix::upload(
                    gpu,
                    rows,
                    cols,
                    Weights::Half {
                        bits: &v,
                        brain: raw == RawKind::Bf16,
                    },
                )
            }
        }
    }

    pub fn rows(&self) -> usize {
        match &self.inner {
            MatrixInner::Wgpu(m) => m.rows(),
            MatrixInner::Native(m) => m.rows(),
        }
    }

    pub fn cols(&self) -> usize {
        match &self.inner {
            MatrixInner::Wgpu(m) => m.cols(),
            MatrixInner::Native(m) => m.cols(),
        }
    }

    /// Bytes held on the device.
    pub fn resident_bytes(&self) -> usize {
        match &self.inner {
            MatrixInner::Wgpu(m) => m.resident_bytes(),
            MatrixInner::Native(m) => m.resident_bytes(),
        }
    }

    /// `ys[b·rows + r] = Σₖ W[r,k]·xs[b·cols + k]` for each of `batch` inputs.
    pub fn matmul(&self, xs: &[f32], batch: usize, ys: &mut [f32]) -> Result<()> {
        match &self.inner {
            MatrixInner::Wgpu(m) => m.matmul(xs, batch, ys),
            MatrixInner::Native(m) => m.matmul(xs, batch, ys),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_matrix_read_from_a_file_equals_one_uploaded_from_memory() {
        let Ok(gpu) = Gpu::new(true) else { return };
        let (rows, cols) = (6usize, 10usize);
        let w: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.37).sin()).collect();
        let dir = std::env::temp_dir().join(format!("ws_gpu_file_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("w.bin");
        let mut bytes = vec![7u8; 13]; // a non-zero offset
        bytes.extend(w.iter().flat_map(|v| v.to_le_bytes()));
        std::fs::write(&path, &bytes).unwrap();
        let x: Vec<f32> = (0..cols * 2).map(|i| i as f32 * 0.1 - 1.0).collect();
        let (mut a, mut b) = (vec![0.0; rows * 2], vec![0.0; rows * 2]);
        GpuMatrix::upload_file(&gpu, rows, cols, RawKind::F32, &path, 13)
            .unwrap()
            .matmul(&x, 2, &mut a)
            .unwrap();
        GpuMatrix::upload(&gpu, rows, cols, Weights::F32(&w))
            .unwrap()
            .matmul(&x, 2, &mut b)
            .unwrap();
        assert_eq!(a, b);
        // truncated file and bad offsets are errors, not panics
        assert!(GpuMatrix::upload_file(&gpu, rows, cols, RawKind::F32, &path, 100000).is_err());
        assert!(
            GpuMatrix::upload_file(&gpu, rows, cols, RawKind::F32, &dir.join("missing"), 0)
                .is_err()
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn backend_names_parse() {
        assert_eq!("auto".parse(), Ok(BackendChoice::Auto));
        assert_eq!("CUDA".parse(), Ok(BackendChoice::Cuda));
        assert_eq!("hip".parse(), Ok(BackendChoice::Rocm));
        assert_eq!("rocm".parse(), Ok(BackendChoice::Rocm));
        assert_eq!("vulkan".parse(), Ok(BackendChoice::Wgpu));
        assert!("opencl".parse::<BackendChoice>().is_err());
    }

    #[test]
    fn a_missing_native_stack_is_an_error_not_a_crash() {
        // This machine has neither toolkit; on one that does, opening may succeed, which is also fine.
        for f in [Flavor::Cuda, Flavor::Hip] {
            match NativeGpu::open(f) {
                Ok(g) => eprintln!("{f:?} opened: {:?}", g.info()),
                Err(e) => eprintln!("{f:?}: {e}"),
            }
        }
    }

    #[test]
    fn auto_falls_through_to_the_portable_backend() {
        match Gpu::new_with(BackendChoice::Auto, true) {
            Ok(g) => eprintln!("auto chose {:?}", g.info()),
            Err(e) => assert!(std::env::var_os("WEIGHTSWARM_REQUIRE_GPU").is_none(), "{e}"),
        }
    }
}
