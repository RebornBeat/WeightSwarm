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
//! packed four or eight to a word), 2:4-sparse `Q8_0` and two-bit ternary weights. Every other format is dequantized to `f32` by the caller
//! before upload ([`Weights::F32`]), which costs memory but not correctness.
//!
//! The reduction order differs from the CPU's canonical dot, so GPU results agree with the CPU to
//! rounding error, not bit for bit.

/// Batch columns computed per dispatch.
pub const TILE: usize = 4;
pub(crate) const BLOCK: usize = 32;

mod native;
mod wgpu_backend;
mod wgpu_layers;

pub use native::{Act, DevBuf, Flavor, NativeGpu as NativeDevice};
use native::{NativeGpu, NativeMatrix};
pub use wgpu_backend::WgpuGpu as WgpuDevice;
use wgpu_backend::{WgpuGpu, WgpuMatrix};
pub use wgpu_layers::WgpuBuf;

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
    /// Q8_0 rows with at most two weights of every four different from zero, as [`pack_sparse`] stores them.
    Sparse(&'a [u8]),
    /// Weights of -1, 0 and +1 as two-bit codes (the weight plus one), 128 weights in every 32 bytes: byte `i` has weights
    /// `i`, `i + 32`, `i + 64` and `i + 96`, lowest bits first. Rows are padded to whole steps with codes nobody reads. The
    /// product is the plain sum; the caller applies the scale.
    Ternary(&'a [u8]),
}

/// Bytes of 32 weights in the sparse form: f16 scale, 16 signed bytes, and for every four weights a nibble with the
/// positions of its two (low two bits the first, high two the second).
pub(crate) const SPARSE_BLOCK: usize = 22;

/// Q8_0 rows in the sparse form when they have the 2:4 pattern, else `None`: 22 bytes for 32 weights instead of 34, and half
/// the multiplications.
pub fn pack_sparse(q8: &[u8]) -> Option<Vec<u8>> {
    if !q8.len().is_multiple_of(34) {
        return None;
    }
    let mut out = Vec::with_capacity(q8.len() / 34 * SPARSE_BLOCK);
    for blk in q8.chunks_exact(34) {
        let (mut values, mut places) = ([0u8; 16], 0u32);
        for (g, four) in blk[2..].chunks_exact(4).enumerate() {
            let mut at = (0..4).filter(|i| four[*i] != 0);
            let (a, b) = match (at.next(), at.next(), at.next()) {
                (_, _, Some(_)) => return None,
                (Some(a), Some(b), None) => (a, b),
                (Some(a), None, _) => (a, (a + 1) % 4),
                (None, ..) => (0, 1),
            };
            values[2 * g] = four[a];
            values[2 * g + 1] = four[b];
            places |= ((a | b << 2) as u32) << (4 * g);
        }
        out.extend_from_slice(&blk[..2]);
        out.extend_from_slice(&values);
        out.extend_from_slice(&places.to_le_bytes());
    }
    Some(out)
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

    /// The layer operations of a Vulkan, Metal or DX12 device. `None` on the native backends.
    pub fn wgpu(&self) -> Option<&Arc<WgpuDevice>> {
        match &self.inner {
            Inner::Wgpu(g) => Some(g),
            Inner::Native(_) => None,
        }
    }

    /// The device-resident layer operations (norms, rotary embedding, KV store, attention, gated activation, residual) of a
    /// CUDA or ROCm device. `None` on the wgpu backend, whose products still go through [`GpuMatrix::matmul`].
    pub fn native(&self) -> Option<&Arc<NativeDevice>> {
        match &self.inner {
            Inner::Native(g) => Some(g),
            Inner::Wgpu(_) => None,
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

    /// The same product with input and output already on a native device (`x`: `batch × cols`, `y`: `batch × rows`), so a layer's
    /// operations can follow one another without copying through the host. Fails on the wgpu backend.
    pub fn matmul_dev(&self, x: &DevBuf, y: &DevBuf, batch: usize) -> Result<()> {
        match &self.inner {
            MatrixInner::Native(m) => m.matmul_dev(x, y, batch),
            MatrixInner::Wgpu(_) => Err(Error::Device(
                "device-resident products need a CUDA or ROCm device".into(),
            )),
        }
    }

    /// [`Self::matmul_dev`] on a wgpu device.
    pub fn matmul_wgpu(&self, x: &WgpuBuf, y: &WgpuBuf, batch: usize) -> Result<()> {
        match &self.inner {
            MatrixInner::Wgpu(m) => m.matmul_dev(x, y, batch),
            MatrixInner::Native(_) => Err(Error::Device(
                "this matrix is on a CUDA or ROCm device".into(),
            )),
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
