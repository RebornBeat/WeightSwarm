# Testing WeightSwarm on real hardware

The GPU, GPUDirect, NUMA/CXL and large-model paths are built and unit-tested on a machine with **no GPU** (the CUDA/HIP kernels are checked on the CPU through a shim; wgpu runs on a software Vulkan device). Their real behaviour — driver symbol signatures, NVRTC/hipRTC acceptance, speed — is **unverified until someone runs them on the hardware**. This page says how, and what to send back.

## 1. Build

```
cargo build --release -p ws-cli
```
Needs Rust 1.88+ (only 1.97 has been used). No CUDA or ROCm SDK is needed to *build*: the drivers are loaded at run time (`libcuda` + NVRTC, or `libamdhip64` + hipRTC; paths can be given with `WEIGHTSWARM_CUDA_LIB`, `WEIGHTSWARM_NVRTC_LIB`, `WEIGHTSWARM_HIP_LIB`, `WEIGHTSWARM_HIPRTC_LIB`).

## 2. One command that collects everything

```
scripts/hardware_report.sh target/release/weightswarm
MODEL=<reference of an imported model> scripts/hardware_report.sh   # also times a real generation on CPU and each GPU backend
```
It writes one text file (machine description, `doctor`, per-backend GPU open + self-test, the ws-gpu and GPU runtime tests, optional model timings). It reads no secrets. **Read it before sending** and send it back unchanged.

## 3. What a result means

| Line in the report | Meaning |
|---|---|
| `--gpu --gpu-backend cuda doctor` opens and prints a device | NVRTC compiled `kernels.cu`, the module loaded, and the on-device self-test (matrix product vs a double-precision CPU result, plus an 8 MiB ring-upload round trip) passed |
| an error naming a driver symbol or NVRTC log | the driver glue or kernel source needs a fix: this is exactly what the report is for |
| `cargo test -p ws-gpu` all passed with `WEIGHTSWARM_REQUIRE_GPU=1` | kernels agree with the CPU reference on your device |
| model `run` timings | tokens/s per backend (CPU vs GPU) |

Optional switches worth trying once the basics pass (each default-off, none measured): `WEIGHTSWARM_GPU_GRAPHS=1` (launch graphs), `WEIGHTSWARM_GDS=1` (cuFile direct reads, CUDA only), `--mem-policy expansion|interleave` (CXL/NUMA placement), `WEIGHTSWARM_GPU_CACHE` (compiled-image cache directory, `off` disables).

## 4. Speculative methods on real checkpoints

These are exact (greedy output equals plain generation) but only their *speed* depends on the checkpoint. Compare passes and tokens/s with and without:

* MiMo-7B-RL (or any checkpoint with `model.mtp_layers.0.*`): `--mtp`
* EAGLE-1: `python scripts/convert_eagle.py pytorch_model.bin out/`, import `out/`, then `--eagle <reference>`
* DFlash: import a `z-lab/*-DFlash-*` checkpoint, then `--dflash <reference>` (target must be the model it was trained for)

`run` prints `speculation: accepted/drafted (tokens per pass)`; send those lines back with the model names.
