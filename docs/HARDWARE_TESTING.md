# Testing WeightSwarm on real hardware

> Start with [`TESTING_GUIDE.md`](TESTING_GUIDE.md): `scripts/tester.sh` runs the engine matrix *and* this hardware report, redacts both and packs one archive. This page explains the hardware report on its own and the optional GPU switches.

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

Whole layers on the device: add `--gpu-resident` to `--gpu` (CUDA, ROCm, and wgpu for Vulkan, Metal and DX12) and compare text and speed with
the same command without it. On wgpu this ran only on a software device.

Optional switches worth trying once the basics pass (each default-off, none measured): `WEIGHTSWARM_GPU_GRAPHS=1` (launch graphs), `WEIGHTSWARM_GDS=1` (cuFile direct reads, CUDA only), `--mem-policy expansion|interleave` (CXL/NUMA placement), `WEIGHTSWARM_GPU_CACHE` (compiled-image cache directory, `off` disables).

## 4. Speculative methods on real checkpoints

These are exact (greedy output equals plain generation) but only their *speed* depends on the checkpoint. Compare passes and tokens/s with and without:

* MiMo-7B-RL (or any checkpoint with `model.mtp_layers.0.*`): `--mtp`
* EAGLE-1: `python scripts/convert_eagle.py pytorch_model.bin out/`, import `out/`, then `--eagle <reference>`
* DFlash: import a `z-lab/*-DFlash-*` checkpoint, then `--dflash <reference>` (target must be the model it was trained for)

`run` prints `speculation: accepted/drafted (tokens per pass)`; send those lines back with the model names.

## 4a. Built without the hardware, waiting for a first run

| What | How | What to send |
|---|---|---|
| Pruned matrices in their own form on the device | `quantize M --format q8_0 --prune-2-4 --out p.gguf --name p`, then `--gpu run p@… --prompt …` with and without `--gpu` | text and tok/s of both |
| Ternary weights on the device | `--gpu run` with `microsoft/bitnet-b1.58-2B-4T` | text and tok/s with and without `--gpu` (the products are whole numbers, so the text must be identical) |
| Kernels kept between starts (Vulkan, CUDA, ROCm) | the same `run` twice; `ls -la ~/.cache/weightswarm/gpu` | time to the first token of both, the listing |
| Threads by energy | `run M --prompt … --tune-threads energy` where `/sys/class/powercap/*/energy_uj` is readable | the `threads` line, and joules per token against `--tune-threads speed` |
| Temperature limit | a long `run` with `-v --max-temperature 70` on a machine that gets that hot | the log lines about threads, tok/s with and without |

## 5. CPU kernels

Q8_0 and Q4_0 weights are rearranged at load for the widest kernel the CPU has: AMX, AVX-512 VNNI or AVX2. All give the same bits as each
other. To compare them, set `WEIGHTSWARM_NO_AMX=1`, then also `WEIGHTSWARM_NO_AVX512=1`; `--prepack never` uses the older kernels that read the stored
layout (slightly different rounding). `cargo run --release -p ws-quant --example packed_bench` times each alone. Zen 4/5, Sapphire Rapids and
later, and plain AVX2 desktops are all useful.

`WEIGHTSWARM_URING=1` reads the store through io_uring. It was slower than ordinary reads on the one virtual disk tried; on a fast NVMe
drive with a real queue it may not be: `cargo run --release -p ws-store --example read_bench -- FILE`.

`WEIGHTSWARM_AVX512=1` switches the older kernels (`--prepack never`) to 512 bits (two and four weight rows per register). They are tested bit-for-bit
against the 256-bit ones and were **6-10% slower** on the one virtualised Xeon they were measured on, so they are off by default. If you have AVX-512 VNNI
hardware (Sapphire Rapids, Zen 4/5 bare metal), please run `scripts/tester.sh --gguf MODEL` once normally and once with `WEIGHTSWARM_AVX512=1` and send both archives.
