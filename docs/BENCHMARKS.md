# Benchmarks (one machine, read the limits first)

Measured on: 2-core Xeon with AVX2+FMA, 7.8 GiB RAM, **no GPU**, release build, 2 threads, greedy decoding.
Model: `unsloth/gemma-3-270m-it-GGUF` `gemma-3-270m-it-Q8_0.gguf` (SHA-256 `d156a515…9698`, verified against the published hash), 278 MiB.
Numbers are medians or listed runs from a shared cloud VM whose speed varies by ±20% between runs. They say nothing about other CPUs, bigger models or GPUs. One small model only.

## Current numbers: 2026-12-23

`weightswarm matrix`, five interleaved repetitions, fresh process each, Gemma-3-270M-it Q8_0, 2 vCPU Xeon 2.1 GHz (AVX-512 VNNI, AMX), no GPU, llama.cpp
commit fb681a3 built for this CPU. Full report: [`results/matrix-gemma3-270m-q8-cpu-2c-2026-12-23.md`](results/matrix-gemma3-270m-q8-cpu-2c-2026-12-23.md).

| median | llama.cpp alone | llama.cpp on a WeightSwarm mount | WeightSwarm's own engine | own engine against llama.cpp (95% interval) |
|---|---:|---:|---:|---|
| decode, tokens/s | 92.0 | 93.6 | 79.8 | **0.86x** (0.83 to 0.91), slower |
| prefill, tokens/s | 941 | 937 | 899 | **0.93x** (0.88 to 0.98), slower |
| four streams together, tokens/s | 169 | 169 | 164 | no significant difference |
| time to first token, ms | 24 | 22 | 14 | **1.67x** (1.51 to 1.85), faster |
| second request with the same beginning, ms | 35 | 33 | 20 | **1.59x** (1.38 to 1.75), faster |
| cold start to first token, s | 0.74 | 1.04 | 0.52 | **1.45x** (1.38 to 1.55), faster |
| peak memory, MB | 797 | 797 | 714 | 1.13x less |

Greedy text was identical. Supplying llama.cpp through WeightSwarm costs start-up time (0.3-0.4 s here) and nothing afterwards. The own engine was at
0.68x decode and 0.27x prefill the day before; the packed kernels and attention over all threads made the difference. One small model on
one virtual machine: other models, CPUs and any GPU may look different.

## Smaller measurements of the same day

| What | Result |
|---|---|
| Packed int8 kernels against the unpacked ones, one thread | 1.5-6.6x |
| AVX2 decoders for IQ1, IQ2, IQ3 against scalar, kernel alone | 3-10x |
| Workgroup: 2069-token prompt whose beginning another server on the same machine had finished | 0.42 s against 3.36 s |
| `--ffn-drop` on Gemma 3 270M | no time saved, output changed |
| io_uring against ordinary reads, virtual disk | 1.5-1.9 against 2.4-3.0 GB/s: slower, so off by default |
| LLaVA (0.5B, SigLIP 384), one picture and 34 tokens, two threads | 27 s with Q8_0, 39 s as stored; most of it looking at the picture |

### Which erasure codes survive (simulation, not a network)

`weightswarm simulate`, 20,000 peers, 500 objects of 64 MiB, 30 days, with 30% of all peers leaving at once on day 15 (the command's
default, a deliberately hard case):

| code (needed / made) | overhead | readable, peers online 62% of the time | readable, peers online 94% of the time |
|---|---:|---:|---:|
| 150 / 300 (README tier A) | 2.0x | 99.85% | 99.98% |
| 150 / 225 (tier B) | 1.5x | 66% | 99.85% |
| 100 / 120 (tier C) | 1.2x | never | 99.39% |
| 150 / 375 | 2.5x | 100% | |
| 40 / 120 | 3.0x | 100% | |

README's tiers B and C assume servers, not home computers. The last two rows repaired at a 50 % margin.

## History: 2026-12-22

The sections below were measured before the packed kernels and are kept for comparison.

### Matched comparison with llama.cpp (`scripts/bench_vs_llamacpp.py`, 5 alternating runs)

Latest run (after the direct-from-storage int8 kernel, two-row tiling, input tiling, AVX512-VNNI where present, and int8 activations on by default for `run`/`chat`/`serve`):

| | decode tok/s (64 new, 6-token prompt) | prefill tok/s (506-token prompt) |
|---|---|---|
| WeightSwarm `--float-act` (old default) | 11.1 | 61.8 |
| WeightSwarm default (int8 activations) | 18.8 | 80.1 |
| llama.cpp (llama-cpp-python) | 23.8 | 201.3 |
| ratio ours / llama.cpp | float **0.47**, default **0.79** | float **0.31**, default **0.40** |

Greedy text is identical to llama.cpp's in both of our modes. **We are still slower than llama.cpp**: the history of the same comparison on this VM was decode 0.53 → 0.59 → 0.74 → 0.79 and prefill 0.33 → 0.35 → 0.33 → 0.40 (the VM's speed varies ±20% between runs, so treat gaps under ~0.1 as noise).

Why, measured rather than guessed:
- **Decode is memory-bandwidth-bound on this model.** Gemma-3-270m has a 262k×640 tied output head (~168 MB of the 278 MB file). One thread of this VM reads memory at ~6.7 GB/s (C microbenchmark), so ~25 tok/s on the same Q8_0 file is the ceiling for *anyone*; llama.cpp sits at it. The old float path decoded each row to f32 first and reached only ~3 GB/s/thread (compute-bound). The int8 kernel now reads stored blocks directly (5–6 GB/s/thread single-thread microbenchmark, `crates/ws-quant/examples/matvec_bench.rs`). On the same file decode can at best tie; winning needs fewer bytes or fewer passes (speculation: n-gram speculative measured ~1.8× on a repetitive prompt; lower-bit quantization).
- **Prefill is compute-bound and is where the gap is.** The int8 matmul kernel itself now runs 20–38 GFLOP/s per thread at prefill shapes (microbenchmark; llama.cpp's whole-model prefill implies roughly 20 per thread), so the kernel is no longer the main gap. Sampled stacks of a single-thread prefill show about half the time in the kernel and the rest spread over per-matrix activation quantization (repeated for q/k/v and gate/up, and once per thread), libm `tanhf` in the GELU, scalar elementwise loops and allocation. Not yet done: share one quantization of each activation across the matrices that consume it and across threads; vectorize GELU/RMSNorm/RoPE bit-exactly; flash-style attention tiling.

### KV cache formats (decode, 64 max new tokens; the model stopped after ~28; three runs each, tok/s)

| `--kv` | runs | note |
|---|---|---|
| f32 | 14.7, 13.5, 13.3 | baseline |
| tiled | 12.1, 11.4, 11.3 | bit-identical results; faster only on long contexts (earlier micro-measure: keys 1.15× at 1024 ctx, 1.02× at 4096, head size 64) |
| q8_0 | 12.0, 12.7, 12.5 | 4× smaller KV |
| q4_0 | 13.5, 15.4, 12.0 | 8× smaller KV, lossy (KV error 0.22 of logit spread on a tiny random model) |
| fp8 (E4M3) | 11.4, 10.7, 10.5 | 4× smaller KV |
| fp8_e5m2 | 10.1, 10.7, 10.6 | 4× smaller KV |

KV formats are for memory, not speed: on this short context the compressed formats cost a little throughput.

### Speculation on a repetitive prompt (64 new tokens)

| mode | tok/s runs | model passes |
|---|---|---|
| plain | 14.1, 12.6, 11.7 | 65 |
| n-gram speculative (`--speculative 4`) | 24.9, 21.7, 22.9 | 16 |
| lookahead default (`--lookahead`) | 14.0, 14.1, 14.0 | 23 |
| lookahead 4,4,4 | 13.6, 15.3, 13.7 | 21 |

Output is identical to plain decoding in all of them. n-gram drafting gave ~1.8× on text that repeats; lookahead cut passes 3× but each tree-attention pass costs more, so there was no wall-clock gain on this CPU and model. On non-repetitive text neither is expected to help.

### Not measured here

* MTP (`--mtp`), EAGLE-1 (`--eagle`), DFlash (`--dflash`): need real checkpoints (MiMo, an EAGLE head with its base, a DFlash drafter with its target). Tested for exactness on tiny random models only; no speed number exists.
* Medusa heads: earlier measurement on a tiny random model only (held-out top-1 12%→18%, 504 passes vs 600 plain).
* GPU: the only device here is software Vulkan (lavapipe), 0.3 tok/s vs 11.9 tok/s on the CPU for Gemma-3-270m Q8_0 — meaningless for real GPUs. CUDA/ROCm: never run.
* `dot_batch` micro-benchmark (2000×4096 rows, bit-identical to per-column `dot`): batch 1 1.00×, 2 1.07×, 3 1.12×, 4 1.03×, 8 1.03×, 16 0.99×.
* Connection pool gain, multi-node swarm throughput, large-model streaming: no network emulation or real large model here.

### Update 2026-12-22

The llama.cpp-only comparison above is superseded by the engine matrix (`weightswarm matrix`, see `docs/TESTING_GUIDE.md`).
Current reference numbers (Gemma-3-270M Q8_0, 2 vCPU, AVX512-VNNI, no GPU; five-repetition matrix in `docs/results/matrix-gemma3-270m-q8-cpu-2c-5reps.md`), WeightSwarm native (default) / llama.cpp standalone: decode 61 / 80-87 tok/s, prefill 238 / 869 tok/s, 4 concurrent streams 99 / 169 tok/s aggregate, cold start (process start to first token) 0.34 s / 0.85 s, peak RSS 442 / 797 MB. llama.cpp loading the model through WeightSwarm's
export or FUSE mount is indistinguishable from standalone within noise (3 repetitions: a smoke run, not a verdict). See
`docs/results/` for the raw reports.
