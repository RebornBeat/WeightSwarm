# WeightSwarm — Rust implementation guide

This is the working implementation of the design in `docs/DESIGN.md` (system; "README §x" means it),
`inference/` (inference layer), `WeightSwarm_Full_Optimization_Review.md`
(acceleration research) and `Roadmap.md` (build order). It is a Cargo
workspace; everything below builds with `cargo build --release` and is
covered by `cargo test --workspace` and `cargo clippy --workspace
--all-targets -- -D warnings`.

Companion docs: `CHECKLIST.md` (ledger of findings, verified results and remaining work) and `MASTER_PROMPT.md` (standing instructions to continue the project with any model).

## Crates

| Crate | Responsibility |
|---|---|
| `ws-core` | Content ids (BLAKE3), frozen-format content-defined chunker, manifests (deterministic, validated, path-safe), Ed25519 signing, safetensors + GGUF parsers, importer that cuts chunks on tensor boundaries |
| `ws-store` | Crash-safe on-disk object store (L3), zero-copy link index over the user's own files, RAM LRU (L2), `ObjectSource` abstraction, GC with pin-protected eviction, **web seeds** (HTTPS range sources with token isolation across redirects) |
| `ws-provider` | The weight provider: verified, single-flight, priority-laned (inference › prefetch › background › seeding) tensor streaming with deadlines, cancellation, residency states, prefetch, verify and exact export |
| `ws-mount` | Read-only FUSE view of a stored model (`weightswarm mount <ref> <dir>`): unmodified engines read verified bytes on demand; sequential-read readahead on the prefetch lane; also an inode-tree API usable without FUSE |
| `ws-bench` | The engine-comparison harness behind `weightswarm matrix`: streaming OpenAI-API client (TTFT, inter-token latency, usage), process-group management and /proc sampling, engine presets, provisioning (direct / export / mount), workloads, interleaved paired analysis, redaction, report writer |
| `ws-ffi` | C ABI (`include/weightswarm.h`) for llama.cpp-style runtimes; tested with real C compiled against the header |
| `ws-erasure` | Reed-Solomon over GF(2^16) with Merkle-committed, self-verifying fragments (so a bad fragment is rejected *before* it can poison a decode) |
| `ws-net` | QUIC transport with Ed25519 node identity (mutual TLS, `NodeId = H(pubkey)`), postcard wire protocol, peer scoring, Kademlia DHT with authenticated provider records and disjoint-path lookups |
| `ws-swarm` | Signed erasure plans, fragment store, capped weighted rendezvous placement, reciprocity ledger + invite-tree credentials + upload shaping, serving, hedged multi-peer fetch, fragment reconstruction, LAN beacons, NAT-punch relay, storage-proof challenges, repair, demand-driven hot-chunk replication, population telemetry over the swarm, routing-table persistence across restarts, curation governance (value score, tiers with hysteresis, signed lists) |
| `ws-telemetry` | Bootstrap statistics and paired comparisons with a practical-significance margin, profile registry, k-anonymous poisoning-resistant population aggregation, expert histograms |
| `ws-quant` | opt-in CPU W8A8/W4A8 int8 activation path (`int8`, `--int8-act`; AVX2 bit-identical to the portable definition), ggml-layout block quantizers (Q8_0/Q5_1/Q5_0/Q4_1/Q4_0), importance-weighted scale search, fused dequant-matvec kernels, exact DP mixed-precision allocation, fetch-vs-derive planner, K-quant (Q2_K–Q8_K) and IQ1/IQ2/IQ3/IQ4 readers, bounded fetch→quantize pipeline, Q4x4 prepacked layout, 2:4 sparsity, low-rank deltas, ternary kernels, GGUF writer, quantization tournament |
| `ws-moe` | ExpertPack (aligned blocks, `O_DIRECT` with fallback, per-block digests), GDSF expert cache, online route predictors with calibration, confidence-aware prefetch controller, route census, nested-precision experts, hidden-state route learner, domain-conditioned tables, refinement-cache admission, expert merge/prune analysis, policy simulator |
| `ws-spec` | Exact speculative-sampling verification (distribution-preservation tested), n-gram and model drafters, method portfolio selection, adaptive draft length |
| `ws-kv` | Local prefix/KV cache bridge: scoped chained block hashes, tiered cache with leaf-safe eviction and demotion; per-layer KV quantization planned against attention-score error |
| `ws-workflow` | Exact resident-set solver, staged model-handover state machine, workflow prediction and pre-warm economics, adapter management, serving scheduler (chunked prefill, SLO-aware admission) with a simulator |
| `ws-infer` | The Execution Planner: hardware probing, roofline model, objective profiles, explainable plans, measured-profile override; NUMA/PCIe topology, RAPL energy metering, exact multi-GPU partitioning, model cascades |
| `ws-foundry` | Model Execution Blueprints, the 120-lever registry and interaction graph, autotuning tournament with correctness gates, signed Execution Capsules and registry |
| `ws-runtime` | CPU inference engine for Llama-family decoders: provider-backed loader (HF and ggml naming, quantize-on-load), forward pass with GQA/RoPE, weights served in place from the user's own model files through a verified read-only mapping (`WEIGHTSWARM_NO_MMAP=1` disables), KV cache (f32, Q8_0 or Q4_0; paged in 64-position blocks shared copy-on-write between forks and prefix reuses) with rollback, sampler, byte-level BPE tokenizer, exact speculative decoding, lookahead decoding over token trees (`--lookahead W,N,G`, default `0,4,2`: pooled n-gram continuations; W > 0 adds a Jacobi chain; output identical to plain decoding at any temperature; 1.12× on repetitive text on the 2-core test CPU, see CHECKLIST A8), continuous-batching engine (one weight pass serves every active request; bounded prefill slices; prefix-cache reuse), Gemma 1/2/3 and Llama/Mistral architectures, GGUF self-describing configs and tokenizers, Qwen 2/3, Phi-3 (fused projections, LongRoPE, partial rotary) and Muse Glimmer decoders, **mixture-of-experts** (Qwen2/3-MoE, Mixtral, Granite-MoE, ggml stacked experts; experts streamed through a GDSF cache with learned read-ahead), IQ4_NL/IQ4_XS and K-quant readers, layer streaming for models larger than memory (budgeted LRU with read-ahead; batching shares each layer fetch across requests), JSON-constrained decoding (`response_format: json_object`), self-speculative early-exit drafting (`ModelLm::early_exit`), hidden-state access (`Model::forward_hidden`), a persistent matmul thread pool, OpenAI-compatible HTTP server with streaming. Verified against an independent naive reference implementation |
| `ws-gpu` | wgpu (Vulkan/Metal/DX12) matrix products: resident weights, WGSL kernels for F32, F16/BF16, Q8_0 and Q4_0, row-part splitting for large matrices. Verified on a software Vulkan device only |
| `ws-cli` | The `weightswarm` binary |

## Using it

```sh
# models
weightswarm import ./Llama-3-8B --name llama3 --revision f16        # zero-copy, served from your files
weightswarm import ./model --name m --copy                           # copy into the store (pinned)
weightswarm quantize llama3@f16 --format q4_0 --out llama3-q4.gguf   # real GGUF, recorded as a Variant
weightswarm quantize llama3@f16 --budget 5GiB --out mixed.gguf       # optimal per-tensor mix within a size
weightswarm list | show | verify | export | tensor | bench | gc

# swarm
weightswarm node --listen 0.0.0.0:7447 --seed <id>@host:7447 --lan   # serve and help other peers
weightswarm pull <manifest-root> --seed <id>@host:7447               # fetch a model from peers
weightswarm publish llama3@f16 --seed … --k 4 --n 8 --sign key       # erasure-code and diffuse

# models behind HTTPS (no local copy needed; every chunk is hash-verified)
weightswarm import-hf Qwen/Qwen2.5-0.5B   # network first, then Hugging Face; hashes compared; token from $HF_TOKEN
weightswarm import-url weights=https://host/model.gguf config.json=https://host/config.json --name m
#   add --copy to keep chunks on disk; without it only the manifest is stored (disks too small for the model)

# guides: docs/USER_GUIDE.md, docs/OPERATOR_GUIDE.md

# check this machine and store
weightswarm doctor

# run models (CPU)  — add --merge-adapter with --adapter to fold a LoRA into the weights at load
weightswarm run <ref> [--ctx 4096] [--stream-budget 4GiB --expert-budget 2GiB] --prompt "..." [--quantize q8_0] [--kv f32|q8_0|q4_0] [--speculative 4]
weightswarm run/chat/serve/check <ref> --adapter <lora-ref>                # apply a stored LoRA adapter
weightswarm chat <ref> [--system "..."]                            # interactive, keeps its cache between turns
weightswarm serve <ref> --addr 127.0.0.1:8080 [--api-key K]   # OpenAI-compatible API
# models larger than RAM: stream layers on demand with read-ahead
weightswarm run <ref> --prompt "..." --stream-budget 4GiB --prefetch 2

# acceleration
weightswarm probe                                                     # what this machine can do
weightswarm plan llama3@f16 --profile interactive                     # which variant/backend/placement, and why
weightswarm expertpack build mixtral@f16 --out m.expertpack           # aligned per-expert blocks
weightswarm foundry analyze mixtral@f16                               # execution blueprint
weightswarm foundry tune llama3@f16 --publish-with key                # keep only measured, significant wins
weightswarm levers --filter planned                                   # the 120-lever coverage report
weightswarm capsule sign|publish|select|revoke|list|show
```

## Design rules the code enforces

* **Every byte is verified before use** (chunk hash, fragment Merkle proof,
  manifest root, signature) and sources are never trusted.
* **Inference stays local.** Nothing here sends prompts, KV state or
  activations to peers; the KV bridge is private and scope-salted.
* **Measured beats predicted.** The planner's roofline numbers are priors;
  profile data replaces them. Benchmarks report paired, interleaved runs
  with bootstrap intervals and a practical-significance margin.
* **Honest bookkeeping.** `weightswarm levers` states, per lever, whether it
  is implemented, partial, planned or out of scope — and where.

## What is and is not built

Built and tested end to end: content-addressed distribution with local,
LAN and WAN sources; erasure-coded diffusion, reconstruction and repair;
reciprocity gating, Bloom availability summaries, locality-aware peer ranking; quantization to real GGUF files; mixed-precision
allocation; expert packs; planner, workflow, KV, speculation and foundry
logic; signed capsules.

**Speed.** Matrix kernels end in one canonical dot product (AVX2+FMA when the
CPU has it, a portable equivalent otherwise; set `WEIGHTSWARM_NO_SIMD=1` to
force the portable path) fed by row decoders. On the development machine
(i5-7200U, one thread) a 4096×4096 matvec went from 20 ms to about 6.5 ms for
Q8_0 and from 31 ms to about 5 ms for Q4_0 (`cargo test --release -p ws-quant
--lib bench_matvec -- --ignored --nocapture`). Every K-quant (Q2_K–Q6_K) and IQ4_NL / IQ4_XS, plus Q4_1 and Q5_x, have AVX2 row decoders (bit-identical to the scalar ones, tested on random blocks); `weightswarm --gpu` offloads matrix products to a wgpu device (see CHECKLIST B for what is and is not verified: only a software Vulkan device has been available).

**Verified against Hugging Face transformers on real checkpoints** (float32
reference, `scripts/verify_model.py`; next-token logits, a 12-token greedy
continuation and token ids on 17 awkward texts including emoji, CJK, code and
control characters). Each model was downloaded, its SHA-256 checked against the
hub, tested, and deleted before the next:

| Model | Family features exercised | Logit difference | Greedy | Tokens |
|---|---|---|---|---|
| Gemma 3 270M (`unsloth/gemma-3-270m`) | (1+w) norms, post-norms, QK-norm, sliding/global layers, two RoPE bases, GeGLU, SentencePiece tokenizer.json; also a prompt longer than the window | 2e-5 | identical | 17/17 |
| Llama 3.2 1B (`unsloth/Llama-3.2-1B`) | GQA, tied embeddings, Llama 3 RoPE scaling, regex pre-tokenizer, BOS from the post-processor | 1e-5 | identical | 17/17 |
| Qwen 2.5 0.5B (`unsloth/Qwen2.5-0.5B`) | QKV biases, tied embeddings | 1e-5 | identical | 17/17 |
| Qwen 3 0.6B Base (`Qwen/Qwen3-0.6B-Base`) | QK-norm, explicit head size | 1e-5 | identical | 17/17 |

Quantized runs of the same files (Q8_0 re-quantize-on-load: logit difference
0.14, same top-1 and greedy text; Q4_0: top-1 unchanged, 1.6 on the worst of
the top ten) and layer streaming give the same text as the resident run.

The Muse Glimmer 1.5 text decoder is implemented from the public transformers
source and checked against a faithful torch port of those classes on a random
tiny model (`scripts/glimmer_reference.py`, difference < 1e-5). The real 30B
checkpoint has not been run: it needs ~16 GB for the Q4_K GGUF and several
minutes per token on this machine's CPU (see "What it takes to run Glimmer").

**Verified with tiny random checkpoints** (`scripts/verify_tiny.py`, a few MB each, compared with
transformers): Mistral, Gemma 2, Gemma 3, Phi-3 (fused projections + LongRoPE), Qwen3-MoE, Qwen2-MoE
(shared expert), Granite-MoE (fused experts), GPT-NeoX (grouped fused QKV, two-norm parallel residual, partial rotary; also real `EleutherAI/pythia-70m`). GGUF Q4_0/Q4_1/Q8_0/F16/Q2_K–Q6_K/IQ4_NL/IQ4_XS were each checked on a real Gemma-3-270m file. See `CHECKLIST.md` §1.

**Still unverified against reference outputs:** real checkpoints of Mistral and Gemma 2, GGUF files of
architectures other than Gemma 3, IQ1_S/IQ1_M on a real model file (their decoders match an independent reference on random blocks), and tokenizers other than those in the table.

**Closing the verification gap on a real checkpoint** (needs the model files and
Python with `transformers`; run once per architecture family):

```python
import json, torch
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained("PATH_OR_ID", torch_dtype=torch.float32)
ids = torch.tensor([[2, 651, 6037, 576]])          # any fixed token ids
top = m(ids).logits[0, -1].topk(10)
json.dump({"top": [[int(i), float(v)] for v, i in zip(top.values, top.indices)]}, open("expected.json", "w"))
```

```
weightswarm import PATH --name model --revision r1
weightswarm check model --tokens 2,651,6037,576 --expect expected.json --tolerance 0.05
```

`check` fails if the top-1 token differs or any listed logit is off by more than
the tolerance (use a looser one for bf16/quantized files).

**Not built, or built and not proven:** `CHECKLIST.md` §0.8 (end) is the current list. In short: no GPU number exists, since CUDA and ROCm code
has never met a driver and wgpu ran only on a software device; the swarm was tested with tens of nodes on one machine; latent attention,
encoders and most hybrids (all but Falcon-H1) were compared with transformers on tiny random models only.

## Added on 2026-12-23

| What | Where |
|---|---|
| Packed CPU kernels (AVX2, AVX-512 VNNI, AMX; `--prepack`), vectorised softmax and activations | `ws-quant::{prepack, vmath}` |
| Several models, adapters, cascades in one server | `ws-runtime::fleet` |
| Context bridge: memory, disk, workgroup | `ws-kv::cache`, `ws-runtime::{batch, spill, workgroup}` |
| Per-layer KV formats (`--kv plan:SIZE`) | `ws-kv::quant`, `ws-runtime::kv` |
| Encoders and embeddings | `ws-runtime::{encoder, wordpiece}`, `embed`, `/v1/embeddings` |
| DeepSeek latent attention, YaRN | `ws-runtime::model` (`Mla`, `Latent`) |
| Sparse attention that picks its positions (DeepSeek V3.2, GLM-5) | `config::SparseIndex`, `model::{Indexer, choose}`; index keys in extra cache layers (`KvCache::index_layer`) |
| Layers that run several times (GLM-5.4) | `config::LoopBlock`, `Config::{slots, slot}`, `model::enter_round`, two cache banks in `Attend::head` |
| 8-bit float checkpoints with block scales (GLM, DeepSeek) | `loader::{read_fp8, decode_fp8}` |
| Huge published checkpoints by byte range | `cargo run --release -p ws-runtime --example from_hub` |
| QUIC over several paths, hole punching, peers left alone after failures | `ws-net::node` (`add_paths`, `watch_paths`, `punch`, `reached`), library `noq` |
| Lookups that do not wait for the dead; provider lists that cannot be closed | `ws-net::dht` (`lookup_path`, `ProviderStore`) |
| Network and swarm laboratories | `scripts/net_lab.py`, `ws-net` example `lab`, `ws-swarm` example `swarm_lab`, `tests/scale.rs` |
| Sixteen more families | `config::from_hf_json`; `scripts/verify_families.py`, `scripts/verify_glm.py` |
| Hybrids: Granite 4, Bamba, Falcon-H1, Jamba | `ws-runtime::mamba` (`HybridConfig`, `HybridBlock`), `loader::load_hybrid` |
| BitNet | `ws-quant::ternary::BitMatrix`, `config::BitWeights`, `Matrix::Bits` |
| Speech (Whisper) | `ws-runtime::speech`, `transcribe` |
| Merged and dropped experts | `quantize --merge-experts`, `ws-cli::merge_cmd`, `config::Moe::alias` |
| Declared workflows | `ws-workflow::graph`, `serve --workflow` |
| Chats that outgrow the window | `ws-runtime::compact`, `serve --compact-context` |
| Threads per kind of pass, temperature limit | `ws-runtime::pace`, `ws-infer::thermal` |
| 2:4-sparse and ternary device kernels | `ws_gpu::{Weights::Sparse, Weights::Ternary, pack_sparse}` |
| Pictures | `ws-runtime::vision` |
| GGUF text-splitting rules | `ws-runtime::presplit` |
| Nested experts | `quantize --refine`, `ws-runtime::loader::REFINE` |
| Expert use shared through the swarm | `ws-telemetry::aggregate::UsageBook` |
| Swarm simulator | `ws-swarm::sim`, `simulate` |
| Session calls | `ws-ffi::session`, `integrations/python` |

Invariants these rest on: batched, single and chunked decoding give the same bits, also with speculation inside the batch; context blocks are named by
everything that decides their numbers; the rows of a picture have token numbers of their own (from 2³¹) that are never used twice in a process and
never leave it.

## Observability and int8 notes (latest)

- `ws-core::metrics`: lock-free `Histogram` (Prometheus text and JSON summary) and `process_stats()` (page faults, RSS from /proc).
- `ws-runtime` serving: queue/TTFT/TPOT/end-to-end histograms and an in-flight gauge on `/metrics` and `/metrics/prometheus`.
- `ws-swarm`: `FetchStats` (lookups, fetches, failures, hedged/wasted requests, integrity failures, reconstruction time) shared by `SwarmSource` and rendered with the swarm metrics.
- CLI logging: `--log-format text|json`, `--log-file PATH` (append, mode 0600).
- `--int8-act`: activations quantised per 32-block; verified within a bounded error of the float path, not bit-equal to it. Measured on one model only; see CHECKLIST B2.
- FP8 KV cache (`--kv fp8` = E4M3, `--kv fp8_e5m2`): `ws-quant::fp8`, one byte per value plus an f32 scale per row, encoder byte-identical to PyTorch float8 on 100k values (`scripts/fp8_reference.py` + `crates/ws-quant/tests/fp8_ref.rs`). On the tiny random model E4M3 logit error is 0.10 of the spread vs 0.017 for Q8_0 and 0.22 for Q4_0, so on CPU Q8_0 is the more accurate choice at the same size; FP8 needs no `head_dim % 32` and is what FP8 hardware reads natively.
- Connection pool (`NodeConfig::connections_per_peer`), mid-session precision swap (`ws-runtime::precision`), Medusa-style heads (`ws-runtime::medusa`, `train-heads`, `--medusa`), tiled keys (`--kv tiled`, `ws-quant::simd::tile_scores8`; bench: `cargo test --release -p ws-runtime --test tiled_bench -- --ignored --nocapture`, `cargo run --release -p ws-quant --example tilekv_bench`).
- Phi `qk_layernorm` (one LayerNorm weight+bias shared by all heads, before RoPE) verified against transformers on tiny Phi checkpoints (with/without it, partial rotary, GQA).

## GPU backends (ws-gpu)

`Gpu::new_with(BackendChoice, allow_software)` opens one of three backends behind the same `GpuMatrix` API: `native` CUDA, `native` ROCm/HIP, or wgpu. The native pair share `src/native/kernels.cu` and one driver-API implementation (`src/native/mod.rs`) whose symbol table differs by vendor; libraries load with `libloading` at open time, kernels compile with NVRTC/hipRTC for the installed device, and an on-device self-test gates acceptance. `tests/host_kernels.cpp` compiles the kernel source for the CPU with a CUDA-emulation shim and checks all five kernels; `tests/host_kernels.rs` drives it (skips only if g++ is missing, fails under `WEIGHTSWARM_REQUIRE_GPU`). CLI: `--gpu --gpu-backend auto|cuda|rocm|wgpu`.

Native-GPU extras: `src/native/cache.rs` (compiled image cache), `src/native/ring.rs` (pinned upload ring, driver-independent scheduler), launch graphs in `native/mod.rs` (`WEIGHTSWARM_GPU_GRAPHS=1`).

`ws-core::memtier` (NUMA/CXL detection and `--mem-policy`), `ws-gpu::native::gds` (cuFile direct reads, `GpuMatrix::upload_file`).

## Mamba / Mamba-2

`ws-runtime::mamba` (`MambaConfig`, `MambaModel`, `MambaState`, `generate`), loader `load_mamba`/`is_mamba`; `weightswarm run|check` detect `backbone.layers.0.mixer.in_proj.weight` and take this path. `scripts/verify_mamba.py` reproduces the transformers comparison.

## MTP drafting (lever 91)

`ws-runtime::mtp` (`MtpHead`, `MtpState`), `Model::{embed_token, forward_from_embeddings}`, `loader::{has_mtp, load_mtp, load_layer_at}`, `Engine::generate_mtp[_streaming]`, CLI `--mtp` / `--mtp-gamma`. The head (MiMo layout `model.mtp_layers.0.*`: token/hidden/final norms, `input_proj` `[dim, 2·dim]`, one decoder layer) maps `(h_{p-1}, x_p)` to a hidden state the main output head turns into logits for the next token; drafts chain on the head's own output and are verified by the main model, so greedy output equals plain generation. `mimo` is accepted as a `model_type` (Qwen2-like with qkv biases). The head's pairs are fed through the main model's final-normed hiddens, so prompt prefix reuse is disabled for MTP requests.

## dot_batch

`ws_quant::simd::dot_batch` computes one weight row against several activation columns (3/2/1-column blocking), bit-identical to per-column `dot`; used by Q-format, K-quant and float matmul rows. Measured micro-benchmark (2000×4096, release): batch 1 1.00×, 2 1.07×, 3 1.12×, 4 1.03×, 8 1.03×, 16 0.99× — a small gain, not the llama.cpp gap.

## EAGLE-1 heads (lever 2)

`MtpHead::eagle`, `loader::{has_eagle, load_eagle}`, `--eagle REF`, `scripts/convert_eagle.py`. Layout confirmed against the real `yuhuili/EAGLE-Vicuna-7B-v1.3` pickle (weights_only load): `fc.weight [dim,2·dim]`, `fc.bias`, `layers.0.{self_attn.*,mlp.*,post_attention_layernorm}` (no input norm), `embed_tokens` (dropped; the main model's own embedding and output head are used). Input is `[embed(x_p) ; h_{p-1}]`, the layer output goes to the main output head without a final norm (`Model::{skip_first_attn_norm, raw_output}`). Reuses the MTP draft/verify path, so greedy output equals plain generation.

## DFlash drafting (lever 92)

`ws-runtime::dflash` (`DFlashDraft`, `DFlashConfig`, `DFlashState`), `Model::forward_features` (residual stream after chosen layers), `loader::{has_dflash, load_dflash}`, `Engine::generate_dflash[_streaming]`, `--dflash REF`, `scripts/verify_dflash.py` + `tests/dflash_reference.rs`. Algorithm taken from reading the published `z-lab/Qwen3-4B-DFlash-b16` source (`modeling_dflash.py`, `spec_generate`) and its tensor header: features of `target_layer_ids` → `fc` → `hidden_norm` form the context; the noise block is `[pending, mask × (block−1)]` embedded with the target's embedding; keys/values of context (via each layer's own `k_proj`/`v_proj`) and block attend without a causal mask; q/k norms and rotary at true positions; context K/V persist between rounds, block K/V are dropped; output norm then the target's head; verification as in speculative decoding. The published file was read as text only and never executed (auto mode refused to run downloaded code); correctness is checked against a re-implementation in `scripts/verify_dflash.py` (4 rounds, forced acceptance so multi-row context is exercised) and two injected bugs (wrong activation, shifted positions) were caught.

## Benchmarks and hardware testing

`docs/BENCHMARKS.md` (measured numbers and their limits), `docs/HARDWARE_TESTING.md` + `scripts/hardware_report.sh` (one-file log-return report), `.github/workflows/{ci,release}.yml` (never run here).

## Int8 matmul kernels (2026-12-22)

`ws-quant::int8`: `quantize_acts` (per-32 block symmetric int8 with f32 scale) then `dot_portable` (definition) ≡ `avx2::{dot_n,dot_2xn}` ≡ `vnni::{dot_n,dot_2xn}` bit for bit (macro `int8_kernels!` generates both from one body; only the integer block sum differs: maddubs+madd vs dpbusd). Per block `d = weight_scale × act_scale` (f32), per lane `acc = fma(p as f32, d, acc)`, reduced `((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7))`. `matmul_impl` walks inputs in 64-wide tiles, weight rows in pairs, inputs in fours. `ws-cli` enables it by default for run/chat/serve (`--float-act` to opt out). Tests: `the_avx2_kernel_gives_the_portable_kernels_bits_for_every_batch_remainder`, `the_vnni_kernel_gives_the_avx2_kernels_bits` (skips on CPUs without VNNI), `batched_single_and_chunked_calls_agree_bit_for_bit`, extremes, zero blocks.

## Comparing engines: `weightswarm matrix`

```
weightswarm matrix --gguf model.gguf [--hf-dir DIR] [--reps 5] [--ablation] [--out DIR]
weightswarm matrix --list-engines          # what is installed, and why anything is missing
weightswarm redact FILE...                 # scrub tokens, user name, home, host, IPs from any text file
scripts/tester.sh --gguf model.gguf        # the whole thing for outside testers; see docs/TESTING_GUIDE.md
weightswarm mount <ref> /mnt/ws            # any engine can read the model as a file (FUSE)
```

Arms, workloads and statistics are described in `docs/TESTING_GUIDE.md` §1. Results of runs made while building this are in
`docs/results/`; each states its sample size and machine. Integrations: `integrations/python/weightswarm.py`,
`integrations/llama.cpp/` (see its README).

`serve` accepts the same draft heads as `run`: `--medusa FILE`, `--mtp`, `--eagle REF`, `--dflash REF` (at most one; JSON mode is
refused while any speculative mode is on, as before).

## Sources, sync and rescue (2026-12-25)

What it does: [docs/SOURCES.md](docs/SOURCES.md). Where it is:

| | |
|---|---|
| `ws-core::manifest`, `signing` | Schema 2: `root_id` over content, `weights_id`, `card_digest`; signatures cover id and card |
| `ws-core::origin` | `Origin`, `Claim`, `Statement`, `Signed`, `Statements` (merging, limits), `Confidence` |
| `ws-store::object_store` | Format 2 and its conversion, names, `importing` marks that protect a running import from `gc`, `remove_unneeded` |
| `ws-store::places`, `web`, `reader` | Addresses, `sources.json`, statements beside a package; range reads in stretches of 8 MB, system certificates, proxy; reading files out of chunks |
| `ws-hub` | `hub` (Hugging Face, ModelScope), `pirateface`, `metainfo` (torrent files, Model Packing Standard), `torrent` (librqbit; seeds from the store), `check`, `import` |
| `ws-swarm::shelf` | Statements kept for others: near keys win, 14 days, 50,000 keys |
| `ws-swarm::sync` | `coverage` (full comparison with holders), `Reserve` (places outside only for what no node has), `sync_once` |
| `ws-swarm::rescue` | `standing`, `State`, `decide` (budget, never gives up a needed copy), shares, `catalogue`, `fill` |
| `ws-provider::fill` | Division among nodes that fetch at the same time |
| `ws-cli` | `source …`, `pull PLACE`, `sync`, `rescue`, `node --rescue/--bt` |
| `vendor/librqbit-tracker-comms` | A copy with one change: works on machines without IPv6 |

Found and fixed on the way: announcements refused by a busy node were never repeated, so parts of a model could not be found; a busy node was treated as dead; `gc` and a full disk could delete the chunks of an import
still running; importing over HTTPS opened one connection per tensor (323 s became 38 s for 260 MB).

## Other programs, your own files, small floats (2026-12-25, second round)

| Where | What |
|---|---|
| `ws-swarm::heartbeat` | Registered files: `register`, `heartbeat_once` (here, away, changed), `versions`, `difference` |
| `ws-cli::apps`, `register_cmd` | Finds the libraries of six programs; `register`, `use`, `versions`, `settings` (`settings.json`) |
| `ws-cli::gateway` | Hugging Face's API and an OCI registry for Ollama in one listener. Order: this store, the network, Hugging Face once. A file is given on while it arrives (`<home>/arriving`) and checked before it is kept |
| `ws-runtime::ollama` | Ollama's API on `serve`; requests are translated into the server's own |
| `ws-runtime::speech_server` | OpenAI's transcription API for Whisper models; `Sound::from_bytes` reads more formats (symphonia) |
| `ws-quant::mini` | FP8 and NVFP4 matrices kept as published, widened row by row (AVX2). `loader::small_float` knows the five layouts; `scripts/verify_small_floats.py` compares with transformers |
| `ws-runtime::sampler::likeliest` | Orders only what top-k and top-p need |
| `crates/ws-cli/seeds.txt` | Nodes a new installation asks first; compiled in |

A server or gateway without a key refuses public host names and web pages from elsewhere (`server::is_public_name`): a page can make a browser ask this machine.
