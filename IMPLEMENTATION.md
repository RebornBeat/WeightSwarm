# WeightSwarm — Rust implementation guide

This is the working implementation of the design in `README.md` (system),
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
| `ws-ffi` | C ABI (`include/weightswarm.h`) for llama.cpp-style runtimes; tested with real C compiled against the header |
| `ws-erasure` | Reed-Solomon over GF(2^16) with Merkle-committed, self-verifying fragments (so a bad fragment is rejected *before* it can poison a decode) |
| `ws-net` | QUIC transport with Ed25519 node identity (mutual TLS, `NodeId = H(pubkey)`), postcard wire protocol, peer scoring, Kademlia DHT with authenticated provider records and disjoint-path lookups |
| `ws-swarm` | Signed erasure plans, fragment store, capped weighted rendezvous placement, reciprocity ledger + invite-tree credentials + upload shaping, serving, hedged multi-peer fetch, fragment reconstruction, LAN beacons, NAT-punch relay, storage-proof challenges, repair, demand-driven hot-chunk replication, population telemetry over the swarm, curation governance (value score, tiers with hysteresis, signed lists) |
| `ws-telemetry` | Bootstrap statistics and paired comparisons with a practical-significance margin, profile registry, k-anonymous poisoning-resistant population aggregation, expert histograms |
| `ws-quant` | ggml-layout block quantizers (Q8_0/Q5_1/Q5_0/Q4_1/Q4_0), importance-weighted scale search, fused dequant-matvec kernels, exact DP mixed-precision allocation, fetch-vs-derive planner, K-quant (Q2_K–Q8_K) readers, bounded fetch→quantize pipeline, Q4x4 prepacked layout, 2:4 sparsity, low-rank deltas, ternary kernels, GGUF writer, quantization tournament |
| `ws-moe` | ExpertPack (aligned blocks, `O_DIRECT` with fallback, per-block digests), GDSF expert cache, online route predictors with calibration, confidence-aware prefetch controller, route census, nested-precision experts, hidden-state route learner, domain-conditioned tables, refinement-cache admission, expert merge/prune analysis, policy simulator |
| `ws-spec` | Exact speculative-sampling verification (distribution-preservation tested), n-gram and model drafters, method portfolio selection, adaptive draft length |
| `ws-kv` | Local prefix/KV cache bridge: scoped chained block hashes, tiered cache with leaf-safe eviction and demotion; per-layer KV quantization planned against attention-score error |
| `ws-workflow` | Exact resident-set solver, staged model-handover state machine, workflow prediction and pre-warm economics, adapter management, serving scheduler (chunked prefill, SLO-aware admission) with a simulator |
| `ws-infer` | The Execution Planner: hardware probing, roofline model, objective profiles, explainable plans, measured-profile override; NUMA/PCIe topology, RAPL energy metering, exact multi-GPU partitioning, model cascades |
| `ws-foundry` | Model Execution Blueprints, the 120-lever registry and interaction graph, autotuning tournament with correctness gates, signed Execution Capsules and registry |
| `ws-runtime` | CPU inference engine for Llama-family decoders: provider-backed loader (HF and ggml naming, quantize-on-load), forward pass with GQA/RoPE, KV cache (f32 or Q8_0) with rollback, sampler, byte-level BPE tokenizer, exact speculative decoding, continuous-batching engine (one weight pass serves every active request; bounded prefill slices; prefix-cache reuse), Gemma 1/2/3 and Llama/Mistral architectures, GGUF self-describing configs and tokenizers, Qwen 2/3, Phi-3 (fused projections, LongRoPE, partial rotary) and Muse Glimmer decoders, **mixture-of-experts** (Qwen2/3-MoE, Mixtral, Granite-MoE, ggml stacked experts; experts streamed through a GDSF cache with learned read-ahead), IQ4_NL/IQ4_XS and K-quant readers, layer streaming for models larger than memory (budgeted LRU with read-ahead; batching shares each layer fetch across requests), JSON-constrained decoding (`response_format: json_object`), self-speculative early-exit drafting (`ModelLm::early_exit`), hidden-state access (`Model::forward_hidden`), a persistent matmul thread pool, OpenAI-compatible HTTP server with streaming. Verified against an independent naive reference implementation |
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
weightswarm import-hf Qwen/Qwen2.5-0.5B --include '*.safetensors' --include '*.json'   # token from $HF_TOKEN
weightswarm import-url weights=https://host/model.gguf config.json=https://host/config.json --name m
#   add --copy to keep chunks on disk; without it only the manifest is stored (disks too small for the model)

# guides: docs/USER_GUIDE.md, docs/OPERATOR_GUIDE.md

# check this machine and store
weightswarm doctor

# run models (CPU)  — add --merge-adapter with --adapter to fold a LoRA into the weights at load
weightswarm run <ref> [--ctx 4096] [--stream-budget 4GiB --expert-budget 2GiB] --prompt "..." [--quantize q8_0] [--kv q8_0] [--speculative 4]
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
--lib bench_matvec -- --ignored --nocapture`). Other formats (K-quants,
Q5_x) use the portable decoder and are slower; there is no GPU path.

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
(shared expert), Granite-MoE (fused experts). See `CHECKLIST.md` §1.

**Still unverified against reference outputs:** Mistral, Gemma 2, the K-quant
and GGUF readers on a real GGUF file (they are checked against hand-packed
blocks only), and tokenizers other than those in the table.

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

**Not built — these need things this repository does not contain:**

* **GPU kernels and runtime integration.** There is no CUDA/Metal/ROCm code
  and no llama.cpp/vLLM plugin; `ws-ffi` provides the weight-provider ABI a
  plugin would call. Levers that need a runtime (graph capture, H2D
  staging rings, EAGLE/Medusa heads) are listed as *planned* in the
  registry. Scheduling, KV-format and route-prediction logic is built and
  tested against simulators and synthetic routers, but a runtime must feed
  it real hidden states and apply its plans.
* **Measured results on real accelerators.** Performance figures for GPUs in
  `ws-infer` are roofline predictions from spec-sheet numbers, labelled as
  such. The CPU kernels, the simulator and the autotuner are measured here;
  nothing claims a speedup over vLLM/SGLang/TensorRT-LLM.
* **Large-scale network behaviour.** The swarm is tested with tens of
  in-process nodes and multi-process daemons on loopback, not with real
  NATs, churn at scale, or adversarial peers at scale.
* **Telemetry at scale.** Reports flow over the swarm (one vote per
  authenticated node, validated, rate-limited, optional strict-privacy
  switch) and priors resist a lone liar; Sybil-resistance beyond that
  depends on the invite-tree credentials and is untested at scale.

`weightswarm levers --filter planned` is the authoritative list.
