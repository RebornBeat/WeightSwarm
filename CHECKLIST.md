# WeightSwarm — Checklist, Findings and Remaining Work

Companion to `IMPLEMENTATION.md` (how to use what exists) and `MASTER_PROMPT.md`
(how to continue the project with any model). This file is the **ledger**: what is
done, how it was verified, what was learned, what is left, and what is known about
each thing that is left.

Legend: **[x]** done and tested · **[~]** partly done (the gap is stated) ·
**[ ]** not done · **[!]** needs something this machine lacks (GPU, big disk, many
hosts, a decision from the owner).

Last updated: 2026-12-21 (after MoE, web seeds, Phi-3). Workspace: 18 crates, ~38k lines of Rust, ~95 commits,
~540 tests, `cargo clippy --workspace --all-targets -- -D warnings` clean.

---

## 0. Ground rules the owner set (do not lose these)

- Build the complete product: **no placeholders, no TODOs, no shortcuts, no omissions.**
  Where something truly cannot be built here, say so plainly in `IMPLEMENTATION.md`
  ("not built") and in this file — never stub it silently.
- **Commit constantly.** Every commit ends with the `Co-Authored-By:` trailer given
  by the session.
- **Do not give the owner a summary until everything buildable is built**, then give
  one honest report (built / not proven / what is needed).
- **Storage:** the dev machine's root disk is small (see §9). Keep `target/` lean
  (`debug = "line-tables-only"`, `incremental = false` in `.cargo/config.toml`),
  delete release builds when done, never leave downloaded models around.
- **Models for testing:** download **one at a time**, verify its SHA-256 against the
  hub, test, **delete it**, then move on. Never touch `~/.cache/huggingface` or
  `~/ozone-models` (the owner's own files). Use a scratch `HF_HOME`.
- **Secrets:** a temporary Hugging Face token was supplied for downloads. It is never
  written to a file, commit, doc or memory; pass it through the environment only.
- A USB drive may be connected later; models/test data should move there. A watcher
  script that polled for it died with the scratch directory (reboot) — recreate if
  needed.
- Report outcomes faithfully: if a test fails say so; if something is unverified say so.

---

## 1. Verified on real checkpoints (all against Hugging Face transformers, float32)

Method: `scripts/verify_model.py MODEL_DIR` imports the model into a throwaway home,
compares next-token logits (top-10), a 12-token greedy continuation, and token ids
on 17 awkward texts (emoji, CJK, code, control characters, runs of spaces). Downloads
were SHA-256 checked against the hub. Each model was deleted afterwards.

| Model | Features it proves | Logit diff | Greedy | Tokens |
|---|---|---|---|---|
| [x] Gemma 3 270M (`unsloth/gemma-3-270m`, ungated mirror) | (1+w) norms, post-norms, QK-norm, sliding+global layers, two RoPE bases, GeGLU, 262k SentencePiece vocab, tokenizer.json; plus a >512-token prompt crossing the window | 2e-5 | identical | 17/17 |
| [x] Llama 3.2 1B (`unsloth/Llama-3.2-1B`) | GQA, tied embeddings, Llama-3 RoPE scaling, regex pre-tokenizer, BOS from post-processor | 1e-5 | identical | 17/17 |
| [x] Qwen 2.5 0.5B (`unsloth/Qwen2.5-0.5B`) | QKV biases, tied embeddings, byte-level BPE | 1e-5 | identical | 17/17 |
| [x] Qwen 3 0.6B Base (`Qwen/Qwen3-0.6B-Base`) | QK-norm, explicit head_dim | 1e-5 | identical | 17/17 |
| [x] TinyLlama 1.1B (`TinyLlama/…-intermediate-step-1431k-3T`) | Llama-2 SentencePiece tokenizer.json (byte fallback, merge ranks, Prepend normalizer) | 0 | identical | 17/17 |
| [x] Gemma 3 270M-it **GGUF Q4_K_M** (`unsloth/gemma-3-270m-it-GGUF`) vs transformers' own GGUF dequantiser | GGUF header→config, Q4_K + Q6_K decoders, tensor name mapping, NEOX RoPE for Gemma | 2e-5 | n/a | see F-3 |
| [x] Muse Glimmer text decoder (random tiny model) vs a faithful torch port of the HF modeling code (`scripts/glimmer_reference.py`) | gated attention, plain QK-norm + query scale, NoPE layers, embedding norm, output multiplier + soft-cap, nested weight names | <1e-5 | n/a | n/a |

Also verified on the same files: Q8_0 re-quantize-on-load (logit diff 0.14, same
top-1 and same greedy text), Q4_0 (top-1 unchanged), layer streaming with a small
budget (same text), `chat`, speed (Gemma 270M ≈ 10 tok/s, Llama 1B ≈ 2.5 tok/s bf16,
Qwen 0.5B ≈ 8 tok/s on a 4-core i5-7200U).

**Verified with tiny random checkpoints** (`scripts/verify_tiny.py`, relative tolerance 2e-4 of the logit spread, three sequence lengths incl. one past the sliding window): Mistral (`yujiepan/mistral-tiny-random`), Gemma 2 (`yujiepan/gemma-2-tiny-random`: soft-caps, alternating windows, post-norms), Gemma 3 text (`katuni4ka/tiny-random-gemma3-text`) — all PASS. Phi-3 (`yujiepan/phi-3-tiny-random`: fused qkv/gate_up, LongRoPE `su`, attention scaling), Qwen3-MoE (`yujiepan/qwen3-moe-tiny-random`), Mixtral (`hf-tiny-v2/tiny-random-MixtralForCausalLM`), Granite dense (`katuni4ka/tiny-random-granite`), SmolLM3 (`yujiepan/smollm3-tiny-random`: NoPE layers + per-layer sliding windows), Qwen2-MoE (`hf-tiny-v2/tiny-random-Qwen2MoeForCausalLM`: gated shared expert, GELU, no top-k renorm) and Granite-MoE (`katuni4ka/tiny-random-granite-moe`: fused 3-D experts, multipliers) — all PASS at ≤4e-5 absolute. (Two other tiny Mixtrals were unusable: head_dim 1, and headless tensor names.) OLMo (`katuni4ka/tiny-random-olmo-hf`, and a locally generated variant with `clip_qkv` that binds) and StableLM (`hyper-accel/tiny-random-stablelm`; a locally generated parallel-residual variant with random LayerNorm weights/biases) also PASS — `verify_tiny.py` accepts a local directory, so any `transformers` config can be turned into a test with `Model(Config(...)).save_pretrained(dir)`. OLMo-2 (`hf-tiny-v2/tiny-random-Olmo2ForCausalLM`, `optimum-intel-internal-testing/tiny-random-olmo2`: post-norm-only blocks, QK-norm over the whole projection), Starcoder2 (`hf-tiny-v2/tiny-random-Starcoder2ForCausalLM` plus a windowed variant: non-gated MLP, biases everywhere, window on every layer), Phi-2 (local variant: parallel residual, partial rotary, `dense`/`fc1`/`fc2` names, biased `lm_head`) and Mistral with a binding sliding window (local variant; the window was previously ignored) PASS as well. Not supported yet (fail with a clear message): StableLM-2-12B / Phi with per-head query/key LayerNorm, Cohere (interleaved rotary + logit scale), GPT-NeoX/Pythia and Falcon (fused/interleaved qkv).

**Not yet verified on a real file:** Gemma 1, Q2_K/Q3_K/Q5_K/Q8_0/
Q4_0/Q4_1/F16 GGUF files (the loop that would have checked them was stopped by the
owner; the decoders are checked against hand-packed blocks only), LoRA on a real
adapter, the real Muse Glimmer 30B, JSON mode with a real model, the HTTP server
with a real model under load.

---

## 2. Findings worth remembering

**F-1 Gated models.** `google/gemma-3-270m` is gated; the supplied token authenticates
(`whoami` 200) but the account has not accepted the Gemma licence → 401. Ungated
mirrors (`unsloth/…`) are byte-identical in practice and were used.

**F-2 HF fast tokenizers are three different things.** (a) byte-level BPE with a
*regex pre-tokenizer* (Llama 3, Qwen, Glimmer): the split rules live in
`pre_tokenizer` and must be honoured (`fancy-regex`, lookahead needed); a
home-grown splitter gave 0/17 matches. (b) SentencePiece-style BPE (Llama 2, Gemma,
Mistral): `▁` spaces, `byte_fallback`, merges by rank, dummy prefix decided by the
*normalizer* (`Prepend`), BOS from the *post-processor*. (c) GGUF-embedded tables
(`tokenizer.ggml.*`). BOS handling differed per model and silently changed outputs
(Llama-3 prompt without BOS gave a different continuation while logits on given ids
matched) — always compare *token ids* as well as logits.

**F-3 transformers' GGUF tokenizer conversion is lossy.** For Gemma-3 GGUF it produced
different ids than the original tokenizer.json (`'▁c','ap','it','al'…` vs our
`'▁capital'`). Ours matched the original ids. Do not use HF-from-GGUF *tokenization*
as ground truth; its *weights* dequantisation is a valid ground truth.

**F-4 GGUF tensor naming/rope conventions** (llama.cpp): Llama/Mistral weights are
permuted for *adjacent-pair* RoPE; Gemma, Qwen and Muse Glimmer use *split-half*
(NEOX). Norm weights for centered norms (Gemma/Glimmer) have the +1 **baked in**;
Glimmer's query scale 3.87 is baked into `attn_q_norm.weight` (all 3.87) and
`attn_k_norm.weight` is all 1.0; `output_norm` is a plain weight (can be negative).
Llama 3.x GGUFs carry `rope_freqs.weight` (per-frequency divisors) that must be
applied. GGUF dims are listed fastest-first (reverse of safetensors).

**F-5 Unsloth "dynamic" quants mix types.** `gemma-3-270m-it-Q2_K.gguf` and
`…Q3_K_M.gguf` contain **IQ4_NL** tensors (and other IQ types exist in the repo:
IQ4_XS, UD-IQ2/IQ3). Our loader refuses them with a precise error. Decoders for
IQ4_NL / IQ4_XS are small and listed in §5; IQ1/IQ2/IQ3 need larger lookup grids.

**F-6 16-bit checkpoints.** Most HF checkpoints are bf16. Keeping them 16-bit in
RAM (widened per row with AVX2/F16C) halves memory and bandwidth versus f32 with no
accuracy change. Materialising a 1B model as f32 is 5 GB — too much for this machine.

**F-7 Performance on this CPU (i5-7200U, 4 cores, AVX2+FMA, 7.8 GB RAM).** Scalar
matvec was 1.7 GFLOP/s; canonical 32-lane dot + AVX2 row decoders gave 3–6×
(4096² Q8_0: 6.5 ms, Q4_0: 5 ms single thread; K-quants ≈ 8 ms). Decode is
memory-bound: a 1B bf16 model reads 2.5 GB/token ≈ the machine's DRAM bandwidth, so
≈2.5 tok/s is near the ceiling; Q8_0/Q4 re-quantisation and batching are the levers.
Layer streaming from disk at a small budget is ~10× slower (re-reads every token).

**F-8 One canonical dot product.** Every matrix kernel ends in `ws_quant::simd::dot`
and rows are "decode a row, then dot", so batched, chunked, streamed, 16-bit and
quantized paths are **bit-identical** to the single-sequence path (tests assert it).
This is what makes continuous batching and prompt chunking safe.

**F-9 Muse Glimmer 1.5 30B (Meta Superintelligence Labs, Apache-2.0, Dec 2026).**
Dense 52-layer decoder: hidden 6656, 32 heads / 2 KV heads (GQA 16:1), head_dim 128,
FFN 19968 (SwiGLU), vocab 202048, sliding window 2048 in a [local×3, global] pattern,
RoPE θ=500000 on **local layers only** (global layers are NoPE), gated attention
(sigmoid(gate_proj(x)) × attention output), weight-less QK-norm with query scale 3.87,
centered RMSNorms (1+w) incl. post-attention/post-FFN norms (eps 1e-8), embedding
passed through a weight-less RMSNorm, output = tanh(logits×0.196/20)×20, ~1.8B-param
ViT vision encoder (text-only use does not need it), 1M-token context, DFlash-2
block-diffusion drafter (`-assistant` repos, 1.8–5.5 GB). Spec taken from
`transformers/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py` (public)
and the llama.cpp-format GGUF header (read remotely with HTTP range requests):
arch `muse-glimmer`, tensors `blk.N.{attn_q,attn_k,attn_v,attn_gate,attn_output,
ffn_gate,ffn_up,ffn_down,attn_norm,ffn_norm,post_attention_norm,post_ffw_norm,
attn_q_norm,attn_k_norm}.weight`, `token_embd`, `output`, `output_norm`; Q4_K for
matrices (418 tensors), F32 norms (313). GGUF tokenizer = `gpt2`, pre = `inkling2`
(custom regex → use the repo's `tokenizer.json`). Chat format uses
`<|start|>role<|message|>…<|eot|>` (complex Jinja with reasoning effort and tools;
ours renders the plain text subset). Sizes: BF16 59.6 GB, INT4-Q4_K GGUF 15.7 GB
(+1.9 GB drafter), ExecuTorch/NVFP4/INT4 safetensors variants exist.
**Feasibility here:** the GGUF alone exceeds this machine's free disk (≈7–10 GB) and
RAM (7.8 GB); with a USB drive it can be *streamed layer by layer* (our streaming
runtime) at roughly 15.7 GB of reads per token (minutes per token) and ≈60 GFLOP of
compute per token (seconds on 4 cores). It is a correctness demonstration, not a
usable speed. Real use needs ≥24 GB RAM (Q4) or a GPU. The "make it work on GB"
wish is ambiguous (8 GB RAM? a GB10/Grace-Blackwell box?) — ask the owner.

**F-10 Test hygiene lessons.** Timing tests need generous margins and best-of-N;
tests that depend on LAN-routed fetches or random placement must be made
deterministic (several flakes were fixed this way); `sleep` on background cargo runs
beats polling output files; never combine `git add -A` with a running long build
that writes files.

**F-11 Environment hazards.** `/tmp` (including the scratchpad and the models) is
wiped on reboot — a machine shutdown killed a running reference job and deleted the
downloads. `pip install accelerate` into the user environment tried to pull a new
torch + CUDA stack (3.6 GB) and filled the disk; use a venv with
`--no-deps accelerate==0.30.1` (torch 2.2.2 is installed system-wide). The
harness refuses `rm` with globs and anything touching the owner's HF cache.

---

**F-12 Tiny random checkpoints are the cheap way to verify an architecture.** Hugging Face and
community accounts publish few-MB random-weight models of nearly every architecture
(`yujiepan/*-tiny-random`, `hf-internal-testing/tiny-random-*`, `katuni4ka/tiny-random-*`,
`hf-tiny-v2/*`). Their forward pass is exactly the architecture's, so logits compared with
transformers prove the implementation without downloading a real model (tolerance relative
to the logit spread, since random weights give small logits). Candidates for the remaining
families: `yujiepan/mixtral-tiny-random`, `yujiepan/qwen3-moe-tiny-random`,
`hf-tiny-v2/tiny-random-Qwen2MoeForCausalLM`, `hf-tiny-v2/tiny-random-OlmoeForCausalLM`,
`katuni4ka/tiny-random-granite-moe`, `yujiepan/phi-3-tiny-random`.

**F-15 `hidden_act` is configuration, not an assumption.** The Qwen2-MoE tiny checkpoint uses exact
GELU; hard-coding SiLU gave a 3e-4 relative error that looked like a rounding problem and was
found only because the tolerance was relative to the logit spread. Gemma 1 configs say `gelu` but its
reference code uses the tanh form, so for Gemma only `hidden_activation` is honoured.

**F-13 Web seeds.** A model can be imported from HTTPS without keeping a copy: the file is
streamed once to build the manifest, afterwards the provider fetches chunks by `Range`
request and verifies each hash. The bearer token is read from an environment variable at
request time (only its *name* is stored) and is sent to the origin host only — redirects to
a CDN host are followed without it. Hugging Face needs this: `resolve/` URLs redirect to a
signed CDN URL.

**F-14 LongRoPE (Phi-3) factor choice** follows llama.cpp: short factors when the
*configured context* is within the original window, long factors beyond it (`--ctx`);
transformers instead decides per forward call from the actual sequence length. Attention
scaling `sqrt(1+ln(max/orig)/ln(orig))` applies to rotated queries and keys. The CLI's
default context (min(model, 8192)) therefore selects the long factors for 128k Phi-3.

---

## 3. What is built — by roadmap phase (`Roadmap.md`)

| Phase | Status | Where | Evidence |
|---|---|---|---|
| 0 Scope, contracts, proof harness | [x] | `ws-core` (frozen chunker with golden digest, deterministic manifests, signatures), `ws-telemetry::stats` | golden-vector tests |
| 1 Single-machine streaming + cache | [x] | `ws-store`, `ws-provider`, `ws-cli import/verify/export/bench` | 2.25 GiB smoke test, byte-identical export, ~900 MB/s warm reads |
| 2 P2P swarm transport | [x] loopback-scale | `ws-net` (QUIC, identity, DHT), `ws-erasure`, `ws-swarm` | tens of in-process nodes, multi-process daemons |
| 3 Runtime integration + hardening | [x] | `ws-ffi` C ABI (tested with real C), `ws-runtime` loader/streaming, `ws-moe` O_DIRECT packs | C-ABI test, streaming tests |
| 4 Catalog / lifecycle | [x] | manifests, GC with pins, `ws-swarm::curation` | tests |
| 5 Local import / pure-local | [x] | zero-copy link index, `--home`, offline provider | CLI tests |
| 6 Benchmarks / profiles | [x] | `ws-telemetry::{stats,profile}`, `ws-cli bench`, speed tests | paired bootstrap with practical margin |
| 7 Execution planner (WSEP) | [x] | `ws-infer` (hardware probe, roofline, objectives, plan --explain) | planner tests, `weightswarm plan` |
| 8 Quantization tournament | [x] | `ws-quant` (formats, exact DP allocation, GGUF writer, tournament, derive planner) | tests; `quantize --budget` |
| 9 Speculative portfolio | [x] | `ws-spec`; runtime speculative decoding | distribution-preservation test; runtime greedy-equality tests |
| 10 MoE expert engine | [x] CPU | `ws-moe` policies + `ws-runtime` MoE forward (Qwen2/3-MoE, Mixtral, Granite-MoE, ggml stacked experts), `StreamedExperts` (GDSF cache, learned read-ahead, no duplicate reads) | reference-checked in four layouts; streaming tests count reads |
| 11 Memory / KV / context | [x] | `ws-kv`, runtime KV cache (f32/Q8_0), prefix reuse | tests |
| 12 Multi-model workflow | [x] | `ws-workflow` (resident-set solver, handover, predict, adapters, scheduler) | exact-solver tests, simulator |
| 13 Model-family taxonomy + MEB | [x] | `ws-foundry::meb` | tests |
| 14 Foundry (WSEF) | [x] | `ws-foundry::{levers,search}` (120 levers, interaction graph, correctness-gated tournament) | injectable-timer tests |
| 15 Specialized family pilots | [~] | CPU families verified (Llama, Gemma, Qwen2/3, Glimmer-text); no GPU family engines | §1 |
| 16 Execution Capsules | [x] | `ws-foundry::capsule` (signed, declarative, revocable) | tests |
| 17 Privacy-preserving intelligence | [x] | `ws-telemetry::aggregate`, `ws-swarm` SubmitReports/GetPrior | k-anonymity + MAD tests, liar test |
| 18 Continuous optimization | [~] | capsule registry, cascades, recalibration; no real CI/benchmark farm | §6 |

Lever registry (`weightswarm levers`): **61 implemented · 38 partial · 19 planned ·
2 out of scope** of 120. The 19 *planned* are all GPU/runtime/hardware bound:
2 EAGLE/Medusa heads, 3 draft training, 4 early-exit self-speculation, 13 warm
compiled state, 18 GPU-direct, 28 lookahead decoding, 40 QUIC multipath, 58 CXL,
59 GPU decompression, 61 tokenizer warm-up, 69 mid-session precision swap,
78 FP8/FP4 dispatch, 84 H2D rings, 91 MTP, 92 DFlash/DFlash2 drafting, 97 hidden-state
interface, 98 CUDA graphs, 100 prefill/decode kernel profiles, 105 TileKV.
Several "planned" items are now *buildable on CPU* because a runtime exists: 4, 28,
61, 91/92 (a drafter for Glimmer), 97, 100 — see §5.

---

## 4. What is built — by subsystem (details in `IMPLEMENTATION.md`)

- [x] Content addressing, chunking, manifests, signing, safetensors/GGUF parsers, importer
- [x] Object store, zero-copy links, RAM LRU, GC with pins
- [x] Weight provider (single-flight, lanes, deadlines, cancellation, prefetch, verify, export)
- [x] C ABI + C test
- [x] QUIC transport, identity, DHT, peer scoring, hedged fetch, LAN beacons, NAT punch relay
- [x] Erasure coding (GF(2^16)), signed plans, placement, repair, storage proofs, reciprocity ledger
- [x] Hot-chunk replication, Bloom availability summaries, locality ranking, telemetry transport, curation governance
- [x] Quantization: Q8_0/Q5_x/Q4_x writers+readers, K-quant readers, importance-weighted scales, exact allocation, sparsity, low-rank deltas, ternary, prepack, fetch→quantize pipeline, rANS+delta compression
- [x] Planner, foundry, capsules, workflow, scheduler, KV planning, topology, energy, multi-GPU partitioner, cascades
- [x] `ws-runtime`: Llama/Mistral/Gemma 1-3/Qwen2/Qwen3/Muse-Glimmer-text decoders; HF + GGUF loaders; bf16/f16/F32/Q*/K-quant weights; Llama-3 RoPE scaling; KV cache f32/Q8_0 with rollback; sampler; BPE/SentencePiece tokenizers incl. regex pre-tokenizers; chat templates (ChatML, Gemma, Llama 3, Glimmer, plain); speculative decoding; continuous batching with chunked prefill and prefix reuse; layer streaming with read-ahead; LoRA adapters; JSON-constrained decoding; OpenAI-compatible server (streaming, stop strings, API key, back-pressure)
- [x] CLI: `import list show verify export tensor bench keygen sign pin unpin rm gc status node pull publish quantize expertpack probe plan levers foundry capsule delta run chat serve check tokenize`
- [x] Scripts: `scripts/verify_model.py`, `scripts/verify_gguf.py`, `scripts/glimmer_reference.py`

---

## 5. Remaining work, with what is known about each

### A. Runtime capabilities still missing (CPU-buildable — do these next)

- [x] **A1. IQ4_NL and IQ4_XS decoders** (done; hand-packed-block tests; real-file check still pending) (F-5). IQ4_NL: 32-weight blocks, f16 `d` + 16 nibble bytes indexing the table
  `[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]`, value = d·table[nibble]. IQ4_XS: 256-weight
  super-blocks with `d`, `scales_h:u16`, `scales_l[4]`, `qs[128]`, same table, 6-bit sub-block scales
  `ls = (scales_l nibble | ((scales_h>>2ib)&3)<<4) - 32`. Verify against transformers-from-GGUF on
  `gemma-3-270m-it-IQ4_NL/IQ4_XS` (each ≈240 MB). IQ1/IQ2/IQ3 families need ggml's grid tables (large) — decide whether to port.
- [ ] **A2. Verify remaining GGUF formats on a real file** (Q2_K, Q3_K_M-without-IQ, Q5_K_M, Q6_K, Q8_0, Q4_0, Q4_1, F16) with
  `scripts/verify_gguf.py` using a venv (`F-11`), one 250 MB file at a time (`unsloth/gemma-3-270m-it-GGUF`, `ggml-org/gemma-3-270m-GGUF`).
- [x] **A3. MoE forward pass** (done and reference-tested; remaining: real checkpoint check, OLMoE (whole-projection QK-norm), transformers-v5 fused `experts.gate_up_proj` layout, GGUF Mixtral check on a real file, DeepSeek MLA/shared-expert routing). Original note: (Qwen3-MoE, Mixtral, OLMoE, Granite-MoE): router (top-k softmax, optional norm), per-expert SwiGLU,
  shared experts, expert tensors stored fused (`[E, ff, hidden]`) or per-expert; GGUF `ffn_gate_exps`. Integrate with `ws-moe`
  (ExpertPack, GDSF cache, predictors, prefetch) so experts stream through the provider — this is the project's core
  thesis and the biggest missing vertical slice. Small test candidates: `ibm-granite/granite-3.0-1b-a400m-base` (≈2.7 GB),
  `allenai/OLMoE-1B-7B` (13 GB — too big for the dev disk without USB).
- [x] **A4. Remote ("web-seed") sources** (done: `ws-store::web`, `import-url`, `import-hf`; tested with a local range origin incl. token-redirect isolation; remaining: resumable import, parallel range windows, mirrors/multiple origins, using the swarm as the seed for the same manifest). Original note:: an `ObjectSource` that serves manifest chunks from an HTTPS URL by range request
  (Hugging Face `resolve/` URLs), plus `import-url` that builds the manifest by streaming the file once without storing it.
  Enables running/streaming a model that does not fit on disk, with every chunk hash-verified. Needed for Glimmer-on-small-disk.
- [~] **A5. Done: Phi-3 (fused tensors, LongRoPE, partial rotary), Granite dense, SmolLM3, OLMo (weightless LayerNorm, clip_qkv), StableLM (LayerNorm with bias, parallel residual), LayerNorm and parallel-residual building blocks.** Also done: Starcoder2, Phi-2 (non-gated MLP, o/up/down/head biases, tensor-name styles), Mistral sliding window. Also OLMo-2 and Granite GGUF scalars (unit-tested; no real GGUF checked; GGUF mappings for the other new families need their llama.cpp rope type confirmed against a real file first). Still open: Cohere, GPT-NeoX/Pythia and Falcon (fused/interleaved qkv), per-head QK LayerNorm (StableLM-2-12B), Mamba/SSM, MLA (DeepSeek). Original note: (`qkv_proj`, `gate_up_proj`), longrope scaling, Granite (multipliers), OLMo, Falcon, GPT-NeoX
  (LayerNorm + parallel residual), Mamba/SSM, MLA (DeepSeek). Each family = naming + a few arch flags + a reference test.
- [~] **A6. Mistral and Gemma 2 verified with tiny random checkpoints** (real-checkpoint runs still pending). Original note: (needs RAM: use a bf16 reference; Gemma-2-2B ≈5 GB bf16).
  Mistral v0.1 has a 4096 sliding window that is currently ignored (correct below 4096 tokens).
- [~] **A7. Merge-on-load is DONE** (`--merge-adapter`: updates are folded into the base matrices at load, re-quantized to `--quantize`; equals the side path within 1e-4, tested). Open: a real published PEFT adapter test (needs a base model + adapter download); per-request adapters in the server (needs a model variant per adapter or a batched side-path).
- [~] **A8. Self-speculative early-exit drafter (lever 4: `ModelLm::early_exit`, exactness tested), hidden-state interface (97: `Model::forward_hidden`), tokenizer warm-up in parallel with weight loading (61) are done.** Still open: lookahead/Jacobi decoding (28), prefill/decode profile selection (100), trained exit heads (needs training).
- [ ] **A9. Muse Glimmer on a real file**: (1) `weightswarm import` of the GGUF + the repo's `tokenizer.json` (pass `--tokenizer`),
  (2) `check` the first-token logits vs a reference if one becomes available (llama.cpp or a >64 GB machine), (3) run with
  `--stream-budget` from a USB drive; (4) consider the DFlash-2 drafter (`dflash-…gguf`, 1.9 GB) as a block-diffusion draft model
  (needs its architecture from llama.cpp PR #35154 / transformers); (5) vision tower (`mmproj-…gguf`, SigLIP-like, "ij" position
  encoding) if image input is wanted.
- [ ] **A10. Vision/multimodal input** for any family (Gemma 3 vision, Qwen-VL, Glimmer ViT-G). Not started.
- [~] **A11. Robustness**: DONE — seeded mutation fuzzing of GGUF headers, safetensors/GGUF tensor tables, tokenizer.json, config.json and the HTTP server (no panics, server stays healthy). Still open: coverage-guided fuzzing (cargo-fuzz), long-context
  tests (>32k) for memory growth of the KV cache (currently grows by `Vec` extension, no paging), request cancellation under load.
- [~] **A12. Performance**: persistent rayon thread pool for matmul is DONE. Open: AVX2 decoders for
  Q5_x/Q4_1/IQ4 and fused dequant-dot kernels; AVX-512/NEON paths; paged KV cache; KV Q4/FP8; flash-style attention tiling;
  profile-guided choice of thread count; optional `mmap` of local files for zero-copy resident weights.

### B. GPU / accelerator work [!]

- [ ] CUDA / ROCm / Metal / Vulkan backends (matmul, attention, dequant), graph capture, pinned H2D ring buffers (lever 84),
  GPU decompression (59), FP8/FP4/NVFP4 dispatch (78), GPU-direct storage (18), multi-GPU partitions (the planner exists).
  Needs a GPU box and toolchains. The runtime's `Matrix`/`Model` seams are where a backend plugs in; the `LayerSource` trait is
  the streaming seam; the C ABI in `ws-ffi` lets llama.cpp/vLLM-style engines consume WeightSwarm weights today.
- [ ] Integrations: llama.cpp plugin (via `ws-ffi`), vLLM/SGLang loader plugins, Ollama-style registry shim.

### C. Network and swarm at real scale [!]

- [ ] Real NAT traversal beyond the relay-punch test; churn at hundreds of nodes; adversarial peers (Sybil, eclipse, poisoned fragments);
  bandwidth shaping on real links; QUIC multipath (lever 40); regional manifest indexes (39 is partial).
- [ ] Long-running daemon hardening: persistence of the routing table, graceful upgrades, metrics endpoint, rate limits on every handler.
- [ ] Credential/invite-tree bootstrap at scale; abuse reporting; committee key ceremony for curation lists (owner decision).

### D. Product and release

- [ ] Packaging: `cargo install`/binaries per OS, systemd unit, Windows/macOS builds (the code is portable Rust; AVX2 paths are gated; `O_DIRECT` has fallbacks — untested off Linux).
- [ ] A real model catalog + curation list (which models, tiers, budgets); licence checks at ingestion; signing keys.
- [~] Observability: DONE — `/metrics/prometheus` (text exposition), JSON `/metrics`, `weightswarm doctor` (kernels, memory, disk, store, models). Open: tracing configuration, swarm-side metrics endpoint.
- [~] Security review — first pass DONE: manifest path validation (absolute/`..`/NUL rejected), constant-time API-key check, request/body/timeout caps, connection cap with load shedding (new: `max_connections`, tested), web-seed token never leaves the origin host, mutation fuzzing of all parsers. Still open: QUIC cert pinning review, Sybil/eclipse tests, TLS for the HTTP server (documented as proxy-only). Original scope: (`code-review`/`security-review` skills): HTTP server exposure, API-key handling, path traversal in importer, decompression-bomb limits (done for rANS), QUIC cert pinning, DoS limits.
- [~] Documentation: `docs/USER_GUIDE.md` and `docs/OPERATOR_GUIDE.md` written (commands, options, HTTP API, hardening, sizing). Open: a C ABI reference (`ws-ffi`), architecture deep-dive for contributors.

### E. Research items from the design docs not yet explored

- [ ] DFlash/DFlash2/MTP drafting (91/92), EAGLE heads (2), draft training (3), expert merging validated on a real MoE (55),
  workload-calibrated quantization on real activations (75), TileKV (105), CXL tiers (58), population-calibrated priors on real fleets.
- [ ] Matched-baseline benchmarks versus llama.cpp/vLLM (Roadmap Part X evidence gates) — requires installing them and a GPU for the GPU claims.

### F. Decisions needed from the owner

1. Clarify "make it work on GB" for Muse Glimmer (8 GB RAM? a GB10/Grace-Blackwell box? 24 GB card?).
2. Accept the Gemma licence on the Hugging Face account (to use official `google/gemma-*` repos), or keep using ungated mirrors.
3. Provide the USB drive (size?) — enables the 15.7 GB Glimmer GGUF streaming demo and keeps test data off the root disk.
4. Which model families matter most after Llama/Gemma/Qwen/Glimmer (Mistral, Phi, DeepSeek, Mixtral, Granite…).
5. Curation committee keys, licence policy, and whether to publish crates/binaries.

---

## 6. Honest limits (state these in every report)

- CPU only; all GPU numbers in `ws-infer` are roofline predictions from spec sheets.
- Swarm behaviour is tested at loopback scale only.
- Population telemetry resilience beyond "one vote per authenticated node + MAD" is untested at scale.
- Throughput figures are from one 4-core laptop CPU; they are not comparable to GPU engines and make no such claim.
- The real Muse Glimmer checkpoint has never been executed here.

---

## 7. Commands that matter

```sh
cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings
cargo build --release -p ws-cli                    # ~2-4 min; delete target/release afterwards (disk)
python3 scripts/verify_model.py MODEL_DIR          # HF reference vs WeightSwarm (needs torch+transformers)
python3 scripts/verify_gguf.py DIR FILE.gguf       # needs a venv with accelerate==0.30.1 --no-deps
python3 scripts/glimmer_reference.py OUT_DIR       # Glimmer architecture cross-check
cargo test --release -p ws-quant --lib bench_matvec -- --ignored --nocapture
weightswarm levers --filter planned                # the authoritative remaining-lever list
```
