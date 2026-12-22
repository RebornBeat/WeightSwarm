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

**Verified with tiny random checkpoints** (`scripts/verify_tiny.py`, relative tolerance 2e-4 of the logit spread, three sequence lengths incl. one past the sliding window): Mistral (`yujiepan/mistral-tiny-random`), Gemma 2 (`yujiepan/gemma-2-tiny-random`: soft-caps, alternating windows, post-norms), Gemma 3 text (`katuni4ka/tiny-random-gemma3-text`) — all PASS. Phi-3 (`yujiepan/phi-3-tiny-random`: fused qkv/gate_up, LongRoPE `su`, attention scaling), Qwen3-MoE (`yujiepan/qwen3-moe-tiny-random`), Mixtral (`hf-tiny-v2/tiny-random-MixtralForCausalLM`), Granite dense (`katuni4ka/tiny-random-granite`), SmolLM3 (`yujiepan/smollm3-tiny-random`: NoPE layers + per-layer sliding windows), Qwen2-MoE (`hf-tiny-v2/tiny-random-Qwen2MoeForCausalLM`: gated shared expert, GELU, no top-k renorm) and Granite-MoE (`katuni4ka/tiny-random-granite-moe`: fused 3-D experts, multipliers) — all PASS at ≤4e-5 absolute. (Two other tiny Mixtrals were unusable: head_dim 1, and headless tensor names.) OLMo (`katuni4ka/tiny-random-olmo-hf`, and a locally generated variant with `clip_qkv` that binds) and StableLM (`hyper-accel/tiny-random-stablelm`; a locally generated parallel-residual variant with random LayerNorm weights/biases) also PASS — `verify_tiny.py` accepts a local directory, so any `transformers` config can be turned into a test with `Model(Config(...)).save_pretrained(dir)`. OLMo-2 (`hf-tiny-v2/tiny-random-Olmo2ForCausalLM`, `optimum-intel-internal-testing/tiny-random-olmo2`: post-norm-only blocks, QK-norm over the whole projection), Starcoder2 (`hf-tiny-v2/tiny-random-Starcoder2ForCausalLM` plus a windowed variant: non-gated MLP, biases everywhere, window on every layer), Phi-2 (local variant: parallel residual, partial rotary, `dense`/`fc1`/`fc2` names, biased `lm_head`) and Mistral with a binding sliding window (local variant; the window was previously ignored) PASS as well. Cohere (Command-R) is built and PASSES against transformers 5.27.1 at 0 logit difference on two locally generated tiny random checkpoints with random norm weights, one without and one with `use_qk_norm` (per-head LayerNorm, new `Arch::qk_norm_heads`); no real Command-R checkpoint was run. The loader used to force non-interleaved rope on every HF checkpoint, which this found and removed. StableLM-2 per-head query/key LayerNorm (one `[head_dim]` tensor per head, joined by the loader) PASSES on a local tiny random checkpoint, together with four more local StableLM variants (full/0.5/0.25 rotary fraction, sequential and parallel residual, MHA and GQA): those exposed that transformers 5 writes `partial_rotary_factor` under `rope_parameters`, which every partial-rotary family except GPT-NeoX ignored (silently running full rotary); fixed and regression-tested. Not supported yet (fail with a clear message): Phi with `qk_layernorm`, GPT-NeoX/Pythia and Falcon (fused/interleaved qkv).

**GGUF ladder, real files (done 2026-12-21).** `unsloth/gemma-3-270m-it-GGUF`, each file SHA-256-checked against the Hub tree API, compared with transformers-from-GGUF (`verify_gguf.py`), then deleted: Q4_0, Q4_1, Q8_0, F16, Q2_K, Q3_K_M, Q3_K_S, Q4_K_M, Q4_K_S, Q5_K_M, Q5_K_S, Q6_K, IQ4_NL, IQ4_XS and UD-Q4_K_XL all give top-1 match, 10/10 top tokens, identical token ids, worst logit difference ≤ 4e-5 (tolerance 0.02). **UD-IQ2_M, which failed with `unsupported dtype IQ3_S` before, now PASSES** (top-1 match, 10/10, worst logit difference 1e-5, identical token ids) after the IQ1/IQ2/IQ3 decoders were added.

**IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S (done 2026-12-21).** Grids generated from llama.cpp's `ggml-common.h` (`crates/ws-quant/src/iq_tables.rs`, MIT, attribution in the header); decoders in `ws-quant/src/iq.rs`. Each is bit-identical to the `gguf` Python package's dequantiser on random blocks (fixtures from `scripts/gen_iq_fixtures.py`, test `tests/iq_reference.rs`). Only IQ2_M's tensor mix (IQ2/IQ3/IQ4 types) was checked on a *real file*; an IQ1_S/IQ1_M model file was not (no small one tried). They decode through the portable path (no AVX2 decoders yet).

**GPT-NeoX / Pythia (done 2026-12-21).** Tiny random `peft-internal-testing/tiny-random-GPTNeoXForCausalLM` and `seanmor5/tiny-gpt-neox-test` PASS (worst logit difference 0.00000); real `EleutherAI/pythia-70m` PASSES (logits worst difference 0.00037, 12-token greedy text identical, 17/17 token ids identical). Covers grouped fused QKV with fused bias, two-norm parallel residual, partial rotary. Found and fixed on the way: the NeoX-20B vocabulary omits the single-byte tokens for bytes that never occur in UTF-8 (0xC0, 0xC1, 0xF5..), which the tokenizer wrongly rejected.

**Falcon (7B/40B/RW layouts; ALiBi refused)** is implemented (config parse, `transformer.h.*` names, grouped fused QKV, one or two norms) and, since 2026-12-22, **verified against transformers 5.27.1 on four locally generated tiny random checkpoints with random norm weights** (multi-query + parallel attention, multi-head + sequential, `new_decoder_architecture` with 2 KV heads, and with biases): all PASS at 0.00000 worst logit difference. No real Falcon checkpoint (Falcon-7B/40B/RW, or Falcon3) was run, and the ALiBi variant stays refused.

**Not yet verified on a real file:** Gemma 1, LoRA on a real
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
IQ4_NL / IQ4_XS are small and listed in §5; IQ4_NL / IQ4_XS and now the whole IQ1/IQ2/IQ3 family are decoded (A1 done).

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

Lever registry (`weightswarm levers`): **64 implemented · 54 partial · 0 planned ·
2 out of scope** of 120 (recomputed 2026-12-22 after levers 2, 91, 92 and the earlier 3, 13, 18, 40, 58, 69, 84, 98, 105 were built; "partial" means built and unit-tested here but not validated on the target hardware or with real checkpoints, as each lever's note in `weightswarm levers` says). Remaining honest gaps inside those *partial* levers: 3 draft-model training covers Medusa-style heads only (no EAGLE/MTP/DFlash training), 40 is a connection pool rather than true multipath QUIC, 2/91/92 have never run on a real EAGLE/MiMo/DFlash checkpoint, 13/18/84/98 are native CUDA/ROCm paths awaiting real GPUs.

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
- [x] **A2 (DONE, see §1). Verify remaining GGUF formats on a real file** (Q2_K, Q3_K_M-without-IQ, Q5_K_M, Q6_K, Q8_0, Q4_0, Q4_1, F16) with
  `scripts/verify_gguf.py` using a venv (`F-11`), one 250 MB file at a time (`unsloth/gemma-3-270m-it-GGUF`, `ggml-org/gemma-3-270m-GGUF`).
- [x] **A3. MoE forward pass** (done and reference-tested; remaining: real checkpoint check, OLMoE (whole-projection QK-norm), transformers-v5 fused `experts.gate_up_proj` layout, GGUF Mixtral check on a real file, DeepSeek MLA/shared-expert routing). Original note: (Qwen3-MoE, Mixtral, OLMoE, Granite-MoE): router (top-k softmax, optional norm), per-expert SwiGLU,
  shared experts, expert tensors stored fused (`[E, ff, hidden]`) or per-expert; GGUF `ffn_gate_exps`. Integrate with `ws-moe`
  (ExpertPack, GDSF cache, predictors, prefetch) so experts stream through the provider — this is the project's core
  thesis and the biggest missing vertical slice. Small test candidates: `ibm-granite/granite-3.0-1b-a400m-base` (≈2.7 GB),
  `allenai/OLMoE-1B-7B` (13 GB — too big for the dev disk without USB).
- [x] **A4. Remote ("web-seed") sources** (done: `ws-store::web`, `import-url`, `import-hf`; tested with a local range origin incl. token-redirect isolation; remaining: resumable import, parallel range windows, mirrors/multiple origins, using the swarm as the seed for the same manifest). Original note:: an `ObjectSource` that serves manifest chunks from an HTTPS URL by range request
  (Hugging Face `resolve/` URLs), plus `import-url` that builds the manifest by streaming the file once without storing it.
  Enables running/streaming a model that does not fit on disk, with every chunk hash-verified. Needed for Glimmer-on-small-disk.
- [~] **A5. Done: Phi-3 (fused tensors, LongRoPE, partial rotary), Granite dense, SmolLM3, OLMo (weightless LayerNorm, clip_qkv), StableLM (LayerNorm with bias, parallel residual), LayerNorm and parallel-residual building blocks.** Also done: Starcoder2, Phi-2 (non-gated MLP, o/up/down/head biases, tensor-name styles), Mistral sliding window. Also OLMo-2 and Granite GGUF scalars (unit-tested; no real GGUF checked; GGUF mappings for the other new families need their llama.cpp rope type confirmed against a real file first). Cohere done 2026-12-22 (tiny random, both qk-norm settings). Still open: GPT-NeoX/Pythia and Falcon (fused/interleaved qkv), per-head QK LayerNorm for Phi (`qk_layernorm`; StableLM-2 is done), Mamba/SSM, MLA (DeepSeek). Original note: (`qkv_proj`, `gate_up_proj`), longrope scaling, Granite (multipliers), OLMo, Falcon, GPT-NeoX
- [x] **Mamba and Mamba-2 (`ws-runtime::mamba`, Hugging Face `model_type` `mamba`/`mamba2`).** Constant-size recurrent state per sequence instead of a KV cache; per-token recurrence (the HF sequential scan; Mamba-2's chunked SSD scan is an algebraic regrouping of it). Verified against transformers on six tiny random checkpoints (`scripts/verify_mamba.py`; Mamba defaults / biases on, conv bias off, kernel 3 / explicit dt rank, expand 3, untied head; Mamba-2 with 1, 2 and 4 groups, biases, kernel 3, untied head) at three sequence lengths each, worst logit difference below printed precision (0.00000, tolerance ~7e-4). Quantizing the projections works through `--quantize`. `run` and `check` handle them; `chat`, `serve`, batching, speculation, GPU offload, the GGUF layout and hybrid models (attention/MLP layers among Mamba layers, rejected with a clear error) do not. **Not tested on a real checkpoint** (only tiny random ones; real `state-spaces/mamba-*-hf` and Mamba-Codestral files were not run) and prompt processing is token-by-token, so long prompts are slower than a chunked scan would be.
  (LayerNorm + parallel residual), Mamba/SSM, MLA (DeepSeek). Each family = naming + a few arch flags + a reference test.
- [~] **A6. Mistral and Gemma 2 verified with tiny random checkpoints** (real-checkpoint runs still pending). Original note: (needs RAM: use a bf16 reference; Gemma-2-2B ≈5 GB bf16).
  Mistral v0.1 has a 4096 sliding window that is currently ignored (correct below 4096 tokens).
- [~] **A7. Merge-on-load is DONE** (`--merge-adapter`: updates are folded into the base matrices at load, re-quantized to `--quantize`; equals the side path within 1e-4, tested). Open: a real published PEFT adapter test (needs a base model + adapter download); per-request adapters in the server (needs a model variant per adapter or a batched side-path).
- [~] **A8. Self-speculative early-exit drafter (lever 4: `ModelLm::early_exit`, exactness tested), hidden-state interface (97: `Model::forward_hidden`), tokenizer warm-up in parallel with weight loading (61) are done.** **Tree attention is DONE** (`Model::forward_tree`: a node attends to the cache and its own ancestors at positions given by its depth; every branch's logits are bit-identical to running it alone, tested across plain, sliding-window, single-KV-head and interleaved-RoPE configurations and F32/Q8_0/Q4_0 caches with the tree straddling a cache-block boundary; `KvCache::keep_path` compacts the accepted branch exactly) **and lookahead/Jacobi decoding is DONE** (`ws_spec::lookahead` + `Engine::generate_lookahead`, `run`/`serve --lookahead W,N,G`: Jacobi chain plus an n-gram pool filled from the model's own outputs and the prompt; the output equals plain decoding token for token at any temperature, seed, top-k/top-p and repetition penalty because tokens are drawn in the same order from bit-identical logits; stop tokens, token limits and a full context tested). Honest limits: measured on Gemma-3-270m Q8_0 (2-core CPU, best of three runs, output byte-identical to plain decoding in every run): repetitive text 121 → 53 model passes and 9.3 s → 8.3 s (1.12×) with the default n-gram-only setting, free-running sampled text unchanged at 60 passes with wall time within run-to-run noise (5.97 s plain, 6.55 s lookahead, so a small cost cannot be ruled out); every extra tree node costs about a fifth of a plain pass on this CPU (a Jacobi chain node about half, its output head must run too), so the chain (`--lookahead W,..` with W > 0) was slower than plain in every measurement here and is opt-in, and an acceptance-rate gate feeds only the pending token when recent trees were mostly rejected; the output head is applied lazily, only to nodes the walk reaches; no GPU or wider CPU was available to test where extra nodes are cheaper; it is not wired into the continuous-batching engine (a `--lookahead` server uses one engine per request like `--speculative`), JSON mode is refused with it, and sampled lookahead is exact in the same-seed sense, not just in distribution. Still open: prefill/decode profile selection (100), trained exit heads (needs training).
- [ ] **A9. Muse Glimmer on a real file**: (1) `weightswarm import` of the GGUF + the repo's `tokenizer.json` (pass `--tokenizer`),
  (2) `check` the first-token logits vs a reference if one becomes available (llama.cpp or a >64 GB machine), (3) run with
  `--stream-budget` from a USB drive; (4) consider the DFlash-2 drafter (`dflash-…gguf`, 1.9 GB) as a block-diffusion draft model
  (needs its architecture from llama.cpp PR #35154 / transformers); (5) vision tower (`mmproj-…gguf`, SigLIP-like, "ij" position
  encoding) if image input is wanted.
- [ ] **A10. Vision/multimodal input** for any family (Gemma 3 vision, Qwen-VL, Glimmer ViT-G). Not started.
- [~] **A11. Robustness**: DONE — seeded mutation fuzzing of GGUF headers, safetensors/GGUF tensor tables, tokenizer.json, config.json and the HTTP server (no panics, server stays healthy). Still open: coverage-guided fuzzing (cargo-fuzz), long-context
  tests (>32k) for memory growth of the KV cache (currently grows by `Vec` extension, no paging), request cancellation under load.
- [~] **A12. Performance**: persistent rayon thread pool for matmul is DONE; AVX2 row decoders for every K-quant (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K), Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS are DONE (bit-identical to the scalar decoders, tested on random blocks; on a 2-core Xeon at 2.1 GHz a 4096² matvec is 3.6 ms Q4_K / 4.2 ms Q6_K with the SIMD path versus 7.6 / 10.1 ms with `WEIGHTSWARM_NO_SIMD=1`, which also turns off the AVX2 dot, so that ratio is the whole SIMD path, not the decoders alone). Open: fused dequant-dot kernels; AVX-512/NEON paths; paged copy-on-write KV cache is DONE (64-position blocks behind `Arc`, `prefix()`/forks share every full block and copy only on write; F32/Q8_0/Q4_0, bit-exact against cold runs and rollback tested; a prefix-sharing request no longer copies the cached conversation); KV FP8 (KV Q4_0 is DONE: `--kv q4_0`, error-ordering, size and exact-rollback tested; its effect on real-model quality is unmeasured); flash-style attention tiling;
  profile-guided choice of thread count; `mmap` weights are DONE (`WeightProvider::map_tensor`: a tensor of a linked model file whose chunks form one contiguous run is hash-verified and then used in place from a read-only mapping; Q-format, K-quant and 16-bit matrices hold a window onto it, so nothing is copied and the OS can page weights out; bit-identical to the read path on F32/BF16/F16 safetensors and Q8_0 GGUF; falls back to the checked read for copied-in-store chunks, tampered or changed files, or `WEIGHTSWARM_NO_MMAP`; F32 tensors and expert slices of stacked MoE tensors are still read into memory; a model file truncated while mapped can fault the process, the usual `mmap` caveat; only unix/Linux was exercised).

### B. GPU / accelerator work [!]

- [~] **wgpu GPU backend (`ws-gpu`, `--gpu`) — matrix products only.** WGSL kernels for F32, F16, BF16, Q8_0 and Q4_0 read the weights in their stored form (16-bit floats two per word; per-block scales widened to f32 at upload, quants packed into words); every other format (Q4_1, Q5_x, K-quants, IQ) is dequantized to f32 on upload, which costs device memory. A matrix larger than one storage binding is split into row parts. `Matrix::Gpu` keeps the host copy for row lookups (embeddings) and as the fallback if a device call fails; with a mapped model file that copy costs no resident memory until touched. `weightswarm --gpu [--gpu-software] [--gpu-min N]` offloads layer matrices, the embedding and the output head as the model loads (not experts, routers, or LoRA-adapted matrices). **Verified only on a software Vulkan device (lavapipe, "llvmpipe", a CPU):** kernels match a double-precision reference to 2e-4 relative; tiny models loaded through the real loader (F32, BF16, F16, Q8_0, Q4_0, and the Q5_0 dequantized path) agree with the CPU model to about 3e-5 on logits of scale 13, with identical greedy text; real Gemma-3-270m Q8_0 (SHA-256 checked) generates the same 24 tokens on CPU and GPU. **Not verified and not claimed:** any physical GPU (no GPU exists on this machine), Metal and DX12 (wgpu targets them, nothing here ran on them), speed. Software-device speed is 0.3 tok/s against 11.9 on the CPU, which says nothing about real hardware; the design is also known to leave speed on the table: every product is a synchronous upload/dispatch/read-back round trip, attention, KV cache, norms and activations stay on the CPU, and results differ from the CPU in the last bits (GPU reduction order), so GPU output is not bit-identical to CPU output. **Still unbuilt:** device-resident layers (attention kernels, KV on the device, one submit per layer), native CUDA/ROCm (no nvcc/hipcc here), CUDA graphs (98), pinned H2D ring buffers (84), GPU decompression of non-resident formats (59), FP8/FP4/NVFP4 dispatch (78), GPU-direct storage (18), multi-GPU partitions at runtime (the planner exists).

- [~] **Native CUDA and ROCm/HIP backends (`ws-gpu`, `--gpu-backend auto|cuda|rocm|wgpu`, env `WEIGHTSWARM_GPU_BACKEND`). Compiled and unit-tested here, awaiting hardware validation.** One kernel source (`crates/ws-gpu/src/native/kernels.cu`, the common subset of CUDA C++ and HIP) covers F32, F16, BF16, Q8_0 and Q4_0, one block per row, 128 threads, shared-memory tree reduction, 4 batch columns per launch. The driver (`libcuda`+NVRTC, or `libamdhip64`+hipRTC) is opened with `dlopen` at run time, so the crate builds with no toolkit; the source is compiled for the installed device when the backend opens, then every opening runs an on-device self-test (a product through the F32 kernel against a double-precision CPU result) and a backend that fails is refused. `auto` tries CUDA, ROCm, then wgpu and reports every failure. Library paths can be overridden with `WEIGHTSWARM_CUDA_LIB`, `WEIGHTSWARM_NVRTC_LIB`, `WEIGHTSWARM_HIP_LIB`, `WEIGHTSWARM_HIPRTC_LIB`. **What was verified here:** the kernel source compiles under g++ through a CUDA-emulation shim (a thread per CUDA thread, a barrier for `__syncthreads`) and all five kernels agree with a double-precision reference to 2.6e-7 relative over odd shapes, batches 1–9, padded half rows and Q4/Q8 block layouts; a deliberate one-character kernel bug is caught by that test; the loader returns a clean error on a machine with neither stack. **Not verified (no NVIDIA/AMD device or toolkit exists here):** that NVRTC/hipRTC accept the source, that the driver symbol signatures in `native/mod.rs` match every driver version, any speed, `--gpu-backend cuda|rocm` on real hardware. **For testers:** run `weightswarm --gpu --gpu-backend cuda doctor`-style checks with `weightswarm --gpu --gpu-backend cuda run ...` and send the stderr (the open path prints the device, or the exact failing call and driver code, or the compiler log).
  - Added on top (same status, compiled and unit-tested here, awaiting hardware validation): lever 13 persistent compiled-kernel cache (`WEIGHTSWARM_GPU_CACHE`, `off` disables; keyed by vendor+device+arch+source hash; checksummed; damaged or driver-refused images are discarded and rebuilt; round-trip, truncation, bit-flip and hostile-header tests); lever 84 pinned staging ring with per-slot events used for weight uploads over 1 MiB (the scheduling is tested against a model whose copies complete late, which catches a slot reused early; the device self-test also round-trips an 8 MiB upload through the ring); lever 98 launch-graph capture per (matrix, batch), **off by default** (`WEIGHTSWARM_GPU_GRAPHS=1`) because nothing measured it; it graphs single launches, not whole layers, so expect little gain until layers live on the device. Matmul input/output now use pinned buffers and one stream when the driver has the async API, else the synchronous path.
  - Lever 18: `GpuMatrix::upload_file(gpu, rows, cols, RawKind, path, offset)` reads raw F32/F16/BF16 rows; with `WEIGHTSWARM_GDS=1` on NVIDIA and a working `libcufile` the bytes go storage-to-device, otherwise (or on any failure, logged) through the host; the model loader does not call it yet (matrices arrive from the mmap'd/quantized host copy), and GPUDirect RDMA for the network is not built. cuFile struct layouts are asserted against `cufile.h` sizes/offsets. Compiled and unit-tested here, awaiting hardware validation.
  - Lever 58: `ws-core::memtier` detects NUMA nodes and CXL devices from sysfs (a node with memory and no CPUs is the expansion tier; tested on fabricated sysfs trees) and `--mem-policy local|expansion|interleave` (env `WEIGHTSWARM_MEM_POLICY`) calls `set_mempolicy`; `doctor` prints the tiers. On this 1-node machine only the detection and the no-op paths ran; whether pages actually land on a CXL node is unverified, and there is no per-tensor placement.
- [ ] Integrations: llama.cpp plugin (via `ws-ffi`), vLLM/SGLang loader plugins, Ollama-style registry shim.

### B2. Roadmap items found missing by the 2026-12-22 audit, now built
- [x] **Lever 40, connection pool**: `connections_per_peer` / `streams_per_connection` (`--connections-per-peer`); pool grows only while existing connections are busy, one failure keeps the rest. Gain on lossy/long paths UNMEASURED (no tc/netem here); true QUIC multipath not available in quinn.
- [x] **Lever 69, precision swap**: `ws-runtime::precision` + `--upgrade-precision`: layers re-read in a better format and swapped atomically while serving; embedding/output and MoE experts keep load format; cached KV keeps old precision.
- [x] **Levers 2/3, Medusa-style draft heads**: `ws-runtime::medusa`, `weightswarm train-heads`, `--medusa`: residual heads over the model's own output head, Adam + held-out epoch selection, exact verification (output identical to plain greedy, tested), heads file parser fuzz-tested. Measured on tiny random models only (504 passes vs 535 untrained vs 600 plain). No real-model result; EAGLE/Medusa checkpoints from other trainers are not loadable.
- [x] **Lever 105, tiled keys** (`--kv tiled`): passes every KV property test (tree, lookahead, fork, rollback); kernel 1.3-3x, end to end 1.15x at 1k and 1.02x at 4k context on this box (head_dim 64); head_dim 128 and 8k context not measured (benchmark killed for time).
- [x] **FP8 KV cache** (`--kv fp8|fp8_e5m2`): per-row-scaled E4M3/E5M2, codec byte-identical to PyTorch float8; rollback, fork/CoW and tree compaction tested for both. Model-level error (tiny random model) 0.10/0.16 of the logit spread vs Q8_0 0.017 and Q4_0 0.22; no real-model measurement.
- [x] **Phi `qk_layernorm`** (shared head_dim LayerNorm + bias on Q/K): verified against transformers on tiny checkpoints.

- [x] **Disk-full behaviour** (Part VII-B). `ws_core::Error::is_storage_full` (ENOSPC and quota); `ObjectStore::make_room` frees unreferenced objects and then least-recently-used objects of unpinned models, never pinned ones; the provider's write-through evicts and retries once on a full disk, then leaves the disk alone for 30 s and counts `l3_write_failures`, and never fails the read that fetched the chunk; the CLI prints a hint on a full disk. Tested on a real 768 KiB tmpfs that returns `ENOSPC` (typed error, no temp-file debris, earlier objects intact and verifying, writes succeed after making room, provider reads correct while the cache disk is full). Those tests need root to mount and skip otherwise (`WEIGHTSWARM_REQUIRE_FULLDISK=1` makes a skip a failure). Not covered: a disk that fills during a metadata write is protected by the existing atomic rename but has no dedicated test.
- [x] **Store format version and migration** (Part VII-B). `<home>/FORMAT` holds the layout version (1). A store without the file is treated as format 1 and marked; a newer one is refused untouched with a clear message; a garbled marker is an error; the migration loop is in place but there is no real migration yet because only format 1 exists.
- [x] **Transfer/compute overlap shown by a timeline** (Phase 3.3 exit criterion). `StreamedLayers` records load start/end and get call/return; `overlap_report()` classifies loads as read-ahead or on-demand and computes hidden load time from the intervals. With 30 ms of source latency per chunk on a 6-layer model: no read-ahead 252 ms, 0% hidden; read-ahead 5, 89 ms, 83% hidden, 5 of 6 loads prefetched. `run --stream-budget` prints the summary; `--stream-trace FILE` writes the timeline as JSON. The latency is simulated; no real network or disk was timed.
- [x] **Background completion policy** (Phase 3.2). `StreamedLayers::complete_in_background`; `run` uses it automatically when the whole model fits `--stream-budget`. Test: all layers load exactly once, the first pass overlaps the loads, and later passes spend (measured on the timeline) no time waiting. A *warm-set plus cold-tail* policy for a model larger than the budget is not built: with sequential layer access, preloading a fitting prefix is evicted again each pass (cyclic LRU), so it would not help; this is a decision, not an omission.
- [x] **Roadmap 6.1 metrics the audit found missing.** Server: latency histograms for queue wait (time from submission to admission into a decoding slot), time to first token, mean time per output token and whole-request time, with p50/p95/p99 estimates in `GET /metrics` and cumulative histograms in `/metrics/prometheus`; `requests_in_flight`; process minor/major page faults and resident bytes (Linux `/proc`; the page-fault counters are what to watch when weights are mmapped). Swarm (`--metrics-addr`): provider-lookup latency and count, providers found per lookup, whole-chunk fetch time, bytes received, hedged requests and hedge waste, integrity failures, erasure reconstruction time, fetch failures. Tests: histogram quantiles and Prometheus text (`ws-core`), a real allocation moving the fault and resident counters, a live server run of plain and streamed requests, a live swarm leecher, an erasure-only cluster (decodes == swarm fetches) and a lone corrupt provider (integrity failure and failed fetch counted, no bytes counted as received). Not built: energy per token and pinned-memory pressure (need a GPU/power source), peer RTT and goodput as exported series (they are tracked per peer inside the node and drive hedging, but are not exported), per-tier VRAM/RAM/NVMe residency, p-quantiles of the swarm histograms in a JSON view.
- [x] **W8A8 / W4A8 CPU dot products** (`ws-quant::int8`, `--int8-act` / `WEIGHTSWARM_INT8_ACT`, lever 78 partial). Q8_0 and Q4_0 weights times activations rounded to int8 per 32-block, summed with AVX2 `maddubs`/`madd`; each weight row is decoded once and used for four inputs. Opt-in because it is **not** bit-identical to the float path (activation rounding). What it keeps: batched, single and chunked results agree bit for bit and the AVX2 kernel gives the portable kernel's bits, both tested for every batch remainder; the extreme int8 products (-128 × 127) do not saturate. Quality: on Gemma-3-270m-it Q8_0 the top-6 logits (≈18) move by at most 0.21 (about 1 %) and the same six tokens stay on top (two near-ties swap); on an untrained random network the error is about 5 % of the logit RMS (nothing damps the noise), so that test only bounds it at 12 %. Not built: Q4_1/Q5_x/K-quant/IQ activations, FP8/FP4, a repacked-weight GEMM.
- [~] **Matched CPU benchmark against llama.cpp** (Part X, gate "same hardware/quality", 2026-12-22; `scripts/bench_vs_llamacpp.py`). Gemma-3-270m-it Q8_0 (SHA-256 `d156a515…9698`), 2 threads on the 2-core AVX2 sandbox, llama-cpp-python 0.3.38 built from source with native flags, five alternating repetitions, medians. **Decode 13.4 tok/s (default) and 14.5 (`--int8-act`) against llama.cpp's 23.0 — 0.58× and 0.63×. Prefill of a 506-token prompt 60.7 and 81.6 tok/s against 235.9 — 0.26× and 0.35×.** Greedy text was identical to llama.cpp's in both modes in the final run (with the first version of the int8 kernel, whose scale arithmetic differed, the int8 text diverged from llama.cpp's after about 24 tokens, which is what rounding activations can do, so identical text here is a property of this prompt, not a guarantee). So on this CPU, model and thread count WeightSwarm is slower than llama.cpp, most clearly in prefill; a callgrind profile shows the f32 path near its instruction floor (≈11 instructions per 32 multiply-adds, no FMA by design) and the int8 kernel at ≈9 per block-product, so the remaining prefill gap is the kernel structure (llama.cpp repacks weights into interleaved tiles for batched products), not a hot spot. This is one model on one 2-core virtual machine, a single data point and not a claim about any other hardware. Open: a repacked-tile GEMM, the same comparison with vLLM/llama.cpp on a real GPU, MoE and long-context cells.

### C. Network and swarm at real scale [!]

- [x] Single-flight dialling (`ws-net::Node::connect`): a burst of first requests to one peer shares one QUIC handshake instead of opening one connection each and overwriting each other in the cache. Found because `connections_are_reused_and_requests_run_concurrently` failed about 1 run in 7 on a 2-core machine (64 simultaneous handshakes against a 5 s timeout, `Err(Timeout)`), which was true before this session's changes too; the test now asserts the server accepted exactly one connection and runs in 0.03 s (was 3–5 s), 12/12 passes.
- [ ] Real NAT traversal beyond the relay-punch test; churn at hundreds of nodes; adversarial peers (Sybil, eclipse, poisoned fragments);
  bandwidth shaping on real links; QUIC multipath (lever 40); regional manifest indexes (39 is partial).
- [~] Long-running daemon hardening: routing-table persistence DONE (`routing.bin`, atomic write, size-capped, mutation-tested; remembered contacts are hints that are pinged before use; restart-without-seeds integration test). Per-peer token-bucket rate limit on every swarm handler DONE (cost-weighted, `Busy` + retry hint, bounded peer table; unit + flood integration tests). Swarm-side metrics endpoint DONE (`weightswarm node --metrics-addr`, tested over real TCP). Clean shutdown on SIGTERM as well as SIGINT DONE (ledger + routing table flushed; tested). Open: zero-downtime upgrades (hand-over of the listening socket).
- [ ] Credential/invite-tree bootstrap at scale; abuse reporting; committee key ceremony for curation lists (owner decision).

### D. Product and release

- [~] Packaging: systemd units (`packaging/weightswarm-node.service`, `weightswarm-serve.service`, syntax-checked with `systemd-analyze verify`, not run). Open: `cargo install`/binaries per OS, Windows/macOS builds (the code is portable Rust; AVX2 paths are gated; `O_DIRECT` has fallbacks — untested off Linux).
- [ ] A real model catalog + curation list (which models, tiers, budgets); licence checks at ingestion; signing keys.
- [~] Observability: DONE — `/metrics/prometheus` (text exposition), JSON `/metrics`, `weightswarm doctor` (kernels, memory, disk, store, models). Tracing configuration DONE 2026-12-22: `--log-format text|json` and `--log-file PATH` (append, mode 0600, falls back to stderr with a warning if it cannot be opened) beside `-v/-vv` and `RUST_LOG`; tested through the binary. Not done: log rotation (use logrotate or the service manager), OpenTelemetry export.
- [~] Security review — first pass DONE: manifest path validation (absolute/`..`/NUL rejected), constant-time API-key check, request/body/timeout caps, connection cap with load shedding (new: `max_connections`, tested), web-seed token never leaves the origin host, mutation fuzzing of all parsers. Still open: QUIC cert pinning review, Sybil/eclipse tests, TLS for the HTTP server (documented as proxy-only). Original scope: (`code-review`/`security-review` skills): HTTP server exposure, API-key handling, path traversal in importer, decompression-bomb limits (done for rANS), QUIC cert pinning, DoS limits.
- [~] Documentation: `docs/USER_GUIDE.md` and `docs/OPERATOR_GUIDE.md` written (commands, options, HTTP API, hardening, sizing). `docs/C_ABI.md` and `docs/ARCHITECTURE.md` written.

### E. Research items from the design docs not yet explored

- [ ] DFlash/DFlash2/MTP drafting (91/92), EAGLE heads (2), draft training (3), expert merging validated on a real MoE (55),
  workload-calibrated quantization on real activations (75), TileKV (105), CXL tiers (58), population-calibrated priors on real fleets.
- [~] Matched-baseline benchmarks (Roadmap Part X evidence gates): llama.cpp on CPU DONE for one model (see section B2: we are 0.26–0.63× llama.cpp); vLLM and every GPU claim need a GPU; MoE, long-context and multi-user cells are not measured.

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

- **Lever 91 MTP drafting**: built and tested (exact greedy equality, sampling reproducibility, stop/limit, loader incl. mis-shaped projection). *Compiled and unit-tested here, awaiting validation on a real MiMo checkpoint*: main-model `mimo` correctness, acceptance rate and speed are unmeasured; not wired into serve/continuous batching.
- **Lever 2 EAGLE-1**: `--eagle` loader and head built; tensor names/shapes taken from the real checkpoint, exactness tested on tiny random heads. *Compiled and unit-tested here, awaiting validation on a real EAGLE checkpoint with its matching base model* (acceptance rate/speed unmeasured; EAGLE-2/3 not loaded).
- **Lever 92 DFlash**: built; draft logits match the independent PyTorch re-implementation to 1.4e-6 of the logit spread; greedy equality with plain generation tested on tiny random models; config parser fuzzed. *Compiled and unit-tested here, awaiting validation with a real DFlash checkpoint and its target (e.g. Qwen3-4B + z-lab/Qwen3-4B-DFlash-b16)*: acceptance and speed unmeasured; the published reference code was not executed; DFlash2/other variants not loaded; not wired into serve/batching.
- **dot_batch**: bit-identical to `dot`; measured gain 0–12% (batch 3 best), none at batch 16.

Benchmarks measured 2026-12-22 are in `docs/BENCHMARKS.md` (0.53× llama.cpp decode, 0.33× prefill on Gemma-3-270m Q8_0; n-gram speculation 1.8× on repetitive text; KV formats cost a little speed and save memory).

### Performance state (2026-12-22, measured; see docs/BENCHMARKS.md)

- Built: int8-activation matmul reading Q8_0/Q4_0 blocks straight from storage (no decoded copy), fma-combined block scales, two-row × four-input tiling, 64-input cache tiles, hardware F16C scale conversion, bit-identical vectorized reduction, AVX512-VNNI variant (runtime-detected, `WEIGHTSWARM_NO_VNNI=1` disables) proven bit-equal to the AVX2 one. `run`/`chat`/`serve` now default to int8 activations (`--float-act` restores float; other commands unchanged). rust-version raised 1.88 → 1.89 (AVX512 target features stabilised in 1.89; still unverified on that exact compiler).
- Measured vs llama.cpp (Gemma-3-270m Q8_0, 2 threads, this VM): decode 0.79×, prefill 0.40×, identical greedy text. Not yet beating it; reasons and remaining work in docs/BENCHMARKS.md.
- Still to do for prefill: one shared activation quantization per input across q/k/v, gate/up and threads; bit-exact vectorized GELU/RMSNorm/RoPE; flash-style attention tiling; AVX2 repacked-tile GEMM.

### Still open (honest list, 2026-12-22)

Nothing here is declined for lack of hardware; each is work not yet done. Hardware-dependent code that *is* built is labelled "compiled and unit-tested here, awaiting hardware validation" in its own entry.

- **Not built:** DeepSeek MLA attention with sigmoid-routed shared-expert MoE; vision input (A10); true multipath QUIC for lever 40 (a connection pool exists); training of EAGLE/MTP/DFlash drafters (lever 3 trains Medusa-style heads only); AVX2 versions of the IQ1-IQ3 decoders; flash-style attention tiling; repacked-tile GEMM / int8 prefill kernel for the llama.cpp prefill gap (measured 0.26-0.63x); zero-downtime upgrades; FP8 weights and FP8 matrix-engine compute; lever 28 token-ahead generate-ahead; Mamba support for chat/serve/batching/speculation/GGUF/hybrid layers.
- **Built but not wired into serve / continuous batching:** lookahead, Medusa, MTP, EAGLE-1, DFlash (all are `run` paths).
- **Built, unvalidated on real artifacts:** MTP (MiMo), EAGLE-1, DFlash (tiny random models and, for DFlash, an independent re-implementation only); Mamba/Mamba-2 (tiny random checkpoints only); FP8 KV, tiled KV, Medusa heads, precision swap (tiny models only).
- **Built, awaiting hardware:** native CUDA/ROCm backends and kernel cache (levers 13/84/98), cuFile reads (18), NUMA/CXL policy (58); NVRTC/hipRTC acceptance, driver symbol signatures, GDS reads, CXL page placement and every GPU speed number are unverified. Lever 98 graphs are default-off and unmeasured; 84/18 are not wired into MoE expert packs or the model loader.
- **Tooling written but never run:** `.github/workflows/ci.yml` (clippy+tests on Linux/macOS/Windows, MSRV 1.89 build) and `release.yml` (per-OS tarballs + SHA-256 on `v*` tags) — never executed here, no CI; `scripts/hardware_report.sh` + `docs/HARDWARE_TESTING.md` (one-file log-return format; smoke-tested on this GPU-less machine, the GPU sections report the missing device).
- **Tooling still to write:** vLLM/GPU matched-benchmark harness, NAT/Sybil large-node harness, model-catalog signing-key ceremony tooling, real-model run tooling for the Muse Glimmer 30B import.
- **Unmeasured:** connection-pool gain (no network emulation here), MSRV 1.89 (declared, only rustc 1.97 used), systemd units (never run), mmap is Linux-only.
