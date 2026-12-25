# Alignment review: what the original documents require, what drifted, what was done about it

Reviewed against the **original** documents only: `README.md` (now `docs/DESIGN.md`), `Roadmap.md`,
`WeightSwarm_Full_Optimization_Review.md` ("the Review") and `inference/README.md`. `IMPLEMENTATION.md`,
`CHECKLIST.md` and `MASTER_PROMPT.md` are working notes; where they disagree with the originals the originals win,
and every claim below was re-checked against the code, not copied from the notes.

## 1. What went wrong

The project worked through model families one at a time (Llama, Gemma, Qwen, Phi, Mamba, MoE...). Each family was
verified correctly against Hugging Face transformers, and speed was compared against llama.cpp. Three things the
originals ask for were never built, and because the family work looked like progress they were not noticed:

1. **WeightSwarm was only ever measured as its own engine.** The originals describe three product shapes
   (Roadmap §0.1, README §5): WeightSwarm as the weight layer under an **existing** engine, WeightSwarm's own engine,
   and both together with optimisation. Roadmap Phase 1.4 ("first runtime integration": an adapter that feeds an
   existing runtime) and README §5.2 (file-compatibility mode) had no implementation. There was no llama.cpp/vLLM
   plugin, no virtual file view, and no harness that ran *engine X standalone* against *engine X fed by WeightSwarm*.
2. **No matched comparison existed.** Review §18 (benchmark design), §38.2 (baseline matrix) and Roadmap Part X
   (performance gates) require the same model, the same prompts, the same hardware, interleaved paired runs, bootstrap
   intervals, a practical-significance margin, cold and warm kept apart, quality checks next to every speed number, and
   an ablation. The pieces (`ws-telemetry::stats::compare_paired`, `scripts/bench_vs_llamacpp.py`) existed but nothing
   put every arm side by side, and `bench_vs_llamacpp.py` only compared WeightSwarm's engine with llama.cpp.
3. **The levers were captured but not measured as a set.** All 120 levers are in the registry
   (`crates/ws-foundry/src/levers.rs`, rendered in [`LEVER_STATUS.md`](LEVER_STATUS.md)); none is missing. What was
   missing is the test that shows what each is worth on a given machine, and the guides that let other people run it.

## 2. What exists now for the missing pieces

| Requirement (original document) | Now |
|---|---|
| README §5.2 file-compatibility mode / Roadmap 1.4 adapter feeding an unmodified engine | `weightswarm mount REF DIR`: a read-only FUSE directory whose bytes are served by the provider, hash-verified on demand, sequential read-ahead on the prefetch lane (`crates/ws-mount`, real mount tested). Also `weightswarm export`. llama.cpp, vLLM, transformers, MLX, ExLlama load from it unmodified. |
| Review §38.2 baseline matrix, §58 benchmark standard, Roadmap Part X | `weightswarm matrix` (`crates/ws-bench`): arms *engine standalone*, *engine + WeightSwarm export*, *engine + WeightSwarm mount*, *engine + planner-chosen acceleration*, *WeightSwarm native: baseline / default / planned*, optional per-feature ablation (§18.4). Workloads: decode, prefill (unique-nonce prompts so no prefix cache can answer), prefix reuse, concurrency, cold start. Fresh process per repetition, seeded interleaved order, paired bootstrap against each engine's standalone arm and against a global reference, 0.5% practical margin, greedy-output quality comparison and run-to-run determinism check, hardware and version fingerprint. |
| Engines named in Review §26/§38.2 | Presets for llama.cpp, vLLM, SGLang, MLX-LM, TGI, TensorRT-LLM, ExLlamaV2/TabbyAPI and the native engine, plus `--engine-file` for any other OpenAI-compatible server. **Only llama.cpp and the native engine have been run by the project** (this machine has no GPU and only those two installed); the rest are presets whose flags come from each project's documentation and are labelled `preset only` in `matrix --list-engines`. |
| Review §21 per-tier playbooks, Roadmap Part VII.D developer experience | [`TESTING_GUIDE.md`](TESTING_GUIDE.md): one section per kind of tester, what to run, what to send back, and how logs are redacted. |
| Quality next to speed (Review §18.2) | Every `matrix` report compares greedy text with the reference arm and flags output that differs *between repetitions of the same arm*. |

## 3. Measured, honestly (2026-12-22; newer numbers are in `BENCHMARKS.md`)

`docs/results/matrix-gemma3-270m-q8-cpu-2c.md` holds the first full matrix (2 vCPU Xeon, Gemma-3-270M-it Q8_0,
three repetitions: a smoke run, not a publishable benchmark):

* llama.cpp fed by WeightSwarm (export or FUSE mount) is within noise of llama.cpp standalone on decode, prefill and
  concurrency. The cost of the WeightSwarm path is the materialisation (export) or first-touch (mount) time,
  reported separately as `cold_start_total_s`.
* **WeightSwarm's own engine was clearly slower than llama.cpp on CPU** (roughly 2.5x on decode and 5x on prefill at
  the start of this review) with byte-identical greedy output. That gap is real and is the reason the kernel work
  was done. After it (shared int8 quantisation, four-row decode kernel with 8 KiB weight prefetch, exact AVX2
  quantiser, fused parallel decode region), measured the same way on the same machine: decode 31.6 → ~62 tok/s
  (llama.cpp 92-95), prefill 168 → ~230 tok/s (llama.cpp ~915), four concurrent streams ~52 → ~62 tok/s aggregate
  (llama.cpp ~100). Decode is now ~0.67x of llama.cpp, prefill still ~0.25x; the remaining prefill gap is the batched
  kernel's width and the serial attention/elementwise work. The five-repetition matrix is `docs/results/matrix-gemma3-270m-q8-cpu-2c-5reps.md` (default arm: decode 61 vs llama.cpp 80-87, prefill 238 vs 869, concurrent 99 vs 169). Do not trust a number in a note over a file there.

## 4. The second review (2026-12-23): code nobody called

The first review checked that every lever had code. It did not check that a user could reach it. On 2026-12-23, 24 modules had no caller in any
command, server path or engine, yet the notes counted them as done. All are wired now, and `scripts/check_trace.py --unwired` fails when that
happens again. The list, item by item with its source section: `CHECKLIST.md` §0.8.

Making things reachable also showed what tests of parts had missed: files from `quantize` could not be run, GGUF tokenizers ignored the file's own
splitting rules, and swarm repair could not use a node's own fragments. Each has a test through the real path now.

Lever status: 93 implemented, 25 partial, 2 explicit non-goals ([`LEVER_STATUS.md`](LEVER_STATUS.md) says what each partial row lacks). The partial
ones need hardware this project does not have (11, 13, 18, 58, 59, 84, 98, 116), a trained or published artifact (2, 3, 91, 92), a
library feature that does not exist yet (40), or work nobody has done (39, 78, 81, 101).

## 5. Rules kept while doing this review

No claim in this file or in `docs/results/` is stronger than a measurement. Presets for engines that were not run
say so. A benchmark that shows WeightSwarm slower is reported as slower.
