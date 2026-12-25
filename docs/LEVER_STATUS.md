# Acceleration-lever status (generated)

Generated from `crates/ws-foundry/src/levers.rs` by `scripts/gen_lever_status.py`. Do not edit by hand: change the registry and regenerate.

**120 levers**: 93 implemented, 25 partial, 0 planned, 2 out of scope (explicit non-goals).

*Implemented* means the mechanism exists in this repository with tests. It does not mean a speed-up has been measured on every
machine; `docs/results/` holds the measurements that exist. *Partial* rows say in their own words what is missing.

## Partial (25)

| # | Lever | Layer | Research class | Where / what is missing |
|---:|---|---|---|---|
| 2 | EAGLE/Medusa/P-EAGLE-family artifacts | Speculation | External | ws-runtime::medusa: Medusa-style residual heads over the model's own output head, own file format, exact verification (`--medusa`); EAGLE-1 head loading (`--eagle`, tensor layout read from the real yuhuili/EAGLE-Vicuna-7B-v1.3 file; `scripts/convert_eagle.py`) is built and exactness-tested on tiny random heads, never run on a real EAGLE checkpoint; EAGLE-2/3, P-EAGLE and externally trained Medusa files are not loaded |
| 3 | Model/task-specific draft training | Speculation | Research | `weightswarm train-heads`: self-distillation of Medusa-style heads with held-out epoch selection; measured only on tiny random models (held-out top-1 12%->18%, 504 passes vs 535 untrained vs 600 plain), no real-model result and no draft-model training |
| 11 | Runtime/kernel/backend auto-selection | Kernel | Core | ws-infer::planner ranks backends, ws-gpu picks CUDA, ROCm or wgpu, ws-quant::prepack picks the CPU kernel (AVX2, AVX-512 VNNI, AMX) at run time; device-resident layers exist on all three GPU routes (--gpu-resident) but were only run on a software Vulkan device |
| 12 | Kernel autotuning and graph capture | Kernel | External | ws-foundry::search (CPU kernel autotuning); graph capture needs a GPU runtime |
| 13 | Warm compiled runtime state | Kernel | Core | ws-gpu::native::cache: compiled CUDA/ROCm kernel images persisted per vendor+device+arch+source, checksummed, damage-tolerant (unit-tested); on Vulkan the driver's pipeline cache is kept in the same place; no start-up gain measured, as no hardware driver was run and the software one stores nothing |
| 18 | GPU-direct storage/network transfer | Hardware | Conditional | ws-gpu native: cuFile (GDS) storage-to-device reads for raw F32/F16/BF16 matrices via GpuMatrix::upload_file, WEIGHTSWARM_GDS=1, host fallback; struct layouts tested, driver path awaiting hardware validation; not used by the model loader, network-direct (GPUDirect RDMA) not built |
| 34 | Adaptive erasure coding + replication | Network | Core | ws-swarm::curation tiers choose the code at publish (--tier); upkeep repairs to a margin; the simulate command shows which codes survive which churn; the code of a published plan does not change later |
| 39 | Regional cache/manifest indexes | Network | Core | ws-swarm::bloom availability summaries served via GetSummary and used to order fetches; no regional manifest indexes |
| 48 | Local-model seeding credit | Network | Conditional | served bytes earn standing in ws-swarm::ledger |
| 54 | Structured sparsity/pruning variants | Compression | Research | quantize --prune-2-4 (ws-quant::sparsity) writes a pruned model; no retraining, so quality usually drops a lot |
| 58 | CXL or memory expansion tiers | Hardware | Conditional | ws-core::memtier: sysfs NUMA/CXL topology detection (tested on fabricated trees), --mem-policy local\|expansion\|interleave via set_mempolicy, doctor line; effect needs a multi-node machine and is awaiting hardware validation; no per-tensor placement |
| 59 | GPU-side decompression/quant unpack | Kernel | Conditional | device kernels read Q8_0/Q4_0/16-bit, 2:4-sparse and two-bit ternary weights in packed form, so nothing is unpacked before the upload; entropy-coded data is still decoded on the CPU; WGSL run on a software device, CUDA/HIP source checked on the CPU |
| 62 | Draft-pair residency and warm-state planning | Memory | Core | ws-workflow::residency weighs whole models with their drafts; warm GPU state is not part of it |
| 75 | Workload-calibrated quantization | Quantization | Conditional | importance from activations: ws-quant::metrics |
| 78 | Hardware-native W4A8/W4A16/FP8/FP4 dispatch | Kernel | Core | Q8_0 and Q4_0 weights run with int8 activations through AVX2, AVX-512 VNNI or AMX, picked at run time; published FP8 and NVFP4 checkpoints stay in memory as they are (ws-quant::mini, four real ones agree with transformers to 0.00001); on a GPU they are widened first, its own FP8/FP4 units are not used |
| 81 | Residual/refinement bitplane artifacts | Moe | Research | the refinement is a quantized residual tensor fetched by itself (lever 80); bit planes would hold the same values in the same space, so they are not built |
| 84 | Expert-pack H2D ring buffers and asynchronous staging | Moe | Core | ws-gpu::native::ring: pinned staging ring with per-slot events; scheduling tested against a late-completion model, driver glue awaiting hardware validation; not yet wired to MoE expert packs |
| 91 | MTP-native speculative method | Speculation | External | ws-runtime::mtp + Engine::generate_mtp + --mtp: drafts with the checkpoint's own MiMo-style head, greedy output identical to plain generation (tested on a random tiny head); never run on a real MiMo checkpoint, speed gain unmeasured, no serve/batching wiring |
| 92 | DFlash/DFlash2 block-diffusion drafting | Speculation | External | ws-runtime::dflash + Engine::generate_dflash + --dflash: DFlash drafter (z-lab layout, read from the published source) with persistent context K/V; draft logits match an independent PyTorch re-implementation to 1.4e-6 of the logit spread over 4 rounds (published reference code not executed), greedy output equal to plain generation; never run with a real DFlash checkpoint and its target, speed unmeasured; DFlash2 and other block-diffusion variants not loaded |
| 94 | DSpine / newer speculative method portfolio | Speculation | External | ws-spec::portfolio is method-agnostic |
| 98 | CUDA graph / piecewise graph warm-up cache | Kernel | External | ws-gpu native: per-(matrix,batch) launch-graph capture behind WEIGHTSWARM_GPU_GRAPHS=1, off by default because unmeasured; compiled only, awaiting hardware validation; single-launch graphs, not whole-layer |
| 99 | Runtime kernel auto-tuning and persisted dispatch | Kernel | Core | ws-foundry::search (CPU) + capsules persist the result |
| 101 | Fused sampling/logits/grammar processing | Kernel | Conditional | ws-runtime::sampler + ws-runtime::json (JSON-constrained decoding, token filtering); a choice orders only the part of the vocabulary that top-k and top-p need (0.9 ms instead of 8 ms with 151,936 tokens and top-k 40); on a GPU all logits still come back to the CPU |
| 105 | CPU matrix-engine-aware KV layout (TileKV class) | Kv | Conditional | ws-runtime::kv --kv tiled: keys in tiles scored eight positions per AVX2 pass (1.3-3x in isolation, 1.02-1.15x end to end here); no AMX path for the cache |
| 116 | Hardware-supported structured sparsity (N:M/2:4) | Compression | Research | ws-quant::sparsity prunes 2:4; matrices with that pattern go to the device in a 22-byte block with their own kernels (WGSL, CUDA, HIP), half the multiplications; no use of the vendors' sparse tensor cores, no speed measured on hardware |

## Implemented (93)

| # | Lever | Layer | Research class | Where / what is missing |
|---:|---|---|---|---|
| 1 | Speculative-decoding auto-pairs | Speculation | Core | ws-spec::portfolio scores drafting methods; ws-runtime::engine drafts with n-grams, a second stored model (--draft-model), early exit, look-ahead or trained heads and adapts the length; --draft-model auto picks the largest stored model with the same tokens and at most a third of the size. The catalogue does not list pairs, and no acceptance rates come from the swarm |
| 4 | Self-speculative / early-exit decoding | Speculation | Conditional | ws-runtime::engine ModelLm::early_exit, --early-exit DEPTH in run and serve: drafts with the model's own early layers, checked by the rest (exactness tested); no trained exit heads |
| 5 | N-gram / prompt-lookup speculation | Speculation | External | ws-spec::draft::NgramDrafter |
| 6 | Quant-ladder resident solver | Quantization | Core | ws-infer::planner + ws-quant::alloc |
| 7 | Derived quantization from canonical packs | Quantization | Conditional | ws-cli quantize, ws-quant::formats |
| 8 | Quantize while streaming tensor groups | Quantization | Research | ws-quant::pipeline (bounded, order-preserving fetch→quantize workers) + ws-quant::derive cost model |
| 9 | Break-even fetch-vs-derive planner | Quantization | Core | ws-quant::derive |
| 10 | Sensitivity-aware mixed precision | Quantization | Core | ws-quant::alloc (exact DP) + quantize --budget |
| 14 | Continuous batching and chunked prefill | Orchestration | External | ws-runtime::batch (continuous batching, bounded chunked prefill, one weight pass per step) serving ws-runtime::server |
| 15 | Workload-aware request scheduling | Orchestration | Core | ws-workflow::sched decides admission and prompt slices in ws-runtime::batch (--itl-target-ms, --ttft-target-ms, service_tier batch) |
| 16 | Joint model+draft+adapter resident-set solver | Memory | Core | ws-workflow::residency solves which served models stay loaded (ws-runtime::fleet, serve --also, --model-memory); drafts are loaded with their model, not solved for separately |
| 17 | Model/device topology mapping | Hardware | Core | ws-infer::topology in probe and plan (nvidia-smi matrix, NUMA lists, best GPU group); tested on recorded listings, no multi-GPU machine was available |
| 19 | RAM/NVMe/VRAM deadline-aware cache | Memory | Core | ws-store tiers + ws-provider scheduler + ws-moe::cache |
| 20 | Route-conditioned expert cache | Moe | Core | ws-moe::cache (GDSF) |
| 21 | Population expert-popularity prior | Moe | Unique | ws-telemetry::aggregate::UsageBook over the swarm (node --share-measurements): per-layer use of experts, one vote per node, median, noise, at least five reporters; ws-runtime::loader::StreamedExperts starts from it when a model has no local history |
| 22 | Live router-stat feedback | Moe | Core | ws-moe::predict (Ensemble::observe) |
| 23 | Cross-layer expert prediction | Moe | External | ws-moe::predict::TransitionModel |
| 24 | Hidden-state route predictor | Moe | Research | ws-moe::hidden inside ws-moe::controller, fed with router inputs by ws-runtime::loader::StreamedExperts; accuracy on a real mixture unmeasured |
| 25 | Draft-to-target route predictor | Moe | Research | ws-moe::token_route inside ws-moe::controller, told the pending and drafted tokens before each pass; accuracy on a real mixture unmeasured |
| 26 | Batch prefill route census | Moe | Core | ws-moe::census in ws-runtime::loader::StreamedExperts: each layer's experts counted once per pass and missing ones read together |
| 27 | Prefill-chasing expert prefetch | Moe | Conditional | ws-moe::prefetch plans reads for the next expert layer from measured read speed and layer time (ws-runtime::loader::StreamedExperts) |
| 28 | Decode lookahead / generate-ahead | Moe | Conditional | ws-moe::controller: experts of the next layer, of drafted tokens and, after the last layer, of the guessed next token are read ahead; the guess counts as much as such guesses were right |
| 29 | Cross-request expert aggregation | Moe | Core | batched requests route in one pass, so ws-moe::census merges their demand and each expert is read and run once |
| 30 | Hot-expert replication | Network | Core | ws-swarm::swarm upkeep spreads the most requested chunks (node, hash-verified, budgeted) |
| 31 | Confidence-aware prefetch admission | Moe | Core | ws-moe::prefetch + calibrated predictors |
| 32 | Multi-peer materialization | Network | Core | ws-swarm::source |
| 33 | Deadline-aware hedged fetch | Network | Core | ws-swarm::source (hedging) |
| 35 | Request coalescing | Network | Core | ws-provider (single-flight) |
| 36 | Tensor/expert-aware chunk grouping | Network | Core | ws-core chunking at tensor boundaries + ws-moe::pack |
| 37 | Topology/locality-aware peer selection | Network | Core | ws-net::peers::rank_near orders holders in ws-swarm::source by shared prefix, measured round trip and speed |
| 38 | LAN shared cache | Network | Core | ws-swarm::lan + LAN source |
| 40 | Multipath/connection-pool optimization | Network | Conditional | QUIC multipath in ws-net::node (`--max-paths`, `--also-at`; library noq, a fork of quinn): several paths per connection, silent ones closed, new ones looked for; connection pool (`--connections-per-peer`). Tested with two limited links between network namespaces, not on real lines |
| 41 | Predictive next-model warming | Workflow | Core | ws-workflow::predict in ws-runtime::fleet: the model that usually comes next is loaded ahead when memory allows (--no-prewarm turns it off) |
| 42 | Staged old-model/new-model handover | Workflow | Core | ws-workflow::handover drives every load and release in ws-runtime::fleet |
| 43 | Model-family deltas | Compression | Conditional | ws-compress::planes::delta_compress + `weightswarm delta` |
| 44 | LoRA/adapter hot-swap | Workflow | Core | ws-workflow::adapters (management and compatibility) + ws-runtime::lora (PEFT adapters applied alongside any base format, validated against the base) |
| 45 | Workflow graph planning | Workflow | Core | serve --workflow FILE (ws-workflow::graph): steps, what follows with which share, how long a step takes, what stays loaded; it starts the learned prediction (ws-workflow::predict) off and pins models in ws-runtime::fleet |
| 46 | Local model import and private manifest | Orchestration | Core | ws-cli import |
| 47 | Lazy local file indexing | Orchestration | Core | ws-store::link (zero-copy) |
| 49 | Performance profiles by hardware/runtime/task | Telemetry | Unique | ws-telemetry::profile |
| 50 | Acceptance-rate telemetry | Telemetry | Unique | ws-swarm submit/fetch with one vote per node, validation and rate limits; the node shares decode speed and time to first token only when asked (--share-measurements) |
| 51 | Benchmark confidence and cohort calibration | Telemetry | Core | ws-telemetry::stats + aggregate |
| 52 | Local route telemetry override | Moe | Core | ws-moe::predict decay + ws-telemetry::aggregate::blend |
| 53 | Adaptive model/quant selection by objective | Orchestration | Core | ws-infer::planner |
| 55 | Expert merging or pruning | Compression | Research | quantize --merge-experts SIMILARITY --drop-experts SHARE (ws-moe::prune): stores one expert for several, with a table of stand-ins the runtime follows; safetensors sources with experts stored one by one; quality on a real mixture not measured |
| 56 | Low-rank or compressed fine-tune deltas | Compression | Conditional | delta lora (ws-quant::lowrank) turns a fine-tune into a low-rank adapter that run, serve and check apply |
| 57 | Local RAM compression | Memory | Conditional | --compressed-ram: ws-store::ram keeps chunks compressed (ws-compress byte planes) where that pays; quantized weights hardly compress |
| 60 | Prefetch + transform + materialize pipeline | Quantization | Research | ws-quant::pipeline overlaps fetch, transform and delivery; ws-runtime::loader::StreamedLayers fetches layers ahead of compute |
| 61 | Model metadata and tokenizer warm-up | Kernel | Core | tokenizer and metadata load in parallel with the weights (ws-runtime loader) |
| 63 | Per-task adapter routing | Workflow | Core | ws-workflow::adapters in ws-runtime::fleet: serve --adapter-as NAME=ADAPTER, chosen by the request's model name |
| 64 | Local energy/thermal-aware optimization | Orchestration | Core | --tune-threads energy chooses thread counts by joules per token (ws-runtime::pace, ws-infer::energy) and --max-temperature takes cores away while the processor is hot (ws-infer::thermal); both tested on fabricated sensor trees, as the development machine has neither counters nor sensors |
| 65 | Automatic fallback to origin/local cache | Network | Core | ws-swarm::sync: the network first, a model's place of origin only for what no node has |
| 66 | KV-cache reuse across identical prefixes | Kv | External | ws-runtime::engine prefix reuse and the server's engine pool |
| 67 | Quantized KV cache | Kv | External | ws-runtime::kv (Q8_0 KV cache with rollback) + ws-kv::quant planning |
| 69 | Mid-session precision replacement | Quantization | Research | ws-runtime::precision: layers re-read in a better format and swapped atomically while serving (`--upgrade-precision`); embedding/output and MoE experts keep their load format; KV already cached keeps the old precision |
| 71 | Balanced multi-objective execution profiles | Orchestration | Core | ws-infer::profiles |
| 72 | Joint model–quant–backend–kernel planner | Orchestration | Core | ws-infer::planner ranks model, format, backend and drafting together and prefers local measurements over its estimates |
| 73 | Prebuilt Q4-vs-Q4 tournament | Quantization | Core | compete (ws-quant::tournament): stored variants of a model on the same text, by KL divergence, size and speed, with limits |
| 74 | Effective-BPE and same-memory-budget quant search | Quantization | Core | ws-quant::formats + alloc |
| 76 | Quantization–kernel co-design | Quantization | Core | ws-quant::prepack and int8 kernels read the stored blocks directly on the CPU; ws-gpu kernels do on the device (software device only so far) |
| 77 | Backend-specific prepacked quant artifacts | Quantization | Core | ws-quant::prepack: Q8_0 and Q4_0 rearranged at load for this CPU's kernels (--prepack); files stay in the standard layout |
| 79 | Per-layer/per-tensor/per-expert sensitivity allocation | Quantization | Core | ws-quant::alloc |
| 80 | Nested base-plus-refinement weights | Moe | Research | quantize --refine stores experts as base and refinement; ws-runtime::loader::StreamedExperts runs the base and adds refinements within half the expert budget |
| 82 | Complete contiguous (layer, expert) ExecutionPack | Moe | Core | ws-moe::pack |
| 83 | Aligned direct I/O into pinned host buffers | Moe | Core | ws-moe::pack (O_DIRECT, aligned buffers); pinning needs a GPU runtime |
| 85 | Cross-layer/next-layer expert delivery overlap | Moe | Research | ws-runtime::loader::StreamedExperts reads the next expert layer while the current one computes |
| 86 | Confidence/cost-aware expert prefetch | Moe | Core | ws-moe::prefetch |
| 87 | Domain-specific routing tables/prototypes | Moe | Research | ws-moe::domain inside ws-moe::controller, one of five blended predictors |
| 88 | Cross-request expert demand union | Moe | Core | see 26 and 29: one census per layer and pass over all requests in the batch (ws-moe::census) |
| 89 | Demand-weighted hot expert replication | Network | Core | ws-swarm::swarm upkeep: requests are counted with decay and the most wanted chunks copied to more peers |
| 90 | Per-expert adaptive precision | Moe | Research | --expert-low-precision and nested checkpoints: ws-moe::precision picks which experts run at full precision by gate weight and error per byte |
| 93 | DSpark-style confidence-adaptive verification | Speculation | External | ws-spec::adaptive sets the draft length from acceptance and measured cost in every speculative engine and per sequence in ws-runtime::batch |
| 95 | N-gram and suffix speculation | Speculation | External | ws-spec::draft::NgramDrafter |
| 96 | Dynamic speculative method selection | Speculation | Core | ws-spec::portfolio::select |
| 97 | Target hidden-state/KV feature interface for draft and route predictor | Speculation | Research | ws-runtime::Model::forward_hidden |
| 100 | Prefill/decode-specific kernel and scheduling profiles | Kernel | Core | ws-runtime::batch bounds prompt slices beside running streams, the packed kernels work on 16 rows by many columns in prompts, and --tune-threads gives prompts and single tokens their own thread counts (ws-runtime::pace) |
| 102 | Local KV/prefix-cache bridge | Kv | Core | serve --kv-cache: ws-kv::cache shares finished context between requests with the same salt in ws-runtime::batch |
| 103 | Hierarchical KV residency and adaptive prefix eviction | Kv | Core | ws-kv::cache with memory and disk tiers (serve --kv-cache, --kv-cache-disk), evicting by value |
| 104 | Per-layer K/V mixed-precision quantization | Kv | Conditional | --kv plan:SIZE: ws-kv::quant::plan_layers measures every layer on the prompt and gives each its own format within a size |
| 106 | Multi-instance/local-workgroup KV residency | Kv | Research | serve --kv-group: ws-kv::workgroup decides, ws-runtime::workgroup fetches finished context from another member over an encrypted LAN connection; two processes on one machine: a 2069-token prompt answered in 0.42 s against 3.36 s |
| 107 | Model cascade / specialist router | Workflow | Research | serve --cascade SMALL,LARGE: ws-infer::cascade escalates by confidence and can recalibrate its threshold while serving |
| 108 | Context compaction and prompt reuse | Kv | Conditional | prefix reuse in ws-runtime::engine and the server; serve --compact-context (ws-runtime::compact) replaces the oldest messages of a chat that outgrew the window by the user's own short messages and a summary by the model |
| 109 | CPU BitNet-specific execution | Kernel | Conditional | BitNet checkpoints (packed, rounded at load, or float) run through ws-quant::ternary::BitMatrix: two-bit weights with int8 inputs, AVX2; bitnet-b1.58-2B-4T agrees with transformers within that model's own rounding noise |
| 110 | Architecture-specific attention/SSM/MLA/sparse dispatch | Kernel | Core | ws-runtime dispatches by configuration: grouped, sliding, gated and latent (DeepSeek) attention, Mamba, Mamba-2 and the Granite 4, Bamba, Falcon-H1 and Jamba hybrids, BitNet, encoders, LLaVA vision towers, Whisper |
| 111 | Topology-aware local multi-GPU placement | Hardware | Core | plan splits layers over the GPUs found (ws-infer::multigpu, ws-infer::topology) and prints which device gets which layers; no multi-GPU machine was available, and the native engine uses one device |
| 112 | Execution Capsules | Orchestration | Core | ws-foundry::capsule |
| 113 | Precision-refinement cache admission | Moe | Research | ws-moe::precision keeps the refinements worth most per byte within the budget (ws-runtime::loader::StreamedExperts) |
| 114 | Per-request speculative confidence calibration | Speculation | Core | ws-spec::adaptive per sequence in ws-runtime::batch |
| 115 | Cache-aware batch admission and SLO scheduler | Orchestration | Core | ws-workflow::sched counts only what the cache does not already hold when it slices prompts (ws-runtime::batch) |
| 117 | Activation sparsity / conditional compute | Compression | Research | --ffn-drop: ws-quant::activation silences weak blocks and the packed kernels skip silent ones; on Gemma 3 270M it saved no time and changed the output |
| 118 | Architecture-specific sparse/MLA/SSM attention dispatch | Kernel | Conditional | see 110: latent attention over a compressed cache, state-space and hybrid layers in ws-runtime |
| 119 | Quant source-lineage and no-double-quant guard | Quantization | Core | ws-cli quantize refuses quantized sources and records a Variant relation |
| 120 | Quant artifact kernel-fit validator | Quantization | Core | compete rejects variants that are slower or worse than another (ws-quant::tournament), measured on this machine |

## Out of scope (2)

| # | Lever | Layer | Research class | Where / what is missing |
|---:|---|---|---|---|
| 68 | Remote token generation / layer splitting | Orchestration | NonGoal | inference stays local by design |
| 70 | Peer-side model execution | Orchestration | NonGoal | inference stays local by design |

