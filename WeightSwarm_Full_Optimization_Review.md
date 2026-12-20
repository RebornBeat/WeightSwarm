# WeightSwarm — Full Optimization Review and Breakthrough Opportunity Map

> **REVISION 2 — Full local-inference acceleration, current competitive landscape, and prebuilt-quantization-vs-prebuilt-quantization review**  
> **Updated:** December 20, 2026  
> **Preservation:** The complete original Review v1 follows below without deletion or omission. This revision appends a new research and architecture addendum after the original Section 24. The original WeightSwarm v2.2 and Inference Layer v1.1 source documents remain unchanged.  
> **Research status:** Unlike the original Review v1, this addendum includes external research checked on December 20, 2026. Published figures below are attributed to their respective authors and experimental conditions; they are not WeightSwarm measurements.

**Revision 2 executive direction:** WeightSwarm should evolve from a weight-delivery system with an inference advisor into a **profile-driven, multi-objective inference optimization and execution system**. It should be able to select and coordinate backend, kernels, weight representation, quantization, speculative method, MoE expert layout, precision residency, KV policy, memory placement, and workload scheduling. The original system architecture remains the asset fabric and local control plane; this addendum defines how to make the local execution path itself more competitive.

---

# WeightSwarm — Full Optimization Review and Breakthrough Opportunity Map

**Document type:** Independent architecture review and optimization capture  
**Baseline reviewed:** `WeightSwarm — Full Technical Documentation v2.2` and `WeightSwarm Inference Layer — Technical Design v1.1`  
**Review date:** December 20, 2026  
**Scope:** Full system, all user tiers, local-model users, swarm users, runtime acceleration, data delivery, storage, telemetry, orchestration, and future research directions  
**Status:** Review artifact — not an update to either baseline design  
**Research constraint:** No web search or external verification was performed for this review. Research names and quantitative claims are repeated only as they appear in the supplied documents, and are not independently revalidated here.

---

## 0. Executive conclusion

WeightSwarm already has a strong and unusually broad architecture. Its central idea is not merely “BitTorrent for model files.” It is a **content-addressed weight fabric, coupled to a local inference control plane and a population-scale measurement network**. That combination creates benefits for users who do not want full local model copies, users who already own local models, low-memory systems, high-end multi-GPU systems, and workflows that switch between several models.

The current design has captured most of the obvious first-order levers. The next round of work should not simply add more names to the existing twenty-row acceleration matrix. It should correct several assumptions, introduce a more rigorous control architecture, and expand into areas that are not yet represented as first-class engines.

### 0.1 What is genuinely differentiated

The strongest WeightSwarm-specific advantages are architectural combinations:

1. **One verified content-addressed weight graph** can serve swarm-hosted, locally imported, LAN-cached, and derived model assets.
2. **The swarm can be both a storage network and a measurement network.** Population-level observations can improve cold-start choices for speculative pairs, MoE expert caching, model/quant selection, and hardware-specific execution profiles.
3. **The same runtime advisor can supervise local and remote weight movement.** A local user can benefit from better scheduling and cache policy without adopting swarm distribution.
4. **Weights, variants, adapters, draft models, and expert groups can be treated as schedulable artifacts** rather than disconnected files.
5. **Model acquisition, configuration, and workflow orchestration can be optimized together.** The system can prepare the target model, select the right quantization, warm a draft pair, stage experts, and reserve a multi-model resident set before the user needs it.

The unique value is therefore less likely to be a brand-new compression algorithm or a brand-new decoding algorithm. It is the **joint optimizer and asset network that coordinates methods which are normally implemented in separate products and runtimes**.

### 0.2 What has not been demonstrated

The supplied designs do not demonstrate that WeightSwarm is already faster than the best local NVMe streamer, the best inference runtime, or the best speculative decoder. Nor do they establish that it beats those systems on every workload.

The distinction matters:

- WeightSwarm can plausibly beat a **single-origin download** when several peers contribute useful aggregate bandwidth and the receiving link is not already saturated.
- It can plausibly beat **blind or poorly scheduled offload** when its prefetch advisor has better signals and enough time to act.
- It can improve **resident-model decode** when a compatible speculative pair or another runtime-level optimization produces a real gain.
- It cannot make a cold WAN link behave like GPU HBM, and it cannot accelerate a fully resident dense decode loop merely by changing where the weights are catalogued.
- Its EAGLE/Medusa-class decoding, expert prediction, delta encoding, and storage streaming are integrations or combinations of techniques that already exist in the research and systems landscape described by the supplied documents. The WeightSwarm-specific contribution must be measured as the improvement from coordination, availability, data, and orchestration.

The right claim today is: **WeightSwarm has a credible architecture for combining weight availability, runtime optimization, and population-derived control signals. It has not yet established a measured inference-speed breakthrough.**

### 0.3 Most important corrections to make in the architecture

| Existing idea or claim | Review finding | Recommended disposition |
|---|---|---|
| “Derived quantization is cheap compute” | Sometimes true, sometimes false. It depends on whether the canonical source is already local, the target size, available compute, quantization method, and whether the conversion competes with inference. | Keep E1b, but make it a measured break-even decision, not a default fast path. |
| “Prefill is slower per token, so the network has more time” | Workload-dependent. Large batched prefill can be extremely compute-efficient; the router decisions may arrive in layer-wise batches. | Keep prefill-aware prefetch, but model actual layer/batch timelines instead of assuming prefill always gives more slack. |
| “Draft tokens imply target-model expert routes” | Not generally true. Token identity does not determine target hidden states or router logits. | Replace with a trained/calibrated target-route predictor or partial target-side routing computation. Treat this as experimental. |
| “Pointer swap means near-zero model swap” | A manifest pointer is not a complete runtime transition. Memory allocation, tensor readiness, kernels, graph capture, synchronization, and backend state still matter. | Use a staged handover with explicit residency and readiness conditions. |
| “No peer holds a complete model” | Erasure coding can avoid requiring a full-model copy, but it does not cryptographically prevent an adversary from collecting enough fragments to reconstruct an open model. | Describe this as a placement/operational invariant, not a confidentiality guarantee. |
| “Many peers means aggregate bandwidth” | Only when peer upload capacity, network paths, receiver downlink, disk, CPU, and coding overhead permit it. | Model effective goodput and tail latency; use adaptive replication and hedged requests. |
| “Zero-copy end-to-end” | Zero-copy is conditional. QUIC buffers, disk writes, page cache, pinning, tensor layout, and H2D staging can still force copies. | Define measurable copy paths and supported hardware/runtime combinations. |
| “Local import accelerates any already-local model” | It can help streamed/offloaded models. It does not inherently accelerate a model already fully resident in VRAM. | Add a no-interception fast path and separate resident-runtime optimization mode. |
| “A swarm popularity prior is a better predictor” | It is useful for cold start, but can be stale, task-mismatched, poisoned, or unrepresentative. | Treat it as a calibrated prior that local router observations rapidly override. |
| “All users can be faster” | All users can receive useful optimization, but not all can receive higher steady-state tok/s on every workload. | Define user benefits by mode: decode speed, stall reduction, TTFT, model availability, switching, or workflow throughput. |

### 0.4 Highest-value next breakthroughs to pursue

The strongest additions are:

1. **A unified multi-objective runtime optimizer** that chooses model, quant, draft pair, cache allocation, batch strategy, adapter set, and execution backend jointly.
2. **An adaptive, expert-aware memory hierarchy** with route-conditioned caching, cross-request aggregation, hot-expert replication, and a measured prefetch controller.
3. **A real resident-model acceleration track** combining speculative decoding, runtime/kernel tuning, compiled execution profiles, and draft-pair generation/selection.
4. **A quantization break-even engine** that chooses between fetch, local derive, streaming derive, LAN reuse, and already-cached variants.
5. **A tensor/expert-aware transport protocol** with adaptive replication, hedged retrieval, request coalescing, topology-aware placement, and separate hot-object policy.
6. **A benchmark and telemetry fabric that reports confidence, variance, workload conditions, and quality—not just median tokens/s.**
7. **A staged model handover system** that keeps the old model productive while preparing the new one and knows when true no-pause switching is physically possible.
8. **A local-first import system** that indexes existing files lazily and only takes control of data movement where it can demonstrate an advantage.

---

## 1. What WeightSwarm is optimizing

The current documents sometimes group different benefits under “speed.” These should be separated because the mechanisms and limits are different.

### 1.1 Six independent optimization objectives

| Objective | User-visible question | Primary mechanisms |
|---|---|---|
| **Inference throughput** | How many output tokens per second can the active model produce? | Speculative decoding, optimized kernels, quantization, batch scheduling, resident execution |
| **Per-token latency** | How long does each token take, especially p95/p99? | Resident hot sets, fewer cache misses, route prediction, low-latency local paths |
| **Time to first token (TTFT)** | How quickly can a selected model start responding? | Predictive materialization, prompt-shape loading, layer/ expert prefetch, local caches |
| **Model transition time** | How long until another model or adapter is ready? | Pinned resident sets, staged handover, deltas, adapters, predictive orchestration |
| **Model capability per device** | Can this device run a model it could not otherwise fit? | Quantization, MoE offload, tiered memory, streaming, model selection |
| **Workflow throughput** | How much useful work can a multi-model workflow finish per minute? | Set-level planning, continuous batching, model/draft residency, adapter routing, prewarming |

These objectives can conflict. A draft model can increase per-request latency on a low-end device even when it raises throughput on a fast GPU. Prefetch can lower TTFT but waste bandwidth. A larger resident set can reduce switch time while reducing memory available for KV cache and active weights. A smaller quant can raise raw token rate but reduce output quality.

WeightSwarm needs a controller that optimizes a **declared objective under constraints**, not a universal “fastest configuration.”

### 1.2 Required objective profiles

The optimizer should support at least these profiles:

- **Interactive latency:** minimize TTFT and p95 inter-token latency.
- **Maximum single-stream speed:** maximize decoded tok/s for one request.
- **Maximum aggregate throughput:** maximize completed tokens across concurrent requests.
- **Quality-constrained speed:** maximize throughput subject to a quality/fidelity floor.
- **Memory-constrained capability:** run the largest acceptable model with bounded stalls.
- **Workflow completion:** minimize total wall-clock time across a known sequence of models and adapters.
- **Efficiency:** minimize energy, heat, network use, and storage churn per useful output token.

A user can choose a profile. The system can also recommend one, but it should not silently trade output quality or privacy for speed.

---

## 2. User modes: the complete operating model

The design should formally distinguish these modes. “Local import” is not one uniform state.

### Mode A — Fully resident local model

All required model weights are already resident in VRAM or unified memory. The network is not on the inference hot path.

**What can improve:** speculative decoding, draft selection, kernel/backend selection, graph capture, quant choice, batch scheduling, adapter handling, and memory planning.

**What cannot improve merely through WeightSwarm:** the underlying dense model’s raw matmul throughput. A catalog pointer, peer network, or prefetcher does not accelerate a resident tensor already being consumed by the GPU.

This is the strongest test of whether WeightSwarm's inference layer is a real runtime optimizer rather than only a distribution client.

### Mode B — Local model, memory-oversubscribed

The complete model exists on local disk or another local storage tier, but not all weights fit in VRAM/RAM.

**What can improve:** advisor-driven read ordering, expert/layer prefetch, cache admission, local NVMe/RAM/VRAM scheduling, quantization, CPU/GPU placement, and speculative decoding.

**Important condition:** WeightSwarm must beat the runtime's existing mmap, page-cache, SSD-streaming, and expert-cache behavior. Merely wrapping file access is not an improvement.

### Mode C — Swarm model, cold start

The selected model is not present locally. WeightSwarm must discover and fetch the relevant assets.

**What can improve:** source aggregation, placement, request coalescing, prompt-shape ordering, staged transfer, early loading, and background materialization.

**Hard limit:** the client’s downlink and the available source bandwidth bound cold transfer. A P2P swarm cannot exceed the receiver’s physical ingress capacity.

### Mode D — Swarm model, warm or partially warm

Some chunks, tensors, experts, variants, adapters, or draft assets already exist locally or on the LAN.

**What can improve:** cache-aware planning, hit-rate-aware TTFT, delta transfer, staged swaps, and reuse of already-materialized data.

This is where the architecture can produce the best repeated-use experience.

### Mode E — MoE model, oversubscribed

Shared weights and a subset of experts fit locally, while the remaining expert pool is staged across RAM, NVMe, LAN, or swarm tiers.

**What can improve:** expert prediction, batch route aggregation, hot-expert caching, prefetch, replication of popular experts, and speculative/route-prediction cooperation.

**Hard limit:** if the active expert weights are repeatedly absent from local tiers, network bytes and miss latency impose a bound. E3 can reduce the frequency of misses; it cannot make WAN access equivalent to HBM.

### Mode F — Multi-model workflow

The user or agent repeatedly switches among a router, planner, coder, verifier, draft model, embedding model, and task adapters.

**What can improve:** set-level memory planning, predictive warm-up, adapters, model deltas, multi-model residency, and keeping the current task productive while preparing the next.

This mode may produce a much larger human-visible gain than a narrow single-model tokens/second metric.

### Mode G — Pure-local import

The user imports a model into WeightSwarm's private local graph and disables networking.

**What can improve:** local cache management, model introspection, variant derivation, local routing statistics, runtime recommendations, and workflow orchestration.

**What must not happen:** the import shim should not add overhead to a fully resident model or replace a runtime's better native path without a measured win.

### Mode H — Hybrid local + swarm

The user keeps their own models and also opts into catalog variants, draft pairs, expert priors, deltas, and LAN sharing.

This is likely the broadest adoption path: the user does not have to surrender local model ownership to gain the swarm's complements.

---

## 3. The quantization question: is local derivation slower than network delivery?

**There is no universal answer. Local derivation can be faster, but fetching a published target quant will often be faster when the canonical source is not already local.** The current design should not state that quantization is simply “cheap compute” without a measured decision model.

### 3.1 Compare complete paths, not just conversion time

For a target quantized pack, compare:

**Path 1 — Fetch published target quant**

`T_fetch = T_lookup + S_target / R_effective + T_verify + T_decode/decompress + T_write + T_runtime_prepare`

**Path 2 — Derive from an already-local canonical source**

`T_derive = T_source_read + T_quantize + T_validate + T_target_write + T_runtime_prepare`

**Path 3 — Fetch canonical source, then derive**

`T_fetch+derive = T_lookup + S_canonical / R_effective + T_verify + T_quantize + T_target_write + T_runtime_prepare`

**Path 4 — Stream canonical tensors and quantize in-flight**

`T_stream-derive = per-tensor fetch/verify/quantize/write pipeline + synchronization and backpressure costs`

**Path 5 — Reuse an existing target variant**

`T_reuse ≈ cache lookup + validation + runtime handoff`

Path 5 should win whenever a valid compatible target is already resident or cached.

### 3.2 When local derivation wins

Local derivation is attractive when:

- The high-precision canonical pack is already local, pinned, or already being read for another reason.
- The target quant is not published, is poorly replicated, or is expensive to fetch over a slow/congested link.
- CPU/GPU resources are idle or quantization can run on an otherwise underused device.
- The target can be generated once and reused for many later sessions.
- The device needs a custom mixed-precision layout tailored to its memory budget.
- A LAN peer has already derived the exact target and can share the result.
- A model family has many requested precision points and storing every one in the swarm would waste substantial storage.

### 3.3 When network delivery wins

Fetching a published target quant is likely better when:

- The target quant is already popular and well replicated.
- The target pack is much smaller than the canonical source.
- The canonical source must first be downloaded.
- The device is CPU-bound, thermally constrained, battery-powered, or already busy with inference.
- Quantization requires calibration, importance data, or a more expensive algorithm.
- The target is needed immediately and cannot be derived before the first request.
- A LAN or fast multi-peer source can deliver the target faster than the local conversion pipeline.

### 3.4 Quantization is not one uniform conversion

“Any bit-width” is too broad unless the artifact format and quantizer are specified. Different quantization families have different requirements:

- Some schemes are straightforward blockwise conversions from a high-precision tensor.
- Some use calibration data or activation statistics.
- Some use importance matrices or sensitivity-aware allocation.
- Some depend on group size, tensor layout, architecture-specific conventions, or a specific kernel implementation.
- Some low-bit formats are not interchangeable even if they have similar nominal bit widths.
- A lower-bit output is not a lossless reconstruction of the canonical source.

The derivation manifest must therefore identify the exact algorithm, version, calibration profile, group/block settings, tensor exceptions, rounding behavior, and output hash.

### 3.5 Replace E1b's blanket rule with a derivation planner

The E1b planner should estimate the five paths above and select the fastest acceptable option subject to:

- memory headroom,
- CPU/GPU availability,
- network goodput,
- expected reuse count,
- output-quality floor,
- target runtime/kernel support,
- power/thermal state,
- whether the derived asset can be shared on the same LAN.

The planner should also support **incremental derivation**: fetch a tensor or expert group, verify it, quantize it, validate its metadata, then place it into the target cache. This may reduce peak storage and first-use latency. It is not automatically faster; the quantizer can become the bottleneck.

### 3.6 Add a local derivation cache and derivation lineage

A derived object should be keyed by:

`canonical_root + quantizer_id/version + quantization_profile + calibration_profile + tensor-layout version + runtime compatibility tag`

This allows deterministic reuse when the conversion is reproducible. Derived packs should be:

- private by default;
- reusable locally;
- LAN-shareable only with user consent and a trusted local policy;
- publishable to the wider swarm only through an explicit validation and curation path;
- traceable back to the signed canonical source and derivation procedure.

### 3.7 Recommendation

Keep E1b, but redefine it as **adaptive quantization materialization** rather than “derive-anywhere.” The system should normally use an already-cached target variant, then a published target quant, then an already-local canonical source for derivation. Fetch-canonical-then-derive should only win when the target is absent and the measured path predicts an advantage.

---

## 4. Resident-model acceleration: the missing independent track

The current design correctly says that a fully resident dense model is hardware-bound when no speculative pair is active. This is an important truth, but the architecture should not stop at E2. It should create an explicit **resident execution optimization engine**.

### 4.1 E2 remains the most direct resident-model lever

Continue to catalog and automatically evaluate:

- EAGLE-family draft heads and draft models;
- Medusa-style multiple prediction heads;
- parallel speculative drafters;
- self-speculative or early-exit configurations where supported;
- n-gram / prompt-lookup speculation for workloads where repeated text makes it effective;
- model-specific distilled draft models;
- task-class and hardware-class-specific pairs.

Pair selection must optimize net gain, not acceptance rate alone. A high acceptance rate can still lose if the draft pass is expensive, memory-bound, poorly fused, or causes cache contention.

A pair is eligible only when:

`expected verifier work saved > draft compute + verification overhead + memory pressure + synchronization cost`

Measure:
- accepted tokens per verification step;
- draft time;
- target verification time;
- average accepted span;
- p50/p95 inter-token latency;
- total throughput at the selected batch/concurrency;
- quality and exactness requirements.

The solver must be free to select **no speculative pair**.

### 4.2 New E4 — runtime/backend/kernel optimizer

The runtime optimizer should benchmark and select among supported local execution paths:

- attention and matmul backends;
- quantized kernels compatible with the selected weight format;
- tensor layouts and packing choices;
- fused operations;
- graph capture / replay where beneficial;
- CPU thread count, affinity, NUMA placement, and GPU offload split;
- multi-GPU tensor/pipeline placement;
- batch and microbatch sizes;
- prefill chunk size;
- decode scheduling policy.

This is not a claim that WeightSwarm invents those kernels. Its differentiated role is to **catalog compatibility, benchmark outcomes, and apply a per-device profile automatically**.

Do not download executable kernel blobs from untrusted peers. Share benchmark data and configuration profiles; compile or validate code locally, or use trusted signed runtime packages.

### 4.3 New E5 — runtime warm-state cache

A model can be “loaded” while important runtime preparation is still cold. Track and optionally prewarm:

- model metadata and tensor maps;
- backend selection;
- kernel compilation caches;
- graph-capture artifacts;
- memory pools and pinned buffers;
- tokenizer and vocabulary structures;
- adapter metadata;
- draft model state.

Where supported by the backend, cache or rebuild these artifacts per exact runtime, driver, device, and model hash. A compiled engine is not universally portable: driver, GPU architecture, library version, and kernel configuration can invalidate it.

### 4.4 New E6 — workload scheduler and batching advisor

For concurrent workloads, optimize:
- continuous batching;
- chunked prefill;
- request admission;
- prefill/decode interference;
- batch grouping by model, adapter, and expert locality;
- fairness and latency targets;
- scheduling while another model is warming.

This can increase total completed work even if one request's latency does not improve. It must be reported as throughput or workflow gain, not single-stream tok/s.

### 4.5 New E7 — joint resident-set optimizer

The existing set-level E1 idea should become a formal solver over the complete memory budget:

`VRAM + unified memory + pinned RAM + ordinary RAM + local NVMe + LAN cache + swarm`

The solver jointly budgets:
- target model weights;
- draft model or prediction heads;
- active adapters;
- hot MoE experts;
- shared layers;
- activations and workspaces;
- runtime/graph state;
- user concurrency and KV-cache headroom (the KV cache remains runtime-owned and is not a WeightSwarm feature).

A model that fits by itself may not fit when its draft, adapter, and required runtime workspaces are included. The optimizer must solve the set, not each artifact in isolation.

---

## 5. MoE acceleration: make expert prediction a full control system

E3 is one of the most promising WeightSwarm-specific paths because the network can provide a cold-start prior and the runtime can provide exact live routing observations. The current design should evolve from a “popularity prefetcher” into a **multi-signal expert residency controller**.

### 5.1 Separate three types of routing information

1. **Population prior:** aggregate historical expert frequencies for a compatible model/task/workload cohort. Useful before local observations exist.
2. **Local runtime observation:** exact experts selected by the current model's router for tokens already evaluated. This is authoritative for those tokens.
3. **Prediction:** estimates of future expert selections, derived from hidden states, cross-layer signals, draft/target predictors, or learned conditional models. This is probabilistic and must carry confidence.

These are not interchangeable. The population prior should never override exact runtime routing.

### 5.2 Correct the draft-token routing assumption

A draft model generating a candidate token sequence does **not** generally reveal which experts the target MoE will choose. The target's routing depends on its own layer hidden states and router parameters. The same token IDs can lead to different hidden states and routes in different models.

The promising design is not “draft tokens directly imply target experts.” It is one of:

- a predictor trained to estimate target expert routes from draft-side states and token/context features;
- a small target-specific routing head that predicts expert probabilities cheaply;
- partial target execution that calculates routing decisions earlier than full expert execution;
- a cross-layer predictor that uses a layer's available hidden states to prefetch likely experts for a later layer;
- a confidence-gated combination of these with population priors.

This is a real research opportunity. It should be experimental until route-prediction accuracy and end-to-end speedup are demonstrated.

### 5.3 Batch-aware prefill route census

During prefill, the runtime often processes many prompt positions as a batch. At each layer, once the router decisions for those positions are available, the runtime can form the union of needed experts for that batch.

A useful pipeline is:

1. Run the layer's shared computation and router.
2. Aggregate expert IDs and their token counts for the whole active batch.
3. Check which experts are already in VRAM/RAM.
4. Prioritize missing experts by deadline, byte size, route probability, and expected reuse.
5. Fetch or stage them while independent work proceeds.
6. Execute the expert portion when all required weights are ready.
7. Feed actual route outcomes back into the cache controller.

This is more precise than assuming a universal “milliseconds per token” prefill window. Large prefill batches can be highly efficient, and the actual overlap depends on batch size, accelerator, model shape, layer schedule, and transfer source.

### 5.4 New E8 — route-conditioned expert cache

Use more than LRU. Candidate admission/eviction features:

- recent expert hits;
- frequency over multiple time windows;
- conditional probability by layer and workload class;
- byte size;
- fetch latency by tier;
- compute time hidden by the next layer;
- probability of reuse within the current request;
- cross-request sharing;
- expert load/compute imbalance;
- cost to evict and reload.

The cache should optimize expected stall avoided per byte of memory occupied. A small popular expert may be worth pinning; a large expert with a high frequency but low criticality may not be.

### 5.5 New E9 — cross-request expert aggregation

In a local server or LAN cluster, multiple requests for the same model may need overlapping experts. The runtime scheduler can group or stagger requests to improve expert reuse.

Potential gains:
- coalesce simultaneous fetch requests for the same expert;
- share one local cached copy across sessions;
- batch tokens that route to the same expert;
- keep hot experts resident across request boundaries;
- prefetch common experts for all requests in a task cohort.

This is a local scheduling win and does not require sending prompts or activations to other peers.

### 5.6 New E10 — hot-expert replication and locality-aware placement

Do not treat all expert weights as equally placed. Use a two-part strategy:

- **Hot head:** replicate popular experts more aggressively, especially on stable LAN peers and reliable high-bandwidth nodes.
- **Cold tail:** erasure-code and distribute less frequently used experts with repair margins.

The population prior can guide the initial placement, while actual demand changes the replication factor. This may reduce tail latency more than merely increasing the number of erasure-coded fragments.

### 5.7 New E11 — confidence-aware prefetch

Every prediction should carry:
- probability;
- deadline;
- expected byte cost;
- cost of a miss;
- expected reuse;
- source tier and estimated completion time.

The advisor should fetch when expected stall cost avoided exceeds the bandwidth, storage, and interference cost. Low-confidence predictions should not evict useful resident weights.

### 5.8 Prefill and decode must have different controllers

**Prefill:** batch-aware route census, expert union, layer-level prefetch, and cross-layer lookahead may offer more predictable windows.

**Decode:** one or a small number of token positions may create a much tighter deadline. Use hot expert residency, high-confidence route prediction, speculative execution only when profitable, and careful batching.

“Generate ahead” can hide misses only when the runtime has a valid way to produce and verify future candidates or to schedule other independent requests. It does not remove the dependency of an autoregressive model on prior accepted tokens. It also may increase memory use and wasted work. Treat it as a schedule with a measured break-even, not a universal miss-hiding switch.

---

## 6. The memory hierarchy should become topology-aware

The current L1–L4 hierarchy is the right foundation. The next design should make each tier explicit and route requests by deadline, topology, and expected access pattern.

### 6.1 Recommended logical tiers

| Tier | Resource | Typical purpose | Primary policy |
|---|---|---|---|
| L0 | GPU registers/shared memory/cache and accelerator-internal state | Kernel-local reuse | Runtime/kernel-owned |
| L1 | VRAM or unified memory | Active model tensors and hottest experts | Pin and schedule |
| L2 | Pinned host RAM | Near-term layer/expert staging | Deadline-aware admission |
| L3 | Local NVMe/SSD | Model hot set and warm expert pool | Predictive cache, read-ahead, eviction |
| L3-LAN | Trusted LAN cache on another host | Shared household/workgroup objects | Content-addressed cache with leases |
| L4 | Regional/nearby swarm peers | Fast cold source and replicated hot objects | Locality-aware peer selection |
| L5 | Remote swarm peers / origin fallback | Cold tail and rare objects | Parallel fetch and repair |

These labels are logical, not a demand that every device implement all tiers. Apple unified memory, discrete GPUs, CPU-only systems, and multi-GPU boxes need different physical mappings.

### 6.2 New E12 — topology and NUMA placement

The optimizer should discover:
- GPU count and architecture;
- VRAM capacity and bandwidth class;
- PCIe generation/width;
- NVLink or other accelerator interconnect topology;
- CPU sockets and NUMA nodes;
- RAM channels and memory bandwidth;
- storage device latency and queue behavior;
- NIC speed and locality;
- whether direct storage/GPU or NIC/GPU paths are actually supported.

A theoretically “zero-copy” path that crosses NUMA sockets or a slow PCIe link may be slower than one deliberate copy into the correct pinned buffer.

### 6.3 New E13 — device-aware tensor placement

For multi-GPU systems, the manifest and runtime should include a placement plan:
- tensor-parallel shards;
- pipeline-stage layers;
- expert placement;
- per-device replicas of shared layers;
- transfer paths between devices;
- required host staging.

Fetch order should follow destination placement so devices can receive their data concurrently and avoid a late synchronization barrier.

### 6.4 New E14 — direct storage and network-to-device paths

Investigate, where hardware and drivers support them:
- GPU-direct storage;
- NIC-to-GPU DMA / RDMA;
- GPUDirect-style receive paths;
- asynchronous NVMe reads into pinned buffers;
- GPU-side decompression or quantized packing;
- accelerator P2P copies.

These are conditional capabilities, not baseline guarantees. Keep a portable fallback and benchmark each path on the actual system.

### 6.5 New E15 — memory expansion and compressed host tiers

Explore:
- memory compression for cold host-resident tensors;
- CXL-attached memory where available;
- pooled local memory devices;
- local RAM compression/decompression;
- selective retention of quantized expert caches.

These could increase the effective local hot set, but decompression latency, memory-controller contention, hardware availability, and kernel compatibility determine whether they help.

---

## 7. Data delivery and P2P network optimizations

The main document already includes QUIC, parallel peer retrieval, DHT lookup, erasure coding, priority lanes, verification, repair, and rebalancing. The next step is to make the data plane aware of model semantics and deadlines without sacrificing the principle that peer nodes do not execute inference.

### 7.1 New N1 — adaptive replication rather than one redundancy profile

The current tier-wide erasure-code examples are illustrative. A fixed `k=150, n=300` style profile can create high fan-out, large coordination overhead, and an unnecessarily large number of fragments to assemble for a small tensor object.

Evaluate smaller stripe-level code profiles and combine them with direct replication:

- hot, latency-critical experts: direct replicas;
- popular model layers: moderate erasure protection plus replicas;
- cold expert tail: stronger space-efficient coding;
- tiny objects such as draft heads and adapters: ordinary replication may be simpler;
- rare, high-value objects: extra repair margin and reserved placements.

The correct code parameters depend on object size, peer count, churn, retrieval fan-out, failure correlation, and repair bandwidth. Select them through simulation, not by one global ratio.

### 7.2 New N2 — deadline-aware hedged retrieval

For a critical tensor or expert:
- start with the best peer;
- if the predicted completion time exceeds the deadline, hedge to another independent peer;
- cancel redundant work once enough verified bytes arrive;
- avoid hedging across correlated peers or the same congested path;
- use erasure-coded fragments only where the expected parallelism beats the overhead.

A hedge should be based on measured tail latency, not simply a fixed timer.

### 7.3 New N3 — request coalescing and chunk scheduling

Coalesce:
- duplicate requests from several runtime sessions;
- adjacent ranges of the same tensor;
- tensor groups needed by one layer;
- expert groups needed by one prefill batch.

The transport should know the difference between a 64 KB generic chunk and an expert tensor whose deadline is one layer away. Chunk size should be selected by request granularity, disk behavior, network RTT, coding overhead, and cache layout.

### 7.4 New N4 — semantic placement

Placement can use the manifest's tensor graph:
- keep shared model layers widely available;
- replicate popular experts by region/LAN;
- colocate sibling fine-tune deltas with their base;
- place draft pairs near the target model's popular peers;
- place adapters near the base model's common serving nodes.

This is a metadata-driven placement optimization, not inference compute on peers.

### 7.5 New N5 — multipath and transport experiments

Explore:
- connection reuse and long-lived QUIC sessions;
- multipath transport where implemented and supported;
- per-peer congestion estimates;
- adaptive peer concurrency;
- network-path diversity;
- request-level prioritization;
- relay fallback for coordination and low-reachability peers;
- upload shaping that protects active inference.

More concurrent connections are not always faster. Too many can increase queueing, loss, CPU overhead, and unfairness. The scheduler should find a per-host concurrency window.

### 7.6 New N6 — regional object indexes

The DHT can be complemented with:
- local manifest indexes;
- peer-capability summaries;
- regional availability summaries;
- probabilistic membership structures;
- short-lived placement leases;
- cached routing tables for hot assets.

This reduces lookup work and helps pick a useful source before the first tensor deadline.

### 7.7 New N7 — robust origin and local fallback

The system should not fail just because the swarm is sparse. Depending on license and curation policy, it can fall back to:
- a publisher/origin endpoint;
- a trusted bootstrap cache;
- a LAN peer;
- an already imported local artifact.

The fallback must be visible in telemetry because a model served mostly from origin is not evidence that the P2P path works.

### 7.8 Important erasure-coding distinction

Erasure coding makes an object recoverable from a sufficient subset of fragments. It does **not** encrypt weights or prevent an adversary from collecting enough pieces. “No peer needs a full model” is a storage architecture property, not a confidentiality guarantee. If the model is open-weight, a determined participant who can retrieve enough fragments can reconstruct it. Do not make a security claim from fragmentation alone.

---

## 8. Compression, model families, and derived artifacts

The existing base/delta, content-defined chunking, lossless compression, quantization ladder, and adapter catalog are useful. This section expands where the current assumptions need more detail.

### 8.1 New C1 — distinguish byte deduplication from semantic similarity

There are at least four distinct cases:

1. **Exact byte identity:** same tensor bytes or same quantized artifact; content addressing deduplicates reliably.
2. **Same tensor after canonical representation:** formats differ, but exact values and canonical encoding can be normalized. This costs conversion and needs a strict canonicalization specification.
3. **Near-identical fine-tunes:** small parameter changes may or may not compress into a small delta.
4. **Related but independently trained models:** semantic similarity does not imply useful byte-level deduplication.

Do not treat all related models as “delta-compressible.”

### 8.2 New C2 — adaptive delta methods

For fine-tunes and model families, compare:
- XOR or byte-level deltas;
- floating-point residuals;
- quantized residuals;
- sparse updates;
- low-rank adapter representation;
- blockwise tensor deltas;
- structured layer deltas;
- direct full-object fallback.

Choose the representation with the smallest total cost after including base dependencies, decode cost, validation, and future retrieval. Some fine-tunes change almost every weight and will not have a small delta. A delta should be abandoned when it is larger or slower than a new object.

### 8.3 New C3 — dependency-aware model graph

Model versions and derived artifacts form a graph. Add:
- explicit parent/base dependencies;
- maximum dependency depth;
- periodic flattening/materialization points;
- retention rules for referenced bases;
- garbage-collection reachability;
- version compatibility;
- deterministic reconstruction checks.

Never allow an efficient delta chain to create a long or fragile load path.

### 8.4 New C4 — mixed-precision allocation by sensitivity and hardware

The E1 solver should select precision per tensor or tensor group under:
- memory budget;
- expected throughput;
- hardware kernel availability;
- model quality constraints;
- task type;
- activation sensitivity;
- output-quality evaluation;
- runtime format support.

Attention, embeddings, normalization, expert matrices, and output layers need not receive the same bit allocation. But the “best” map must be calibrated and measured. A layout that saves bytes but lacks an efficient kernel may run slower.

### 8.5 New C5 — structured sparsity and pruning as optional catalog transformations

Investigate:
- neuron-level sparsity where a runtime can exploit it;
- structured channel/block pruning;
- expert pruning or expert merging;
- low-rank factorization;
- layer dropping or early-exit variants;
- hardware-supported sparse formats.

These can reduce resident bytes and compute. They are not universally safe: unstructured sparsity often fails to accelerate on hardware without matching kernels, and pruning changes model quality. Publish transformations as separate derived artifacts with provenance and quality metadata.

### 8.6 New C6 — stream-to-target materialization

Instead of always downloading a full canonical pack and then creating a derived quant:
- fetch one canonical tensor group;
- verify it;
- transform it using a pinned quantizer;
- validate the result;
- write the target object;
- hand it to the runtime when ready.

The pipeline should overlap network, CPU/GPU conversion, and local write. Use backpressure so quantization does not fill RAM or starve active inference. This is a candidate optimization, not an assumed win.

---

## 9. Workflow acceleration and model transitions

The existing W1–W3 engines are valuable, but the handover state machine needs more explicit invariants.

### 9.1 New W4 — staged model handover

A model switch should progress through states:

1. **Selected:** resolve the target manifest and runtime compatibility.
2. **Planned:** choose quant, draft, adapters, device placement, and memory reservation.
3. **Acquiring:** fetch the target hot set while the old model remains active.
4. **Prepared:** allocate buffers, validate tensors, initialize runtime state, prepare kernels/graph as supported.
5. **Ready:** target can execute without an unplanned cold fetch on its first required path.
6. **Commit:** switch the active session at a safe boundary.
7. **Retire:** release old allocations only after in-flight requests complete.
8. **Reclaim:** evict only assets not pinned by another session.

This is better than describing the transition as a pointer change. A manifest pointer is one component of the commit operation.

### 9.2 No-pause switching is conditional

A true no-pause handover requires at least one of:
- enough memory to hold both old and new active sets;
- spare GPU capacity or a second device;
- an available host/CPU fallback during transition;
- another independent request or model that can use the accelerator while the new target warms.

When the device cannot hold both sets and has one interactive stream, a short synchronization/transition window may be unavoidable. The system can minimize it, not guarantee its elimination.

### 9.3 New W5 — model workflow graph

Represent a workflow as a graph of:
- model nodes;
- draft/target pairs;
- adapters;
- required data and tokenizer assets;
- expected next transitions;
- memory and device constraints;
- dependencies and execution deadlines.

The planner can prewarm the next likely node, but must include prediction confidence and waste cost. User workflow patterns should remain local by default.

### 9.4 New W6 — adapter-first task switching

Where possible, keep one base model resident and switch small adapters per request. This is often a better workflow optimization than swapping the full model. Include:
- adapter compatibility checks;
- rank and target-module metadata;
- multiple adapter batching behavior;
- adapter cache policy;
- task-class performance/quality profiles.

Do not conflate an adapter swap with a quantization/fidelity swap. The former is often a clean task change; the latter changes the numerical representation of the model and should remain session-boundary or restart-based unless the runtime proves a coherent method.

### 9.5 New W7 — workflow speculation

For predictable agentic chains, prepare:
- likely next model;
- likely target quant;
- draft pair;
- common adapter;
- tokenizer and runtime warm state.

If the prediction is wrong, the system should cancel low-priority work and reclaim memory. “Negative load time” means the work was performed before the user asked; it is not negative physical transfer time.

---

## 10. New WeightSwarm inference architecture

The current E1–E3 and W1–W3 components should remain, but the inference layer needs a central decision engine and more explicit service boundaries.

### 10.1 Proposed engines

| Engine | Responsibility | Main outputs |
|---|---|---|
| **E1 — Configuration optimizer** | Select compatible model variant and precision under memory/quality constraints | Variant, mixed-precision map, budget |
| **E1b — Quant materializer** | Compare reuse, fetch, derive, stream-derive, and LAN reuse | Chosen target artifact and provenance |
| **E2 — Speculative pair manager** | Find, attach, benchmark, and disable draft configurations | Target/draft/head pair and expected gain |
| **E3 — MoE route advisor** | Combine population priors, live routes, and learned predictions | Confidence/deadline-scored expert prefetch |
| **E4 — Runtime optimizer** | Tune kernels, backend, graph capture, device placement | Runtime execution profile |
| **E5 — Warm-state manager** | Prepare metadata, kernels, graph, memory pools, tokenizer state | Ready-to-run session state |
| **E6 — Workload scheduler** | Batch, admit, and schedule multi-request work | Request schedule and batch plan |
| **E7 — Resident-set solver** | Jointly allocate memory across models, drafts, adapters, experts, workspaces | Pinned set and eviction plan |
| **E8 — Expert cache controller** | Route-conditioned admission, eviction, pinning, and replication hints | Expert residency plan |
| **E9 — Memory/topology planner** | Map tensors across GPU, RAM, NVMe, LAN, and swarm | Tier/device placement |
| **W1 — Materializer** | Multi-source acquisition | Verified target blocks |
| **W2 — Delta/adapter manager** | Family delta and adapter resolution | Minimal transition artifact |
| **W3 — Workflow orchestrator** | Predictive preparation of next model | Prefetch plan |
| **W4 — Handover coordinator** | Stage/commit/retire model transitions | Safe switch state machine |
| **N1 — Peer/transport planner** | Peer selection, hedging, multipath, request coalescing | Fetch plan |
| **T1 — Telemetry and benchmark plane** | Aggregate measured performance and confidence | Priors and profiles |
| **P1 — Policy and privacy plane** | Consent, contribution, privacy, quality and trust constraints | Allowed actions and service class |

### 10.2 The unified optimizer's objective

The controller should solve a constrained planning problem:

`maximize expected workload utility`

subject to:
- VRAM/RAM/NVMe/LAN capacity;
- network and peer availability;
- output-quality floor;
- runtime and kernel compatibility;
- per-token latency bounds;
- model license and trust policy;
- user privacy settings;
- energy/thermal limits;
- contribution/service-class policy.

A simplified utility can combine:
- expected TTFT;
- expected decode rate;
- p95 stalls;
- workflow completion time;
- output-quality score;
- energy per token;
- bandwidth and storage cost.

The system should expose the reason for a decision: “selected Q4 because it fits resident memory and the measured Q6 profile pages”; “fetched Q5 because deriving from BF16 would delay first token”; “declined EAGLE because draft cost exceeded accepted-token savings.”

### 10.3 Fast-path doctrine

The advisor must not slow down the thing it is trying to optimize.

- If all tensors are already resident and no runtime optimization is enabled, WeightSwarm should not intercept every tensor access.
- Prediction and telemetry work should run off the compute thread.
- The hot path should use lock-minimized queues, preallocated buffers, and bounded message passing.
- A runtime must be able to bypass the advisor and continue safely.
- Every optional engine must have an automatic disable/fallback path when its measured overhead exceeds its benefit.

---

## 11. Measurement network: turn telemetry into a trustworthy asset

The measurement network is one of the strongest differentiators, but “population median” is not enough to select an inference configuration.

### 11.1 New T1 — performance profiles with conditions

A benchmark profile should identify at least:

- exact model root and tensor/quant artifact;
- target and draft model hashes;
- quantizer and format;
- runtime, backend, plugin, and version;
- GPU/CPU class, memory, interconnect, driver, and power mode;
- context length and prompt/output token counts;
- batch size and concurrent request count;
- task or benchmark class;
- cache warmth and local/swarm source condition;
- prefill and decode results separately;
- p50, p90, p95, and variance;
- output-quality or task score;
- measurement confidence and sample count.

“Q4 + EAGLE gives 34 tok/s” is not sufficient without this context.

### 11.2 New T2 — report profiles as distributions

Prefer a distribution or quantiles over one median. A configuration with a good median but a poor p95 may be a bad interactive choice. Report cohort size and confidence intervals. Use minimum cohort thresholds and coarser aggregation for sparse combinations.

### 11.3 New T3 — protect telemetry from poisoning and selection bias

The system must expect:
- fake or manipulated benchmark reports;
- different clock/power limits;
- different kernels and build flags;
- prompt/task mismatch;
- cherry-picked acceptance rates;
- survivor bias from only fast machines reporting;
- model/version mismatch;
- duplicated devices or Sybil identities.

Mitigations:
- reproducible benchmark definitions;
- local verification where practical;
- signed run metadata;
- robust aggregation and outlier analysis;
- cohort stratification;
- confidence levels;
- differential privacy or secure aggregation where appropriate;
- a rule that swarm telemetry is a prior, never a hard runtime command.

K-anonymity alone is not a complete privacy guarantee. Sparse hardware/model/task combinations can reveal more than intended. Do not export prompts, completions, raw route traces, model inputs, or stable user identifiers.

### 11.4 New T4 — benchmark the system against the correct baselines

Every claim needs the right comparison:

| Claim | Required baseline |
|---|---|
| Faster cold materialization | Same model from one origin and from existing P2P distribution |
| Better than local streaming | Runtime's native mmap/page cache/NVMe expert streamer |
| Better MoE prefetch | Blind LRU, frequency cache, runtime-native predictor, and best known predictor configuration |
| Better resident tok/s | Same runtime and hardware without WeightSwarm, then with E2 and E4 separately |
| Better TTFT | Cold start, warm local cache, partial cache, LAN cache, and swarm-only cases |
| Better model swaps | Existing runtime swap, dual-resident baseline, staged handover, and adapter-only transition |
| Better workflow throughput | Same task graph under identical memory, batch, and concurrency limits |

The test should isolate each engine, then evaluate combinations. Otherwise, it will be impossible to know whether a gain came from E2, E3, a smaller quant, a different batch size, or an accidental cache-warm effect.

---

## 12. Critical feasibility and claim audit

### 12.1 Dense TTFT arithmetic needs a pipeline model

The current main document approximates dense TTFT as full-model materialization because a dense forward pass touches every layer. That is a useful conservative estimate for a fully materialized file, but it is not always the exact TTFT for a layer-streamed pipeline.

For sequential layer dependencies, the next layer's weights can be fetched while the previous layer computes. The relevant completion time is closer to a recurrence:

`finish(layer_i) = max(finish(layer_(i-1)), ready_time(weights_i)) + compute_time(layer_i)`

The total is determined by the critical path and the fetch/compute overlap, not simply by total model bytes divided by network goodput. A large prefill batch may provide more compute overlap than single-token decode; a small model or fast GPU may provide less. The benchmark should report both the conservative full-materialization bound and the measured layer-pipeline result.

### 12.2 MoE “first-pass bytes” are workload-specific

The amount of expert data needed depends on:
- number of layers;
- top-k routing;
- expert tensor sizes;
- shared experts and shared layers;
- number of prompt positions;
- unique experts activated across the batch;
- cache hits;
- precision and tensor layout.

A single “6% expert pool” assumption is an illustrative scenario, not a general law. The planner should estimate bytes from the actual manifest and measured route behavior.

### 12.3 Decode bound should use expected cold bytes per token

The useful first-order bound is:

`network_limited_tok_s <= R_effective / E[cold_network_bytes_per_token]`

But this still omits critical-path latency, request serialization, coding overhead, CPU/PCIe bottlenecks, and queueing. A better model uses both:
- expected bytes that must arrive per token;
- critical-path miss latency that cannot be hidden by compute.

A network-fed model should only be considered “near-native” when the local tiers serve nearly all deadline-critical reads. The current 99% target is a good kind of metric, but the definition must specify bytes versus requests and distinguish prefetch hits from demand hits.

### 12.4 “5–10× multi-peer” is a hypothesis

It is achievable only when:
- the single origin is the bottleneck;
- several peers offer independent upload capacity;
- the client link can accept the aggregate;
- peers are not bottlenecked on disks or CPUs;
- the code/fetch overhead is small;
- enough useful fragments are available.

Report speedup against the receiver's maximum link capacity as well as against the origin. If a single origin already saturates the client's downlink, multi-peer cannot improve the transfer rate materially.

### 12.5 Speculative-decoding literature numbers are not WeightSwarm outcomes

The source documents cite reported ranges for EAGLE, EAGLE-3, Medusa, and P-EAGLE. Those numbers are model-, runtime-, hardware-, task-, and batch-dependent. They should remain literature context, not a WeightSwarm promise. The pair manager must measure its own target/draft combinations.

### 12.6 The network cannot make remote bytes resident-speed

The memory hierarchy remains real:
- HBM/VRAM is faster and lower-latency than host RAM;
- host RAM is faster and lower-latency than NVMe;
- NVMe is generally faster and lower-latency than WAN peer fetch;
- a WAN source can help materialize cold data, not serve every decode step at local memory speed.

Prefetch, caching, replication, and prediction can hide portions of the cost. They do not erase the physical hierarchy.

### 12.7 “No peer holds a complete model” is not a cryptographic security boundary

Erasure coding fragments a model and allows reconstruction from enough pieces. If an adversary can collect sufficient fragments, the model can be reconstructed. That is expected for an open-weight network. The value proposition is that no peer must dedicate a full model copy, not that reconstruction is impossible.

### 12.8 “No inference overhead” must be measured

The runtime advisor, hash verification, telemetry, local indexing, and fetch planner all consume resources. The target is negligible overhead on resident hot paths, not literally zero overhead in every path.

---

## 13. Security, integrity, privacy, and governance additions

The main documents already cover hashes, signed manifests, peer corruption, DHT attacks, Sybil resistance, churn, metadata exposure, and removal. The review adds these gaps:

1. **A valid hash does not prove a model is safe or high quality.** It only proves bytes match an expected content hash.
2. **A signed manifest does not prove the publisher or ingestion operator is trustworthy.** The signature trust root and key rotation must be explicit.
3. **Model parsers are attack surfaces.** Malformed tensor metadata, extreme shapes, integer overflows, invalid quantization parameters, and resource-exhaustion inputs must be rejected before runtime allocation.
4. **Derived quantizers are part of the supply chain.** Record quantizer version, parameters, source hash, and reproducibility.
5. **Proof-of-storage needs adversarial design.** A simple challenge may be answered by fetching a fragment from another peer unless freshness, response deadlines, bandwidth, and anti-collusion properties are designed carefully.
6. **Share-ratio accounting can be gamed.** Colluding peers can exchange traffic or create identities. Resource commitments and service reputation need real cost and anti-Sybil review.
7. **Fetch-pattern privacy remains sensitive.** Content-addressed fetch IDs can still be correlated to manifests or model use.
8. **Telemetry aggregation needs poisoning defenses.** False expert histograms or fabricated acceptance rates can cause systematic bad prefetch decisions.
9. **Curation is a governance trust point.** A rotating committee and publisher keys introduce governance even when data storage is decentralized.
10. **Open weights and open-source code are not the same license category.** The ingest pipeline must check redistribution rights and record the exact license terms; legal responsibility cannot be solved by a manifest string alone.

A strict privacy mode should disable contribution of inference telemetry and avoid exporting raw route traces. Local routing observations can still be used entirely on-device.

---

## 14. Expanded acceleration lever matrix

The original matrix captures twenty important levers. The following expansion keeps them and adds the missing runtime, memory, transport, orchestration, and model-transformation opportunities.

**Labels:**
- **Core** — a strong candidate for the architecture.
- **Conditional** — useful only on supported hardware/workloads.
- **Research** — plausible but needs model-specific experimentation.
- **External primitive** — exists as a general runtime/system technique; WeightSwarm's contribution is integration, cataloguing, measurement, or orchestration.
- **Non-goal** — explicitly outside the WeightSwarm weight-delivery scope.

| # | Lever | Owner | Works with local model? | Needs swarm catalog/telemetry? | Main benefit | Assessment |
|---:|---|---|---|---|---|---|
| 1 | Speculative-decoding auto-pairs | E2 | Yes, when compatible pair is available | Pair catalog and acceptance data improve selection | Resident tok/s and latency | Core |
| 2 | EAGLE/Medusa/P-EAGLE-family artifacts | E2 | Yes | Catalog helps discovery and availability | Resident decode | External primitive + catalog advantage |
| 3 | Model/task-specific draft training | E2 pipeline | Yes, after pair is created | Catalog distributes trained pair | Better acceptance/cost tradeoff | Research |
| 4 | Self-speculative / early-exit decoding | E2/runtime | Yes | Optional profiles | Reduce target work | Conditional |
| 5 | N-gram / prompt-lookup speculation | E2/runtime | Yes | No | Cheap draft path for repetitive workloads | External primitive |
| 6 | Quant-ladder resident solver | E1 | Yes, with local variants | Catalog expands choices | Avoid paging; quality/speed tradeoff | Core |
| 7 | Derived quantization from canonical packs | E1b | Yes | Optional | Custom variant without pre-storing every pack | Conditional |
| 8 | Quantize while streaming tensor groups | E1b/W1 | Yes, if canonical source is available | May need network canonical object | Reduce intermediate storage and cold derive time | Research |
| 9 | Break-even fetch-vs-derive planner | E1b | Yes | Uses source availability and network estimates | Select fastest path | Core |
| 10 | Sensitivity-aware mixed precision | E1 | Yes | Profiles/quality metadata improve | Quality-constrained memory fit | Core |
| 11 | Runtime/kernel/backend auto-selection | E4 | Yes | Cohort profiles help, local benchmark decides | Resident throughput | Core |
| 12 | Kernel autotuning and graph capture | E4/E5 | Yes | No, except profile sharing | Lower execution overhead | External primitive |
| 13 | Warm compiled runtime state | E5 | Yes | Optional compatibility catalog | Lower model start/warm-up time | Core |
| 14 | Continuous batching and chunked prefill | E6 | Yes | No | Aggregate throughput and scheduling | External primitive |
| 15 | Workload-aware request scheduling | E6 | Yes | Optional cohort priors | Better throughput/latency balance | Core |
| 16 | Joint model+draft+adapter resident-set solver | E7 | Yes | Catalog expands possible sets | Avoid memory oversubscription | Core |
| 17 | Model/device topology mapping | E9 | Yes | Hardware profile helps | Multi-GPU/NUMA efficiency | Core |
| 18 | GPU-direct storage/network transfer | E9/N4 | Local or swarm | Hardware capability required | Reduce copies/CPU staging | Conditional |
| 19 | RAM/NVMe/VRAM deadline-aware cache | E8/E9 | Yes | Optional | Lower misses and stalls | Core |
| 20 | Route-conditioned expert cache | E8 | Yes | Priors help cold start | MoE stall reduction | Core |
| 21 | Population expert-popularity prior | E3/T1 | Only if local telemetry exists | Yes | Cold-start expert warming | Unique data externality |
| 22 | Live router-stat feedback | E3 | Yes | No | Exact local route knowledge | Core |
| 23 | Cross-layer expert prediction | E3 | Yes | No | Earlier expert prefetch | Research-grounded external primitive |
| 24 | Hidden-state route predictor | E3 | Yes | Optional training/profile catalog | Predict routes before full execution | Research |
| 25 | Draft-to-target route predictor | E2/E3 | Partial | May need model-specific trained predictor | Joint speculative/expert lookahead | Research; not token-implied |
| 26 | Batch prefill route census | E3/E6 | Yes | No | Aggregate expert requirements per layer | Core |
| 27 | Prefill-chasing expert prefetch | E3 | Yes | Swarm priors can help | Hide expert transfer behind prefill | Conditional |
| 28 | Decode lookahead / generate-ahead | E3/E6 | Yes | No | Hide some misses or schedule other work | Conditional |
| 29 | Cross-request expert aggregation | E6/E8 | Yes | LAN/cache can help | Shared expert reuse | Core for serving |
| 30 | Hot-expert replication | N1/E8 | Not on isolated local-only mode | Uses demand telemetry | Lower tail latency | Core |
| 31 | Confidence-aware prefetch admission | E3/E8 | Yes | Priors optional | Reduce wasted bytes/cache pollution | Core |
| 32 | Multi-peer materialization | W1/N1 | No for fully local-only | Yes | Faster cold acquisition | Core |
| 33 | Deadline-aware hedged fetch | N1 | No for pure local | Peer diversity required | Lower tail completion time | Core |
| 34 | Adaptive erasure coding + replication | N1 | No | Yes | Availability and retrieval efficiency | Core |
| 35 | Request coalescing | N1/W1 | Local, LAN, swarm | Optional | Fewer duplicate reads/fetches | Core |
| 36 | Tensor/expert-aware chunk grouping | N1/W1 | Yes | Catalog metadata | Better fetch granularity | Core |
| 37 | Topology/locality-aware peer selection | N1 | No | Network telemetry | Better effective goodput | Core |
| 38 | LAN shared cache | W3/N1 | Yes | LAN only | Extend local cache across machines | Core |
| 39 | Regional cache/manifest indexes | N1 | No | Network state | Faster source discovery | Core |
| 40 | Multipath/connection-pool optimization | N1 | No | Peer paths | Better transfer resilience | Conditional |
| 41 | Predictive next-model warming | W3 | Yes | No | Hide future loading time | Core, opt-in |
| 42 | Staged old-model/new-model handover | W4 | Yes | Catalog or local files | Reduce switch pause | Core |
| 43 | Model-family deltas | W2/C2 | Partial | Yes | Smaller fine-tune transitions | Conditional |
| 44 | LoRA/adapter hot-swap | W2 | Yes | Catalog and optional stats | Fast task switching | Core |
| 45 | Workflow graph planning | W3/W5 | Yes | Catalog helps | Multi-model completion time | Core |
| 46 | Local model import and private manifest | Mode C | Yes | No | Unified local asset graph | Core |
| 47 | Lazy local file indexing | Mode C | Yes | No | Avoid import-time full materialization | Core |
| 48 | Local-model seeding credit | Storage/reciprocity | Yes | Exact artifact overlap required | Onboarding/contribution | Conditional |
| 49 | Performance profiles by hardware/runtime/task | T1 | Yes | Yes | Better cold-start config choice | Unique data externality |
| 50 | Acceptance-rate telemetry | T1/E2 | Yes | Yes | Better speculative pair selection | Unique data externality |
| 51 | Benchmark confidence and cohort calibration | T1 | Yes | Yes | Avoid misleading recommendations | Core |
| 52 | Local route telemetry override | E3 | Yes | No | Prevent stale swarm priors dominating | Core |
| 53 | Adaptive model/quant selection by objective | Unified optimizer | Yes | Catalog helps | Better quality-speed tradeoff | Core |
| 54 | Structured sparsity/pruning variants | C5/E1 | Yes | Catalog optional | Reduce bytes and possibly compute | Research/conditional |
| 55 | Expert merging or pruning | C5/E1 | Yes | Catalog optional | Smaller MoE hot set | Research; quality risk |
| 56 | Low-rank or compressed fine-tune deltas | C2/W2 | Yes | Catalog | Lower update transfer | Conditional |
| 57 | Local RAM compression | E9 | Yes | No | Expand host hot set | Conditional |
| 58 | CXL or memory expansion tiers | E9 | Yes | No | Larger near-local memory | Conditional hardware |
| 59 | GPU-side decompression/quant unpack | E4/E9 | Yes | Format-specific asset metadata | Reduce host traffic | Conditional |
| 60 | Prefetch + transform + materialize pipeline | E1b/W1 | Yes | Optional | Overlap data preparation | Research/conditional |
| 61 | Model metadata and tokenizer warm-up | E5 | Yes | Catalog | Lower session setup time | Core |
| 62 | Draft-pair residency and warm-state planning | E2/E5/E7 | Yes | Catalog | Avoid draft cold start | Core |
| 63 | Per-task adapter routing | W2/E6 | Yes | Catalog stats optional | Reduce full-model switching | Core |
| 64 | Local energy/thermal-aware optimization | Unified optimizer | Yes | Cohort profiles optional | Sustained performance | Core |
| 65 | Automatic fallback to origin/local cache | W1/N1 | Hybrid | Source availability | Resilience and availability | Core |
| 66 | KV-cache reuse across identical prefixes | Runtime | Yes | Not required | KV reuse | **Non-goal for WeightSwarm** |
| 67 | Quantized KV cache | Runtime | Yes | Not required | KV memory reduction | **Non-goal for WeightSwarm** |
| 68 | Remote token generation / layer splitting | Distributed inference | No | Separate compute fabric | Remote inference | **Non-goal** |
| 69 | Mid-session precision replacement | E1/runtime | Yes | Optional | Continuous fidelity change | Open research; session restart is safer |
| 70 | Peer-side model execution | Distributed inference | No | Separate trust/compute model | Remote execution | **Non-goal** |

The table intentionally separates **the underlying technique** from **WeightSwarm's unique contribution**. Speculative decoding, runtime kernel tuning, cross-layer expert prediction, batching, and memory compression are not made novel merely by placing them in the WeightSwarm repository. WeightSwarm's advantage is the asset catalog, cross-user measurements, local/remote continuity, and joint orchestration.

---

## 15. Further research directions: where “make the impossible possible” is worth aiming

These are intentionally ambitious. They are not promises or established speedups.

### 15.1 A model-specific execution twin

Build a lightweight local model of the serving path:
- tensor sizes and placements;
- device topology;
- layer compute estimates;
- known kernel timings;
- expected expert probabilities;
- cache residency;
- peer goodput distributions;
- runtime scheduler state.

The twin predicts the cost of candidate configurations before switching. It can be continuously corrected from actual observations. This is a high-value way to make the optimizer more than a rule table.

### 15.2 Predictive expert execution with confidence bounds

A target-specific predictor estimates the next expert distribution and provides calibration. The controller fetches only when the expected cost of a miss exceeds the cost of a speculative fetch. For low confidence, keep the hot head and wait for exact routing. The hardest research question is not prediction accuracy by itself; it is **whether prediction improves end-to-end latency after false-prefetch cost, cache pollution, and network contention are included**.

### 15.3 Multi-path speculative execution

Try several candidate drafts or heads in parallel only when the expected benefit exceeds their memory/compute cost. Use population acceptance telemetry to shortlist candidates, then local microbenchmarks to choose. Avoid running multiple drafts by default: parallel drafting can consume the same scarce GPU resources needed by the target.

### 15.4 Shared expert cache as a serving fabric

For multiple local or LAN inference processes, make the expert cache a shared content-addressed service with:
- immutable objects;
- leases and pin counts;
- per-device replicas;
- in-flight request coalescing;
- local trust boundaries;
- eviction arbitration;
- cache-hit attribution.

This can improve several sessions at once. It is not remote inference because only weight objects are shared; token execution remains on each user's device.

### 15.5 Quantization-aware execution planning

Instead of choosing only a quant file, select a tensor precision map together with its actual runtime kernels and budget. A custom map that fits the device but runs through an inefficient fallback kernel may lose to a slightly larger standard quant. The solver must evaluate **effective execution**, not just theoretical bits per parameter.

### 15.6 Predictive materialization from workflow graphs

Learn the likely next model locally from explicit workflow templates and recent local behavior. Combine this with swarm availability so the prefetcher knows which peer group is likely to have the target. Add a user-visible “prepared in background” indicator and a strict resource budget. Never export private workflow history by default.

### 15.7 Self-improving benchmark curriculum

The benchmark plane can identify poorly characterized combinations and schedule safe background microbenchmarks when the device is idle. It should:
- test only small, bounded workloads;
- avoid disrupting active sessions;
- record exact configuration;
- stop under thermal/power pressure;
- aggregate privacy-preserving measurements;
- use confidence thresholds before publishing a recommendation.

### 15.8 Adaptive object format for inference deadlines

The current catalog is primarily a storage object graph. Consider publishing additional execution-oriented groupings:
- layer bundles;
- expert bundles;
- attention/MLP groups;
- shared-weight bundles;
- draft-pair bundles;
- device-specific materialization hints.

Keep the canonical tensor representation as the source of truth. Bundles are derived manifests for scheduling and transfer efficiency; they should not create duplicate authoritative versions of the model.

### 15.9 Quality-aware transformation marketplace — without becoming a model marketplace

A transformation graph can link a canonical base to:
- quant variants;
- mixed-precision variants;
- adapter packs;
- structured sparse variants;
- draft heads;
- distilled drafts;
- model-family deltas.

Every transformation needs provenance, compatibility, output-quality metrics, and reproducibility metadata. This remains an asset/optimization graph, not a user listing board.

### 15.10 Collaborative local-first compute for preparation only

Explore whether idle peers can assist with non-sensitive, verifiable preparation tasks such as:
- deriving quantization artifacts from public canonical weights;
- validating deterministic transformations;
- precomputing non-executable metadata;
- benchmarking standard configurations on their own hardware.

This is not remote inference. It is distributed artifact preparation. It requires task verification, resource accounting, and artifact signing, and should never require a peer to see another user's prompts or activations.

---

## 16. What is actually unique, what is absorbed, and what may be a breakthrough

### 16.1 Absorbed or already-known mechanisms

The supplied documents themselves identify research and systems categories for:
- local SSD/NVMe weight streaming;
- expert-aware caching and offloading;
- cluster/datacenter P2P model transfer;
- speculative decoding;
- cross-layer MoE prediction;
- prefetch and adaptive expert cache allocation;
- adapter hot-swapping;
- parallel file distribution;
- content-addressing and erasure coding.

These are valuable techniques, but WeightSwarm should not claim to have invented them.

### 16.2 Strong WeightSwarm-specific differentiators

1. **The same content-addressed graph spans swarm distribution and private local import.**
2. **The network can distribute not only target weights but also drafts, adapters, quant variants, and family deltas.**
3. **Population measurements can improve per-hardware and per-task recommendations.**
4. **The local runtime advisor can optimize models even when the user never uploads or seeds their local files.**
5. **The data plane is integrated with an inference-aware scheduler instead of acting as a generic download tool.**
6. **The system can optimize across individual models and multi-model workflows.**
7. **A trusted LAN cache can connect several local devices without requiring remote token execution.**

The strongest possible breakthrough is the **unified inference preparation and control plane**: it uses population knowledge to decide what to fetch or derive, how to quantize it, which draft to attach, which experts to stage, which runtime configuration to use, and when to transition to the next model.

### 16.3 Have we superseded anything?

**Conceptually, the system can subsume several separate workflows. It has not yet been shown to outperform their best implementations.**

- It can replace download-then-install for supported swarm assets.
- It can absorb local NVMe streaming techniques into a unified cache hierarchy.
- It can use cluster-style parallel materialization over a less trusted, more heterogeneous peer network.
- It can catalog and provision speculative pairs and adapters.
- It can layer a population measurement plane on top of the runtime advisor.

But:
- a local NVMe path can still beat a WAN swarm for hot data;
- a mature native inference runtime can still beat an unoptimized provider integration;
- a published target quant can beat local derivation;
- a fully resident model without a useful speculative pair remains bounded by its execution kernels and hardware;
- a WAN swarm can lose to a single fast origin when the origin already saturates the client's downlink.

The claim should be **unification and wider availability**, followed by measured wins on specific workloads—not blanket superiority.

---

## 17. Priority implementation and experiment roadmap

The goal is to discover real wins quickly while preserving the full architecture.

### P0 — Instrumentation and baseline truth

Before adding more acceleration features:
1. Build a benchmark harness that measures TTFT, prefill throughput, decode throughput, p95 latency, memory use, GPU utilization, network bytes, local disk reads, cache hits, and stall causes.
2. Run the unmodified runtime baseline.
3. Run the same model through the WeightSwarm local-import path.
4. Run local NVMe offload baselines.
5. Record cold, warm, and partially warm conditions.
6. Separate model load time from first-token time and steady-state decode.
7. Ensure the advisor can be fully disabled with negligible residual overhead.

**Exit criterion:** every claimed gain can be attributed to a component and reproduced.

### P1 — Local-first inference layer

Implement in this order:
1. Lazy local-model indexing and private manifests.
2. Device/memory probing and a correct resident-budget solver.
3. Native runtime integration with a bypass fast path.
4. Local cache advisor for models that actually page or stream.
5. E2 pair evaluation and measured attach/decline logic.
6. Basic runtime/backend profile selection.
7. Local warm-state cache.

**Why first:** it proves value for users before the P2P network and population telemetry are mature.

### P2 — MoE cache and prediction

1. Exact live route-stat API.
2. Layer/batch route census for prefill.
3. Expert cache telemetry and route-conditioned policy.
4. Per-layer cross-layer predictor integration.
5. Confidence-aware prefetch admission.
6. Compare local-only, frequency, LRU, and learned predictors.
7. Add swarm priors only after local behavior is measurable.

**Exit criterion:** lower p95 stall time and higher useful-prefetch ratio without degrading resident throughput.

### P3 — Quantization and artifact graph

1. Canonical artifact and derivation manifest.
2. Fetch-vs-derive cost model.
3. Deterministic derivation cache.
4. Streaming quantization prototype.
5. LAN sharing for validated derived artifacts.
6. Adaptive delta selection for fine-tunes.
7. Quality validation and compatibility metadata.

**Exit criterion:** the planner picks the fastest valid path across reuse, fetch, derive, and stream-derive cases.

### P4 — Swarm data plane

1. Small-scale peer simulation with churn and heterogeneous uplinks.
2. Adaptive peer selection and request hedging.
3. Tensor/expert-aware grouping and request coalescing.
4. Replication plus erasure coding policy comparison.
5. Regional/LAN cache.
6. Fragment repair and availability monitoring.
7. Origin/local fallback.

**Exit criterion:** reproducible improvement against the single-origin baseline without sacrificing reliability or fairness.

### P5 — Population measurement plane

1. Versioned benchmark schema.
2. Minimum cohort thresholds and privacy controls.
3. Robust aggregation and poisoning resistance.
4. Speculative pair profiles.
5. Hardware/runtime/quant profiles.
6. Expert-popularity priors.
7. Local-versus-population calibration and automatic rollback when priors are wrong.

**Exit criterion:** population priors improve cold-start choices over local-only heuristics in held-out cohorts.

### P6 — Workflow and multi-device optimization

1. Model workflow graph.
2. Set-level resident solver.
3. Staged model handover.
4. Adapter-first transitions.
5. Predictive warm-up with user budget and controls.
6. LAN shared cache and device topology.
7. Multi-GPU tensor placement and asynchronous transfers.

**Exit criterion:** measured reduction in workflow wall-clock time without unacceptable wasted prefetch or memory pressure.

---

## 18. Required benchmark design

### 18.1 Workload classes

At minimum:

- small dense model fully resident;
- large dense model fully resident;
- dense model locally disk-streamed;
- MoE model with all experts resident;
- MoE model with hot experts resident and cold tail offloaded;
- swarm-cold model;
- swarm-warm model;
- multi-model workflow;
- adapter-switch workflow;
- low-end CPU/iGPU;
- mid-range discrete GPU;
- high-end multi-GPU;
- local-only import;
- hybrid local + swarm.

### 18.2 Required metrics

| Metric | Why it matters |
|---|---|
| TTFT p50/p95 | Interactive startup |
| Prefill tokens/s and total prefill time | Prompt processing |
| Decode tokens/s and inter-token latency | Generation performance |
| Aggregate tokens/s | Multi-request throughput |
| p95/p99 weight-stall duration | Tail behavior |
| GPU active/idle time | Detect starvation |
| VRAM/RAM/NVMe usage | Residency and pressure |
| HBM/PCIe/NVLink utilization | Find data-path bottlenecks |
| CPU utilization and memory bandwidth | Detect quant/decompression bottlenecks |
| Network goodput and bytes per generated token | Quantify swarm dependence |
| Cache hit rate by tier | Understand locality |
| Useful-prefetch ratio | Separate useful from wasted reads |
| Prefetch precision/recall | Evaluate predictor quality |
| Speculative accepted span and net gain | Evaluate E2 |
| Quantization time and output-quality score | Evaluate E1b |
| Model handover pause | Validate W4 |
| Workflow completion time | Measure multi-model benefit |
| Energy and thermal behavior | Sustained user experience |
| Output quality / task score | Prevent speed-only regressions |

### 18.3 Experimental controls

Keep fixed:
- exact model and artifact hashes;
- quantization and tokenizer;
- runtime and backend build;
- driver and firmware;
- GPU power mode and clocks where possible;
- prompt set, context length, and output length;
- temperature/sampling configuration;
- batch/concurrency;
- cache state;
- benchmark duration and warm-up;
- network conditions and source count.

Run paired comparisons. Report multiple trials, variance, quantiles, and confidence. Do not compare a cold baseline with a warm WeightSwarm run.

### 18.4 Ablation matrix

Test:
- base runtime;
- + E2 only;
- + E4 only;
- + E3 local-only;
- + E3 population prior;
- + route cache;
- + E1 quant solver;
- + E1b derivation;
- + W4 handover;
- + multi-peer fetch;
- + each major combination.

This shows which subsystem creates the gain and whether interactions are positive or negative.

---

## 19. Explicit non-goals and boundaries

Keep these boundaries in the design:

- **KV-cache reuse across identical prefixes:** not a WeightSwarm weight-delivery lever; leave to the runtime.
- **Quantized KV cache:** runtime/memory-management domain; not part of the weight artifact system.
- **Remote token generation and layer-split inference:** excluded from the core architecture; inference remains local.
- **Network-fed per-token decode at local-memory speed:** not a credible promise. The swarm should stage data before deadlines, not pretend WAN bandwidth equals HBM.
- **Mid-session precision replacement:** do not promise until numerical continuity and runtime safety are proven. Session-boundary replacement remains the safe path.
- **Universal model compression ratios:** do not promise that every fine-tune or model family yields a small delta.
- **Universal zero-copy:** use only where the hardware/runtime path truly supports it.
- **Universal “negative load time”:** this is precomputation that succeeds when the prediction is correct and resources are available.

---

## 20. Core design direction

The architecture should mature from:

**P2P weight distribution + cache + three inference engines**

into:

**A topology-aware, content-addressed model asset network with a local, workload-aware inference optimizer and a privacy-preserving population measurement plane.**

The priority is not to send more bytes faster in isolation. It is to minimize the amount of work that must happen after the user's request:

- choose the right model and quant before the session;
- reuse or derive the right artifact;
- warm runtime state and draft assets;
- keep the right experts and shared layers resident;
- fetch only what is missing;
- place it on the device that will consume it;
- schedule requests to reuse the same resident weights;
- transition between models without unnecessarily stopping useful work;
- learn from the cohort without exporting sensitive inputs.

### The most important architectural rule

**Optimize the complete path from intent to useful token, not a single stage such as download speed, quantization speed, or tokens per second.**

That is where WeightSwarm can become meaningfully different.

### Summary of captured opportunities

WeightSwarm has captured the major first-order ideas: decentralized weight availability, local inference, content-addressed storage, progressive streaming, MoE offload, speculative pairs, quant ladders, local import, population telemetry, LAN sharing, model deltas, adapters, and predictive orchestration.

The next real breakthroughs are in the interactions that the original designs had not fully formalized:

1. **Joint resident-set and runtime configuration optimization.**
2. **A measured quant fetch/derive/stream-derive decision engine.**
3. **A route-conditioned, confidence-aware expert cache with batch-aware prefill planning.**
4. **A resident-model optimization engine that can improve fully local models independently of network delivery.**
5. **A complete tensor-to-device data path using topology, deadlines, and adaptive replication.**
6. **A staged model transition protocol that distinguishes warm preparation from actual runtime readiness.**
7. **A trustworthy performance measurement plane that continuously improves selection without turning telemetry into an unsafe controller.**

These are substantial opportunities. They are technically difficult, but they are concrete enough to test. The system should claim a breakthrough only after the measured results show one against the correct baseline.


---

## 21. Per-user-tier optimization playbooks

The same engines should not be enabled identically on every device. Hardware capability, local memory, workload, and network quality change which optimization is valuable.

### 21.1 CPU-only or very low-memory systems

**Primary constraint:** memory capacity and memory bandwidth; a draft model can consume too much CPU and memory.

Recommended order:
1. Choose a model/quant that has an efficient CPU kernel and fits the memory budget as much as possible.
2. Use local NVMe/SSD streaming only for the weights that cannot remain resident.
3. Use the expert cache and route predictor only when the model is MoE and the predictor does not add excessive CPU overhead.
4. Prefer cheap speculation such as prompt lookup or a very small draft only when measured net gain is positive.
5. Keep tokenizer, metadata, and common small models warm.
6. Reuse adapters when possible rather than switching full models.
7. Avoid running expensive derivation, benchmark jobs, and background seeding during active inference.

**Potential breakthrough:** a highly optimized model/quant/runtime combination and an expert cache sized to actual RAM may create a much larger practical capability increase than aggressive speculative decoding.

### 21.2 iGPU and shared-memory systems

**Primary constraint:** shared memory bandwidth and contention between CPU, GPU, and inference workload.

Recommended order:
1. Treat unified/shared memory as one budget with multiple consumers, not as “free extra VRAM.”
2. Account for display, OS, activations, KV headroom, draft models, and runtime workspace.
3. Prefer quantized kernels that are efficient on the actual iGPU.
4. Use asynchronous disk reads and memory pinning only where they improve the measured path.
5. Use a CPU-side drafter only if it does not compete for the same memory bandwidth needed by the target.
6. Use local-model import in advisor mode only when native readahead is inadequate.

**Potential breakthrough:** device-specific tensor precision and placement can reduce pressure on the shared memory bus; a larger but poorly placed resident model can be slower than a smaller well-laid-out one.

### 21.3 Mid-range discrete GPU

**Primary constraint:** VRAM capacity, host-to-device bandwidth, and model/draft residency competition.

Recommended order:
1. Run the best quality-compatible quant that fits with workspaces and expected KV/activation headroom.
2. Test E2 pairs and store the best measured pair in a warm set.
3. Use a local NVMe hot cache for overflow weights.
4. For MoE, maintain an expert hot set in VRAM/RAM and use route-conditioned prefetch for the cold tail.
5. Reserve memory for the draft and runtime workspaces before declaring a quant “resident-optimal.”
6. Pre-stage the next model only when the active workload and memory budget permit it.

**Potential breakthrough:** joint selection of quant, draft, and resident expert set may outperform a per-model quant choice.

### 21.4 High-end single-GPU systems

**Primary constraint:** dense compute throughput and HBM bandwidth once the model is resident; very large model memory for larger variants.

Recommended order:
1. Tune the target runtime, kernels, graph capture, and batch profile.
2. Benchmark E2 pairs; a useful speculative pair is the most direct WeightSwarm-provisioned tok/s gain.
3. Keep the target, draft, and common adapters warm.
4. For MoE, pin the expert head and use population priors only to initialize the cache.
5. Use staged model handover and predictive warm-up to avoid user-visible waits.

**Potential breakthrough:** optimized speculation plus kernel selection plus warmed runtime state can produce a real resident-model improvement. The network itself is not the source of steady-state dense decode speed.

### 21.5 Multi-GPU workstations and servers

**Primary constraint:** placement, synchronization, interconnect topology, VRAM fragmentation, and model-shard readiness.

Recommended order:
1. Discover the actual GPU interconnect and NUMA topology.
2. Assign tensor and pipeline shards before fetching.
3. Stage the right shard directly toward its destination device.
4. Use asynchronous transfers and overlapping compute where the runtime supports it.
5. Plan the draft, adapters, and target as one memory set.
6. Consider one device for draft inference or preparation only when it has spare capacity and the interconnect cost is acceptable.
7. Use multi-model workflow scheduling and staged handover.

**Potential breakthrough:** a topology-aware asset planner that understands device placement can reduce synchronization and host bounce even when raw network transfer is not the bottleneck.

### 21.6 Apple Silicon / unified-memory systems

**Primary constraint:** unified memory shared by model, OS, activations, and other processes; backend/kernel compatibility.

Recommended order:
1. Use backend-specific memory probing rather than assuming all physical memory is available to weights.
2. Measure quantized formats on the actual inference backend.
3. Keep active model and draft residency within a conservative unified-memory budget.
4. Use SSD streaming only for a measured overflow case.
5. Pre-materialize frequently used models before sessions when storage and network permit.
6. Make local import and pure-local mode work without requiring a discrete-GPU-specific path.

**Potential breakthrough:** unified-memory-aware residency and adapter/model-set planning can reduce reloads and memory thrashing. The advisor must avoid increasing shared-memory pressure.

### 21.7 LAN households and workgroups

**Primary constraint:** cache duplication, inconsistent availability, trust, and local network topology.

Recommended order:
1. Use a shared content-addressed LAN cache.
2. Coalesce identical requests from several clients.
3. Replicate hot experts and small draft/adapter assets on reliable hosts.
4. Keep a lease/pin protocol to stop one client's eviction from breaking another active session.
5. Use LAN-local peer discovery and source selection.
6. Keep users' prompts and activations entirely on their own machines.

**Potential breakthrough:** a household/workgroup cache can make several devices behave like they have a larger shared local model library without turning the system into distributed inference.

### 21.8 Users with a large existing local model library

**Primary constraint:** cataloging and performance knowledge across many existing files, often in mixed formats and quantization schemes.

Recommended order:
1. Lazy-index local files and identify exact artifact hashes.
2. Build private manifests without moving or rewriting original files.
3. Detect exact duplicates and known family relationships.
4. Benchmark each model on the user's actual hardware.
5. Add compatible draft pairs and adapters as opt-in complements.
6. Derive a target quant only when the fetch/derive planner predicts it will win.
7. Use workflow-local warm-up to prepare common next models.

**Potential breakthrough:** the user gains one optimizer across their existing library, not only models acquired from the swarm.

---

## 22. High-value combined designs

Individual levers are useful, but the larger gains are likely to come from compositions. These combinations should be tested as named configurations.

### 22.1 Resident Dense Acceleration Stack

**Target:** fully local dense model that already fits in VRAM.

Composition:
- E1 selects a quality-compatible resident quant.
- E2 evaluates several draft/head candidates.
- E4 tunes runtime and quant kernels.
- E5 warms graph/metadata/kernel state.
- E6 chooses the batch and scheduling profile.
- T1 supplies cohort priors, but local benchmarks decide.

**Primary metric:** decoded tok/s and p95 inter-token latency at a fixed quality and concurrency.

**Key risk:** draft-side compute, memory, or graph overhead can erase the gain. The system must compare against a no-speculation baseline and allow E2 to turn itself off.

### 22.2 Oversubscribed MoE Availability Stack

**Target:** an MoE model whose full expert pool does not fit in local memory.

Composition:
- E1 chooses the shared-weight and expert quantization profile.
- E3 consumes population priors only for cold start.
- E8 uses live route data and confidence-aware expert cache policy.
- E6 aggregates routes across prefill batches and concurrent requests.
- E9 maps shared weights and hot experts across VRAM, RAM, NVMe, and LAN.
- N1 uses deadline-aware peer retrieval for cold misses.

**Primary metric:** p95 stall time, useful-prefetch ratio, cache hit rate by tier, and completed tokens/s.

**Key risk:** the active expert working set may be too large or too unpredictable for the available local tiers. In that case, selecting a smaller model/quant or different architecture may be faster than trying to stream every miss.

### 22.3 Local Library Acceleration Stack

**Target:** users who already own model files and do not want to upload them.

Composition:
- Mode C lazy-indexes existing files.
- E1 measures resident fit and chooses the best local variant.
- E1b derives only when the break-even planner says so.
- E4/E5 tune the runtime and warm local state.
- E2 adds compatible draft assets optionally.
- E3 learns local routing behavior.
- W5 prepares the next model or adapter locally.

**Primary metric:** performance relative to the user's existing runtime and local SSD streamer.

**Key risk:** the existing runtime may already do a better job. Preserve bypass and do not require WeightSwarm to manage a resident model.

### 22.4 Cold Swarm-to-First-Token Stack

**Target:** model not currently present locally.

Composition:
- resolve manifest and all runtime compatibility metadata;
- choose target quant and model configuration before fetching;
- identify exactly what is needed for first execution;
- start independent multi-source transfers;
- use layer-ordered or expert-ordered materialization;
- overlap data transfer with compute whenever dependencies permit;
- verify chunks while receiving;
- keep the old model active until the new model is ready;
- use origin/LAN/local fallbacks if P2P availability is insufficient.

**Primary metric:** TTFT p50/p95, first-pass required bytes, and total bytes wasted or prefetched but unused.

**Key risk:** cold dense models may still require a large fraction of their weights before the first output. Avoid presenting a cold WAN model as instant.

### 22.5 Multi-Model Agent Workflow Stack

**Target:** router → planner → coder → verifier → tool-specific model sequence.

Composition:
- W5 represents the workflow graph.
- E7 budgets the whole set, including drafts and adapters.
- W3 predicts the likely next transition.
- W4 performs staged handover.
- W2 selects adapters or family deltas before full-model replacement.
- E5 prewarms tokenizer, graph, and kernel state.
- E6 schedules independent work while a model is prepared.

**Primary metric:** total workflow wall-clock time, not only per-model tok/s.

**Key risk:** prediction errors, over-pinning, and excess background work can reduce throughput. Use confidence thresholds and strict resource budgets.

### 22.6 WAN + LAN + local cache hierarchy stack

**Target:** user with multiple devices or a nearby peer group.

Composition:
- each machine retains its own VRAM/RAM state;
- one or more LAN hosts provide a shared L3-LAN content-addressed cache;
- the WAN swarm supplies cold and rare objects;
- hot objects are replicated according to demand;
- leases coordinate pins and eviction;
- privacy boundaries ensure the cache carries weight objects, not prompts or activations.

**Primary metric:** local miss rate, LAN hit rate, WAN bytes avoided, and tail fetch latency.

**Key risk:** cache coherence and eviction coordination. Immutable content hashes simplify consistency, but leases and resource policy are still needed.

---

## 23. What “faster than what is known” can realistically mean

There is no defensible universal multiplier for WeightSwarm. A system can be faster in one dimension and slower in another. The following is the correct way to phrase potential superiority.

| Scenario | Potential to beat a common baseline | Baseline to beat | What would constitute evidence |
|---|---|---|---|
| Fully resident dense model | Yes, with E2/E4/E5; not from swarm transfer alone | Same runtime without pair/optimizer | Higher tok/s or lower latency at equal quality and hardware |
| Fully resident model without useful draft | Limited; runtime/kernel optimization only | Best available native runtime profile | Reproducible kernel/profile improvement |
| Local disk-streamed MoE | Yes, if advisor predicts better than existing cache | Native mmap/LRU or expert-aware SSD streamer | Lower p95 stalls and higher throughput |
| Swarm-cold dense model | Yes against a single slow origin if peer aggregate helps | Single-origin acquisition | Lower TTFT/materialization under same receiver-link conditions |
| Swarm-warm model | Strong potential | Local cache miss or manual model loading | Faster first use and lower transition cost |
| Multi-model workflow | Strong potential | Sequential cold model switching | Lower total workflow wall-clock time |
| Local library import | Conditional | Existing runtime and local SSD pipeline | No regression on resident models; measurable win on streamed models |
| LAN workgroup | Strong potential | Duplicate per-device downloads | Higher local cache hit and lower WAN transfer |
| Quant derivation | Conditional | Fetch published target quant | Lower end-to-end time with equal quality/compatibility |

### 23.1 The three claims WeightSwarm should aim to prove first

1. **Resident claim:** “For a measurable subset of models and hardware, WeightSwarm's pair/config optimizer improves resident inference without requiring swarm weight streaming.”
2. **MoE claim:** “For oversubscribed MoE models, WeightSwarm's route-aware cache and prefetch controller reduces tail stalls relative to the runtime's own best baseline.”
3. **Availability claim:** “For selected cold or switching workloads, the distributed asset graph reduces time-to-usable-model compared with single-source download and manual local model management.”

These three results would establish distinct value. A fourth, population-telemetry claim should follow only after enough cohort data exists to beat a local-only predictor in a held-out evaluation.

### 23.2 Avoid one blended “speedup” number

Never combine:
- a 2× speculative decoding result;
- a 5× download result;
- a 2× fewer-stalls result;
- and a 10× workflow scheduling result

into one “WeightSwarm is X times faster” statement. They measure different quantities and may have different baselines. Publish each with its workload and metric.



---

## 24. Final verdict and prioritized breakthrough set

### 24.1 Have we captured everything that matters?

The original v2.2 and v1.1 documents captured the first-order weight-network and inference-layer concepts. This review expands the conceptual coverage into runtime/kernel selection, resident-model optimization, quantization break-even, route-conditioned cache control, expert replication, topology-aware transfers, model warm-state management, staged handover, robust telemetry, and per-tier operating strategies.

No design review can honestly prove that every possible optimization has been enumerated. The expanded matrix is a broad opportunity map, not a mathematical proof of completeness. New model architectures, runtimes, hardware paths, and inference research can add further levers.

### 24.2 What should be treated as the actual breakthrough thesis?

The most promising thesis is:

> WeightSwarm can use one content-addressed model-asset graph and one local inference control plane to jointly optimize what model to run, which precision and draft to use, which experts to keep hot, where weights should reside, how missing data should arrive, and when the next workflow stage should be prepared — with population-level measurements improving the cold-start decision.

That is materially broader than decentralized model distribution. It is also testable.

### 24.3 The top ten experiments

1. **E2 resident baseline:** select and benchmark speculative pairs for fully resident dense models.
2. **E4 runtime tuning:** benchmark backend/kernel/graph configurations on the same resident models.
3. **E3 local route baseline:** compare LRU, frequency, cross-layer prediction, and confidence-aware expert caching.
4. **Batch route census:** measure prefill expert union and whether the fetch window actually hides data movement.
5. **E1b break-even:** compare published target quant, local derivation, stream-derivation, and LAN-derived reuse.
6. **Local import bypass:** prove that importing a fully resident model does not add meaningful hot-path overhead.
7. **Staged model handover:** compare pointer-only switching, dual-resident preparation, and memory-constrained handover.
8. **P2P hedged retrieval:** compare single best peer, parallel fragments, and deadline-triggered hedging under churn.
9. **Hot-expert replication:** measure p95 stalls with demand-weighted replication versus uniform placement.
10. **Population prior validation:** test whether cohort telemetry improves held-out cold-start choices over local-only warm-up.

### 24.4 The final answer to the core questions

**Are we going in the right direction?** Yes. The strongest direction is the combination of local inference optimization, a content-addressed catalog, and population-derived performance knowledge.

**Have we superseded existing systems?** Not yet in measured performance. The design can unify and absorb several classes of systems, but the best local streaming runtimes, inference engines, and speculative decoders remain baselines to beat.

**Does local quantization add more overhead than network fetching?** Sometimes. It wins when the canonical source is already local and conversion is cheap relative to fetching; it loses when the canonical must be downloaded, when the published target quant is small and well-replicated, or when local compute is busy. The optimizer must compare end-to-end paths.

**Can WeightSwarm speed up users who keep full local models?** Yes, through resident-model speculation, kernel/backend optimization, graph warm-up, better memory planning, and workload scheduling. Weight distribution itself does not make an already-resident dense model decode faster.

**Can it speed up users who do not keep full models locally?** Yes, by reducing acquisition time, making more models usable, improving MoE cache hit rates, and preparing models and workflow stages before they are needed. The network remains a cold tier and cannot serve every decode miss at local-memory speed.

**Can it become faster than what is known?** It may outperform selected baselines on selected workloads through coordinated optimization. That claim must be earned through controlled comparisons. The highest-value research is not to pretend physical limits disappear; it is to make fewer operations fall onto the critical path.

**What is the largest opportunity?** Make the whole stack predictive and joint: configuration, precision, draft, expert residency, device placement, transport, warm-up, and model transition should be one coordinated plan, with every prediction corrected by local measurements.



# Addendum 2 — Full State-of-the-Art Acceleration Dive

**Research cutoff:** December 20, 2026  
**Purpose:** Expand the original review into a direct competitive program for local inference, with particular emphasis on full-local-model users and direct prebuilt-quantization comparisons.  
**Relationship to prior content:** This is additive. The 24 original sections and original 70-lever matrix are preserved above. New levers below extend that matrix; they do not invalidate the prior rows.

## 25. Executive findings from the expanded review

The expanded review changes the priority order in four important ways.

1. **WeightSwarm needs an execution optimizer, not only a weight optimizer.** The catalog should publish and resolve models, quantizations, expert packs, and speculative artifacts, but a local execution planner must choose the actual runtime/backend/kernel/profile for the user's hardware and workload.
2. **The most important quantization test is prebuilt quant versus prebuilt quant.** Compare the best existing Q4-class artifact against WeightSwarm's independently produced Q4-class artifact on the same model, hardware, backend, runtime, and quality constraints. “Can we derive Q4 locally?” is a separate acquisition-cost question, not the quantization-performance question.
3. **MoE storage layout is a first-order inference optimization.** Generic tensor chunking is not sufficient for the hot path. Complete `(layer, expert)` blocks should have execution-oriented contiguous, aligned packs, with direct-I/O/pinned-buffer paths where the OS and device support them. A strong implementation must directly compete with SGLang's SSD Expert Pack, not merely with generic mmap offload.
4. **Precision can be tiered inside a model and inside an expert.** Recent work on adaptive-precision expert offload suggests keeping a cheap executable base available and fetching only precision refinements for experts whose quality contribution justifies it. This is a separate approximate-inference profile with explicit fidelity controls, not an invisible replacement for exact execution.

### 25.1 The real target

The target is not “always maximize tokens per second.” It is:

> For a stated quality floor and workload, minimize time and resources required to deliver useful, correct-enough output—while selecting the best supported local execution path and preserving user control.

The system must optimize the **quality–latency–throughput–memory–energy Pareto frontier**. A single scalar score can rank candidates for a selected profile, but the system should retain the frontier and expose the trade-offs.

### 25.2 What can be claimed now

- WeightSwarm has a credible architecture for integrating weight availability, local execution optimization, and population measurements.
- Current systems already contain powerful components that WeightSwarm must absorb or beat: kernel libraries, specialized serving runtimes, SSD expert packs, adaptive speculation, mixed-precision quantization, and KV/prefix caching.
- The new research literature provides specific mechanisms worth implementing or benchmarking; it does not prove WeightSwarm will be faster.
- A coordinated system can outperform a fixed baseline on selected workloads if its decisions reduce critical-path work and its control overhead remains below the savings.
- No honest architecture can promise to beat every optimized runtime on every GPU, CPU, model, context length, concurrency level, and objective.

**Important correction to the original Inference Layer v1.1:** its statement that speculative decoding is the only resident-model tokens-per-second lever is too restrictive. Quantization can directly accelerate a fully resident model when it reduces weight traffic or activates more efficient hardware-native matrix kernels; backend/kernel selection, fused operations and graph execution can also improve the resident hot loop. The network still does not accelerate a resident model's decode path merely by supplying its weights. The additional acceleration comes from the representation and execution path selected after the weights are resident.

## 26. Competitive landscape: what WeightSwarm must beat, absorb, or orchestrate

The previous review's competitive framing remains valid but needs a more precise baseline set. WeightSwarm is not competing with one monolithic “local inference” product. It competes against specialist systems at each layer.

| Area | Strong current baseline class | What it already does | WeightSwarm response |
|---|---|---|---|
| GPU inference kernels | FlashInfer and runtime-native fused kernels | Specialized attention, GEMM, MoE, low-bit and sparse kernels; backend selection by hardware generation | Integrate and profile these first. Build custom kernels only where measured gaps remain. |
| Local serving/runtime | SGLang, vLLM, TensorRT-LLM, llama.cpp, ExLlama, MLX, other hardware-native engines | Scheduling, graph execution, kernels, quantized formats, speculative decoding, caching, device-specific optimizations | Be a planner/provider across runtimes; do not replace the best backend without evidence. |
| MoE SSD streaming | SGLang SSD Expert Pack and related expert-aware streaming paths | Contiguous expert pack, aligned direct I/O, pinned staging, asynchronous H2D, bounded GPU expert cache | Absorb the physical layout and I/O path; extend to verified LAN/WAN tiering and predictive cross-layer delivery. |
| MoE expert prediction | ProMoE, Pre-gated MoE, AdapMoE, APEX, DoMoE and related research | Hidden-state/cross-layer prediction, confidence-based prefetch, domain-aware routing tables, adaptive cache policy | Combine local signals, confidence, domain and task priors, cache pressure, transfer time and precision-cost models. |
| Adaptive expert precision | MoE-APEX and APRO-MoE | Dynamic or nested expert precision to avoid fetching/holding maximum precision for every expert | Make precision refinements first-class, content-addressed, cacheable and selectable under an explicit quality profile. |
| Speculative decoding | EAGLE, native MTP, DFlash, DSpark, DSpine, n-gram, suffix, adaptive verification | Different draft styles, per-request confidence and verification control | Build a runtime-aware method selector and benchmark every compatible method. Do not hard-code EAGLE/Medusa. |
| Weight quantization | llama.cpp imatrix/importance-aware quantization, GPTQ/AWQ/AutoRound/HQQ and NVIDIA ModelOpt AutoQuantize | Importance-aware and per-layer mixed precision; hardware-specific low-bit formats | Run a prebuilt-vs-prebuilt tournament; co-design quantization with actual backend kernels and model workload. |
| KV/prefix cache | SGLang HiCache, vLLM prefix caching, CPU/memory tier systems, recent KV research | Prefix reuse, hierarchical caching, cache quantization, cache-aware eviction | Optional runtime bridge, local/private by default. Do not confuse KV sharing with WeightSwarm's weight fabric. |
| Model acquisition/distribution | Model-serving caches, registries, P2P distribution, local model managers | Download acceleration and artifact caching | Preserve the network differentiator: immutable verified assets, peer aggregation, local import, expert-level streaming and population profiles. |

### 26.1 Direct MoE competitor: SGLang SSD Expert Pack

SGLang's August 29, 2026 SSD Expert Pack article describes a practical consumer-hardware MoE path: complete `(layer, expert)` payloads are laid out contiguously, read into preallocated aligned pinned buffers using `O_DIRECT`, transferred asynchronously to a GPU expert cache, and reused on cache hits. Its authors explicitly note that direct I/O does not increase SSD physical bandwidth; it removes a page-cache-to-pinned-memory traversal, a synchronization handoff, and page-cache pollution. [S1][S2]

The article reports the following results on one consumer machine (Intel Ultra5 230F, 32 GB RAM, 2 TB TiPro9000 SSD, RTX 5090 32 GB), with ten fixed requests sent one at a time, five Alpaca and five MMLU, temperature 0, and 200 output tokens:

| Model comparison | Prefill result reported | Decode result reported | Interpretation |
|---|---:|---:|---|
| DeepSeek-V4-Flash vs its stated baseline | 2.28× Alpaca; 3.39× MMLU | 6.92× Alpaca; 6.55× MMLU | Strong result for this setup and baseline; not a universal speedup. |
| Kimi-K3 vs llama.cpp | 6.96× Alpaca; 5.80× MMLU | 3.30× Alpaca; 3.52× MMLU | Cross-runtime comparison; must be reproduced and extended under matched runtime/hardware settings. |

The article also explicitly describes an important remaining limitation: in its current execution path, an expert-cache miss is awaited before the MoE kernel that consumes that expert launches. Reads and transfers for missing experts may overlap with each other, but the described path does not overlap that delivery with the consuming MoE compute. This is an important opportunity for WeightSwarm to investigate cross-step and cross-layer prefetch pipelines—without assuming the overlap is always possible. [S1][S2]

**WeightSwarm consequence:** Expert Pack-style storage and `O_DIRECT` are not optional exotic optimizations for the MoE tier. They should be a required baseline and a first-class execution format. WeightSwarm can add verified content addressing, LAN/WAN source selection, fragment recovery, peer-level replication, confidence prefetch and a shared performance model. It must not claim that the content-addressed network alone is faster than SGLang's local SSD hot path.

### 26.2 New expert-precision competitor: APRO-MoE

A December 10, 2026 preprint, APRO-MoE, describes a nested expert representation. Every expert has an executable low-precision base resident in memory; higher-precision refinement data is fetched from SSD only when the routing history and accumulated gating weight justify the upgrade. The paper reports, on its evaluated Qwen3.5 models, 10.0–20.9× request-level prefill throughput, 2.1–2.6× single-request decode rate, and at 16 concurrent requests up to 19.75× and 9.86× aggregate output throughput over the fastest evaluated SSD-offloading baselines for the two tested models. It reports MMLU and HellaSwag scores within 0.3 percentage points of its uniform high-precision baseline in its evaluation setting. These are paper-specific results, not portable guarantees. [S3]

This suggests a major WeightSwarm research direction:

- Store an always-executable base representation for each expert in a fast tier.
- Store refinement information (residuals, correction blocks, or a higher-precision expert variant) in slower local or swarm tiers.
- Use route confidence, gating contribution, task/profile requirements and available bandwidth to decide which experts warrant refinement.
- Reuse reconstructed refined experts across subsequent tokens/requests while their value exceeds cache opportunity cost.
- Preserve a clearly identified approximate/adaptive-precision mode and a full-quality mode.

This is more interesting than merely adding more Q4 files to a catalog. It makes the model's precision distribution adapt to actual runtime need.

### 26.3 Adaptive prefetch research: confidence and domain matter

- **MoE-APEX (ASPLOS 2026)** combines token-level dynamic expert loading, layer-level adaptive prefetch and sequence-level cost-aware caching, including substituting lower-precision variants for less-critical cache-miss experts. It reports 1.34×–9.75× decode speedups over the state-of-the-art offloading systems evaluated across its edge devices. This is an especially relevant competitor because it couples precision and offload rather than optimizing each separately. [S23]
- APEX uses a lightweight prefetch router and confidence model; its paper reports over 99% overlap accuracy and up to 26% lower per-token latency and 41% better energy-delay product in its correctness-preserving mode over its tested baselines. [S4]
- DoMoE builds domain-specific routing tables and balances prediction quality against prediction overhead; its paper reports 1.32× average throughput and a 1.22× expert-hit-ratio improvement in its evaluated settings. [S5]
- The prior ProMoE, Pre-gated MoE and AdapMoE mechanisms in the original documents remain relevant. Their predictions should be evaluated as a family of interchangeable predictors rather than treated as one universal routing heuristic.
- SGLang v1.0's December 2026 release highlights also show that modern serving engines are integrating hierarchical KV, adaptive speculation, low-latency execution, sparse-attention memory, low-bit attention/GEMM/MoE kernels and SSD Expert Pack. This is a reminder that the benchmark target is a moving runtime stack, not a frozen list of older algorithms. [S24]

A predictor that is accurate but too expensive is not a speedup. A predictor with excellent recall but excessive false positives can evict useful experts or saturate the storage bus. WeightSwarm must optimize **net saved critical-path time**, not prediction accuracy in isolation.

## 27. New first-class engine: the WeightSwarm Execution Planner

The main conceptual change is to create a control-plane component that chooses an entire executable configuration, not isolated settings.

Suggested name: **WSEP — WeightSwarm Execution Planner**. The internal runtime component can remain `ws-infer`; WSEP describes the role and objective, not necessarily a new crate.

### 27.1 Joint decision vector

For a given model and request/workload, the planner considers:

```text
ExecutionPlan = {
  model_artifact,
  quantization_or_precision_profile,
  backend_and_kernel_family,
  device_and_layer_placement,
  speculative_method_and_verify_budget,
  attention_and_KV_policy,
  expert_pack_and_expert_cache_policy,
  prefetch_horizon_and_confidence_threshold,
  batch_and_request_schedule,
  graph_or_compile_specialization,
  memory_reservations,
  power_thermal_policy,
  model_and_adapter_resident_set,
  fallback_and_rollback_plan
}
```

Not all fields apply to every architecture. Dense models do not need expert policies; models without draft support do not need speculative pairs; pure-local mode does not use WAN placement. The planner chooses from valid combinations only.

### 27.2 Why a joint plan is better than independent optimizers

Independent optimizers can conflict:

- A quantizer chooses a format that fits VRAM but has no fast kernel on the installed GPU.
- A speculative drafter improves single-user latency but consumes memory needed for KV cache or the target's resident hot set.
- A graph-capture strategy reduces launch overhead but reserves too much VRAM and lowers concurrency.
- An aggressive prefetch policy loads experts that are soon evicted by a model swap.
- A scheduler batches requests to maximize aggregate throughput but damages interactive TPOT.
- A quantized expert base lowers storage bytes but adds dequantization work on every use.

WSEP evaluates the **combined plan** with a cost model and rejects improvements that create a larger cost elsewhere.

### 27.3 Control-loop architecture

1. **Probe:** detect accelerator, memory topology, available kernels, driver/runtime, storage, OS, power/thermal status and link capabilities.
2. **Resolve:** find compatible model artifacts, quant packs, expert packs, draft methods, adapters and runtime backends.
3. **Predict:** estimate workload shape, concurrency, prefix reuse, expert demand, expected model transitions and request deadlines.
4. **Plan:** generate a small candidate set using measured cost tables and learned priors.
5. **Prepare:** reserve memory, warm kernels/graphs, stage weights, cache experts, attach drafts and start prefetch.
6. **Execute:** observe runtime events without placing control-plane work in the token-critical path.
7. **Measure:** record per-request metrics, quality/acceptance signals, stalls, copy time, cache hits, energy and memory pressure.
8. **Adapt:** update the next plan with hysteresis and bounded changes; avoid oscillation or unexpected mid-response behavior.
9. **Validate:** periodically run low-impact canaries or replay benchmarks and roll back regressions.

### 27.4 Planner must be fast and safe

The planner should not perform expensive search on each token. Use a two-timescale design:

- **Slow loop:** installation, model import, idle time, session start, hardware change, or profile change. Runs calibration, backend search, quantization choice, graph capture and plan preparation.
- **Fast loop:** per token/batch/request. Uses constant-time or bounded-cost decisions: expert cache admission, speculative verify length, request priority and prefetch dispatch.

No heavy Python control logic, filesystem metadata scans, network DHT lookups, or profiling should occur on the GPU execution critical path. Precompute and cache all necessary decisions.

## 28. Profiles, balance and the multi-objective optimizer

Keep the existing performance-profile and balancing idea, but make it a core system contract rather than a table of recommendations.

### 28.1 Profiles are explicit objective functions

WeightSwarm should provide these profiles, with user-selectable preferences and an automatic mode:

| Profile | Primary objective | Guardrails |
|---|---|---|
| **Balanced (default)** | Best useful performance across TTFT, TPOT, throughput, quality, memory and energy | Stable quality floor; bounded memory; avoid extreme trade-offs |
| **Interactive** | Minimize TTFT and p95/p99 TPOT for one user | Limit batching delay; favor fast resident hot set and low-overhead speculation |
| **Maximum single-session speed** | Maximize one request's decode speed | Permit more draft memory/compute if net gain is measured |
| **Aggregate throughput** | Maximize completed tokens or requests per second at target SLO | Continuous batching, admission control and fairness |
| **Quality-first** | Preserve maximum task quality subject to hardware | Higher precision, conservative adaptive expert refinement, no lossy shortcuts |
| **Long-context / agentic** | Minimize repeated prefill and tool-loop wall-clock | Prefix/KV reuse, cache-aware prompt handling, stable resident model sets |
| **Memory-constrained** | Make the largest useful workload fit with tolerable stalls | Expert streaming, adaptive precision, strict cache budget and prefetch confidence |
| **Energy / thermal** | Minimize joules per useful token and throttling | Power-aware placement, batch timing and device choice |
| **Offline / privacy-first** | Best performance with network/telemetry disabled | Local model import, local priors and local caches only |
| **Workflow completion** | Minimize total task completion time | Model cascades, router/coder/verifier schedule, predictive warm-up and adapters |

### 28.2 Maintain a Pareto frontier

Do not collapse every candidate into one universal “WeightSwarm score.” Maintain a Pareto set across:

- task quality / pass rate / perplexity or agreed validation metric;
- TTFT and p50/p95/p99 TPOT;
- single-stream decode rate;
- aggregate output throughput and goodput under SLO;
- peak and steady-state GPU/CPU/RAM/VRAM usage;
- storage bytes and network bytes per request;
- energy per useful output token;
- stability and variance across runs.

The profile chooses a point or a constrained region on that frontier. Users should be able to inspect why a setting was selected and pin a configuration.

### 28.3 Hysteresis and session stability

Do not change quant, model, or semantic behavior unexpectedly in the middle of a response. Within-session safe adaptation may include speculative verify budget, cache policy, prefetch horizon, and batch scheduling. Changes to weight precision or expert approximation should follow the user's selected policy and documented layer/token boundary rules; fidelity escalation should default to a session restart unless a validated nested representation supports safe refinement.

### 28.4 Profiles are hardware- and software-specific

A profile key must include more than “GPU class”:

```text
(model hash, tokenizer hash, quant artifact hash,
 runtime + version, backend + kernel version,
 accelerator model + memory size + topology,
 driver + firmware, CPU + NUMA topology,
 storage device + filesystem + direct-I/O capability,
 power/thermal mode, OS, batch/concurrency,
 context-length band, task/workload class, sampling policy)
```

A public aggregate can be coarser for privacy, but local measurements should retain the detailed compatible key. Population aggregates are only priors, not guarantees.

## 29. Quantization: the direct prebuilt-Q4-versus-prebuilt-Q4 competition

This is a central new workstream. Separate three distinct questions that were previously blended together:

1. **Artifact acquisition:** Is a published quant faster to fetch, or should it be generated locally from a source pack?
2. **Quantization quality:** At a given effective bit budget, which quantizer preserves the most task quality?
3. **Inference execution speed:** Given a ready-to-run quantized checkpoint, which artifact/backend/kernel combination actually produces the fastest useful inference?

The user’s direct question concerns the third, and it must be benchmarked as **prebuilt versus prebuilt**.

### 29.1 The fair Q4-vs-Q4 tournament

For a chosen exact source model and hardware target, compare at least:

| Candidate | Example | What it tests |
|---|---|---|
| Upstream best prebuilt Q4 | Strong community GGUF Q4_K_M / IQ variant, or backend-native AWQ/GPTQ/EXL2 W4 path | Existing best available reference, not a weak default |
| WeightSwarm prebuilt Q4 | Generated offline using selected calibration and importance data | Whether WeightSwarm quantization process improves same-budget quality or speed |
| WeightSwarm execution-aware mixed Q4 | Per-layer/per-tensor/per-expert assignments with effective average near the chosen Q4 budget | Whether non-uniform precision produces a better quality–speed point |
| Backend-native low-bit candidate | FP4/NVFP4/MXFP4 or architecture-supported W4A16/W4A8 | Whether hardware-native formats execute faster than generic 4-bit formats |
| Higher-precision reference | FP8/BF16 or corresponding reference | Quality and throughput ceiling |
| Lower-precision reference | Q3/Q2/other supported low-bit | Fit/throughput boundary and quality degradation |

Do not assume that “Q4” means identical precision. A nominal 4-bit checkpoint may have different effective bits-per-weight because of scales, group metadata, zero-points, outlier tensors, unquantized embeddings, high-precision layers, padding, and packing. Report both nominal format and actual effective BPE / bytes per parameter.

**Source-lineage rule:** ideally, create the WeightSwarm candidate from the same original BF16/FP16 (or stronger canonical) source used to create the upstream quant. Do not re-quantize an upstream Q4 into another Q4 and then claim a fair quality comparison; that can stack quantization error. If only a pre-quantized source exists, record its exact provenance and compare it as a separate conversion experiment. Repacking an existing Q4 into a better runtime layout may improve load or execution without improving the information quality of its weights.

### 29.2 Three mandatory comparison tracks

**Track A — Same backend and same runtime.** Hold hardware, driver, runtime version, kernel selection policy, prompt, batch, context, sampling and concurrency constant. Compare the packs through the same backend where supported. This isolates differences in weight representation, memory traffic and quantization layout.

**Track B — Best supported production stack for each artifact.** Let each format use its best supported backend and kernel. This answers what a user should actually run. It does not isolate quantization alone, so report it separately.

**Track C — Quality matched.** Choose candidates that fall within a declared task-quality tolerance or equivalent held-out evaluation band. A WeightSwarm Q4.6 that preserves quality may be compared against an upstream Q4_K_M; a lower nominal bit count can still be a fair quality-matched contender. Report the effective BPE and exact task results.

Add two additional resource views:

- **Same effective BPE:** equalize actual stored weight bits per parameter, including metadata and exceptions.
- **Same memory budget:** compare the fastest quality-valid artifact fitting the same VRAM/RAM budget.

Never blend the results of these tracks into one multiplier.

### 29.3 What can make WeightSwarm Q4 faster than upstream Q4?

A new quantizer alone does not guarantee faster inference. If both artifacts use the same format, same tensor layout and same kernels, runtime differences may be negligible. WeightSwarm can win only through measurable differences such as:

1. **Lower effective bit cost at equal quality:** use better calibration and per-layer/per-tensor sensitivity to reduce bytes read without unacceptable quality loss.
2. **Hardware-native representation:** select a format the target GPU/CPU can multiply efficiently rather than one that requires expensive unpacking or dequantization.
3. **Kernel-friendly grouping:** choose block/group sizes that map well to the backend's tile sizes, alignment and vector widths.
4. **Outlier-aware packing:** retain sensitive outlier channels/blocks at higher precision while lowering the rest, if this improves the quality–speed point and the kernel supports it efficiently.
5. **Per-layer and per-expert assignments:** assign precision based on sensitivity and actual runtime contribution, not a uniform global bit width.
6. **Backend-native layout:** serialize tensors in the order, stride, tiling and packing format expected by the selected kernel to avoid runtime transposes or repacking.
7. **Fused dequantization and matrix multiplication:** avoid separate unpack/dequant passes where the accelerator supports fused low-bit operations.
8. **Activation-aware formats:** select W4A16, W4A8, W8A8, FP8, NVFP4/MXFP4 or other supported combinations based on kernel support, not storage size alone.
9. **Cache alignment and expert locality:** arrange hot groups so fewer cache lines, pages, reads and H2D operations are needed.
10. **Workload-specific calibration:** preserve the quality of the tasks the selected profile actually serves, while preventing overfitting to the public calibration set.

### 29.4 Quantization–kernel co-design

The quantizer must optimize a target execution contract, not just reconstruction error. Its output should be evaluated by:

- quality loss / task metrics;
- actual bytes transferred from memory;
- unpack/dequantization time;
- kernel occupancy and tensor-core/vector utilization;
- memory bandwidth and cache-line behavior;
- launch count and intermediate allocations;
- per-layer and per-expert time;
- end-to-end TPOT and throughput.

A format with lower perplexity loss can still be slower. A smaller file can still be slower. A nominal 4-bit format can be slower than FP8/BF16 if the backend has excellent native high-precision kernels but inefficient low-bit dequantization. Conversely, a native FP4/INT4 kernel can be markedly faster if the hardware path is optimized.

### 29.5 Methods to benchmark, not to assume

The quantization tournament should include, where architecture and runtime support permit:

- GGUF families including Q4_K_M and IQ families, with importance-matrix calibration;
- GPTQ and AWQ variants;
- EXL2 where the ExLlama backend is relevant;
- AutoRound/HQQ and other supported post-training methods;
- backend-native FP8 and FP4 variants;
- NVIDIA NVFP4 / MXFP4 on compatible generations and software stacks;
- mixed-precision per-layer and per-tensor formats;
- per-expert mixed precision for MoE;
- model-family-specific formats such as ternary/BitNet only when the model was trained or adapted for that representation.

Current toolchains already provide important parts of this space: llama.cpp supports importance-matrix-guided quantization, tensor overrides and target bits-per-weight; Hugging Face lists several quantization families; NVIDIA ModelOpt AutoQuantize searches per-layer assignments under an effective bit budget. WeightSwarm must therefore go beyond “we also support mixed precision.” Its differentiator is the joint choice of quant, runtime, kernel, workload profile, caching and artifact distribution. [S6][S7][S8][S9]

### 29.6 The quantization manifest must be execution-aware

A prebuilt WeightSwarm artifact should carry:

- source model root hash, tensor schema and tokenizer hash;
- quantizer name/version/commit and exact recipe;
- calibration corpus identifier/hash and license/provenance metadata (never user prompts);
- per-layer/per-tensor/per-expert dtype and group-size assignments;
- effective BPE, total bytes, outlier/high-precision exceptions;
- scale/zero-point encoding, layout, alignment and packing metadata;
- supported accelerator families, runtime versions, backend and kernel compatibility;
- measured quality metrics and confidence intervals;
- TTFT, TPOT, decode throughput, prefill throughput, peak memory and energy profiles;
- whether inference is exact with respect to the quantized artifact or includes additional approximation such as adaptive precision.

The canonical content-addressed model manifest and the execution-specific artifact manifest should be distinct but linked. One model may have many backend-specific execution packs. Do not force a single “universal quant” that sacrifices every backend's native layout.

### 29.7 Derived quantization stays—but it is a separate cost path

The original fetch-versus-derive break-even optimizer remains. Evaluate:

- already available prebuilt variant in local cache;
- prebuilt variant on LAN;
- prebuilt variant from multiple swarm peers;
- local derivation from already-local canonical source;
- remote source fetch followed by local derivation;
- streaming derivation in chunks where dependencies allow;
- reusing an already-generated identical variant from a LAN cache.

For the **inference speed test**, quantization is done beforehand. The online user should not pay quantizer compute unless no suitable prebuilt artifact exists or derivation wins the time-to-ready calculation.

### 29.8 Nested precision and residual refinement

Research direction: represent a tensor/expert as an executable base plus optional refinement payloads. The base can be e.g. a low-precision executable representation, with residual bitplanes or correction blocks allowing a better approximation when fetched and fused/reconstructed.

Potential benefits:

- all experts can have a small executable baseline;
- high-value experts can be upgraded without fetching a full higher-precision copy;
- swarm/WAN transfer fetches only missing refinement data;
- a LAN cache can retain common refinement layers;
- runtime can choose refinement per layer/expert according to profile and confidence.

Open engineering challenges:

- reconstruction and dequantization cost may exceed bytes saved;
- residual layout must map to efficient fused kernels;
- refinement boundaries and accumulation order affect numerical behavior;
- mixed precision within a sequence may affect output quality or reproducibility;
- exact equivalence to a full higher-precision model is not guaranteed unless representation math and kernel behavior explicitly provide it.

This should be a research prototype, initially limited to MoE expert groups where demand is sparse and the APRO-MoE pattern provides a direct comparator.

## 30. ExpertPack: make the MoE weight layout a first-class artifact

### 30.1 Why generic chunks are not the hot-path layout

The canonical storage graph should remain content-addressed and deduplicated at tensor/chunk level. But the best *execution read unit* may be a complete expert, layer group or block, not an arbitrary chunk. An expert computation typically needs several associated projections together. Reading scattered tensor ranges, then assembling them, can add seeks, copies, syscalls, bookkeeping and synchronization.

Use two related representations:

1. **Canonical data graph:** immutable content-addressed tensors/chunks; authoritative integrity and deduplication source.
2. **ExecutionPack:** an optional materialized, backend-specific layout that groups the bytes the runtime needs together (e.g. all roles for one `(layer, expert)`), with aligned offsets and a compact index.

ExecutionPack is derived and rebuildable; it must not replace the canonical graph or become the only integrity root.

### 30.2 Proposed ExpertPack structure

For each model and compatible backend:

- contiguous block per `(layer, expert)` containing all required projection tensors;
- optional separate blocks for shared experts, router, attention and dense/shared components;
- alignment metadata for disk direct-I/O and H2D requirements;
- block checksums and references to canonical tensor/chunk hashes;
- per-expert precision variant and optional refinement payload references;
- expert-to-offset index with exact size, padding and alignment;
- optional quantized prepack optimized for GPU kernel and memory layout;
- pack version, source root hash, backend compatibility and creation recipe.

The canonical chunks prove what the pack should contain. At creation, verify the assembled pack against those references. During reads, verify per-block hashes or authenticated block checksums before the data is admitted to a trusted execution buffer.

### 30.3 Direct-I/O and pinned-buffer pipeline

Where platform/filesystem/storage support permits:

1. Preallocate aligned pinned host staging buffers.
2. Open expert pack using direct I/O (e.g. `O_DIRECT`) with all file offsets, read lengths and buffer addresses satisfying platform alignment constraints.
3. Issue asynchronous reads for predicted experts.
4. Verify the block while overlapping data movement where safe.
5. Launch asynchronous H2D transfers into pre-reserved GPU expert-cache slots.
6. Signal readiness through events/futures; consuming kernels wait only for required experts.
7. Recycle staging buffers through a ring/slot pool.

Fallback to buffered I/O or another OS-native async path when direct I/O is unsupported or slower. Do not assume the alignment contract is always 4096 bytes; query/validate the actual device/filesystem contract. Direct I/O may reduce page-cache copies and pollution, but it does not increase physical SSD bandwidth. [S1][S2]

### 30.4 Add pipeline overlap that the baseline does not yet provide

SGLang's published current path notes that the selected expert miss is awaited before the consuming MoE computation, despite overlapping reads of different missing experts. WeightSwarm should test a deeper pipeline:

- **Prefill:** after routing for the current layer/batch is known, begin transfer of experts predicted for the next layer(s) while current layer compute continues. For a batch, prefetch the union of expert IDs required by all active sequences, but rank by expected reuse and deadlines.
- **Decode:** use current-layer hidden states and cross-layer router prediction to fetch candidate next-layer experts before the sequential dependency reaches them.
- **Inter-request:** aggregate likely expert demand across active requests; one fetched expert serves every request that needs it, where model/version/precision are identical.
- **Speculative branch:** when target verification will evaluate candidate sequences, prefetch only if the expected accepted branch justifies transfer; cancel or demote abandoned branch requests.
- **Cache-pressure aware:** do not fetch an expert that is likely to be evicted before use.

This is a measured hypothesis, not a guaranteed pipeline. Layer dependencies, router timing and available compute slack determine whether overlap is possible.

### 30.5 Expert cache admission and eviction

Replace plain LRU as the only decision with a cost-aware value:

```text
expert_value ≈ P(reuse before eviction) × expected miss penalty
               × expected request count
               × quality/precision value
               - bytes held × opportunity cost
               - load/compute cost
```

Inputs can include:

- local recent route frequency and recency;
- accumulated routing/gating importance;
- expert reuse across concurrent requests;
- domain/task-class routing priors;
- prefetch confidence and prediction age;
- current SSD/peer read latency and cache pressure;
- expert precision tier and upgrade benefit;
- expected model/session lifetime.

Use a byte-weighted policy because experts can have different sizes. Add admission filters to prevent one-off experts from polluting VRAM. Use probationary and protected segments, frequency sketches, and explicit pins for current active computations.

## 31. MoE execution: confidence, precision, domain, sharing and placement

### 31.1 Unified expert demand estimator

Combine, rather than choose one, these signals:

- exact current router selections (ground truth for the current computation);
- cross-layer gate prediction;
- hidden-state prefetch predictor;
- domain/task-class expert priors;
- swarm population expert histograms as cold-start priors;
- recent local sequence history;
- speculative candidate context when compatible;
- current concurrent-request batch union.

The aggregate predictor should output a probability distribution and confidence, not just a top-k list.

### 31.2 Cost-aware prefetch threshold

For candidate expert `e`, prefetch only when the expected benefit is positive:

```text
expected_saved_time(e)
  = P(e used before deadline) × miss_cost(e)
    - transfer_cost(e) - verification_cost(e)
    - cache_displacement_cost(e) - predictor_cost(e)
```

Use separate policies for:

- local NVMe;
- LAN cache peer;
- WAN swarm peer;
- base-precision expert;
- precision refinement;
- low-latency interactive deadline vs throughput-oriented batch.

A remote prefetch might be worthwhile into NVMe but not worthwhile directly into scarce VRAM. A local SSD prefetch may be useful at lower confidence than a WAN prefetch because its latency is shorter. A false positive in VRAM also has a more expensive opportunity cost than a false positive in L3.

### 31.3 Domain-aware expert prior

DoMoE suggests that route history is domain dependent and that comparing a token to a global history may create unnecessary predictor overhead. WeightSwarm can maintain compact, privacy-preserving domain/task-class profile sketches at local scope and optionally share aggregated cohort distributions. The system should:

- use prefill-level embedding or task classification to choose a small candidate domain table;
- avoid searching the whole token/expert history on every layer;
- adapt predictor horizon based on measured confidence;
- let actual router outcomes rapidly override stale priors;
- keep domain labels and prompts local by default; share only thresholded aggregates if users opt in.

Do not require a hand-labeled domain taxonomy for every request. A lightweight task-class classifier or learned compact prototype may be sufficient, but its cost must be measured.

### 31.4 Adaptive precision per expert

Implement the APRO-MoE / MoE-APEX idea as a distinct precision controller:

- retain an executable low-precision base representation for all experts if it fits the chosen budget;
- maintain higher-precision full variants or residual refinements in NVMe/LAN/WAN;
- select upgrades based on gating contribution, expert sensitivity, accumulated importance, task quality requirements, and reuse;
- stage likely refinements while base experts run;
- prioritize high-probability, high-impact experts;
- allow quality-first users to pin high precision and disable approximation;
- report when an approximate adaptive precision path is active.

Possible extension: refine precision as a per-expert staircase (e.g. low-bit base → medium refinement → high-precision full) rather than binary high/low. Optimize the quality gain per byte and per millisecond of refinement.

### 31.5 High-value experts and WAN placement

The swarm's unique advantage is network-wide availability. For popular models:

- replicate hot base-expert packs across peers with low RTT and good uptime;
- place less popular expert refinements at lower replication or larger cold tiers;
- keep routing statistics separate from placement decisions so popularity does not become a self-fulfilling monopoly;
- ensure rare experts remain reconstructible through erasure-coded redundancy;
- consider regional/LAN hot sets for privacy, legal and latency reasons;
- use deadline-aware hedged fetches only for misses whose expected stall cost justifies redundant traffic.

The peer network should deliver **expert-level execution blocks**, not only generic tensor files. Canonical hashes still govern authenticity and deduplication.

## 32. Speculative decoding: expand from auto-pairs to a method portfolio

The old E2 design should become a speculative-method portfolio. Current vLLM documentation lists model-based drafters including EAGLE, MTP, DFlash and DSpine, plus draft models, n-gram, suffix, dynamic speculative decoding, adaptive verification and per-request acceptance metrics. It explicitly notes that method selection depends on model family, traffic, hardware and sampling settings. [S10]

### 32.1 Candidate classes

| Class | Examples | Advantage | Cost / caveat |
|---|---|---|---|
| Target-native prediction heads | MTP | No separate general drafter if trained into target model; strong compatibility | Only available for compatible target checkpoints and runtime |
| Hidden-state-conditioned drafters | EAGLE-family | Strong draft quality using target-side features | Extra draft compute, memory and compatibility requirements |
| Parallel block-diffusion drafters | DFlash / DFlash2 and related | Draft multiple tokens in one forward step; target context/KV features improve acceptance | Dedicated compatible drafter and target integration; not universal |
| Confidence-calibrated block drafting | DSpark-style | Can vary verified block length by per-position confidence | Requires good confidence calibration and runtime support |
| N-gram / suffix | N-gram, suffix matching | Very low model-side overhead; can exploit repeated code/text/history | Workload-specific and limited when output has low repetition |
| Small independent draft model | Draft model | Broad and flexible pair ecosystem | Draft compute may outweigh saved target work, especially on weak hardware |
| Parallel multi-drafter / tree methods | PARD and related | Explore multiple candidate continuations or drafter structures | Can increase memory/verification work; needs task/hardware evaluation |
| Custom task-specialized drafter | Community/custom speculators | Could optimize for code, math, structured output or a target family | Requires training, testing, distribution and support maintenance |

DFlash's paper describes a lightweight block-diffusion draft model conditioned on target-model context features and reports over 6× lossless acceleration across its evaluated models/tasks, up to 2.5× higher than the compared EAGLE-3 setup. The LMSYS follow-up shows task-specific end-to-end comparisons and highlights target KV injection as an acceptance improvement. These are research/deployment results under particular tests, not universal multipliers. [S11][S12]

### 32.2 Adaptive verification must be first-class

vLLM's current adaptive verification feature profiles the cost of different verification shapes and selects the number of speculative positions to maximize expected accepted tokens per second. It can use a confidence head, online acceptance estimator, or observed suffix acceptance statistics. [S13]

WeightSwarm should use the same general principle:

- predict acceptance probability per draft position;
- estimate the verify cost for the current batch shape and hardware;
- account for target-model compute, drafter compute, memory pressure and batch concurrency;
- allocate a variable verify budget across requests;
- stop drafting early when marginal expected accepted tokens are not worth the cost;
- learn from per-request acceptance, not only pair-wide averages.

The swarm's cohort statistics should pick promising candidates initially; local online calibration should quickly take over.

### 32.3 Speculation selection objective

For candidate method `m`, estimate:

```text
net_gain(m) = expected_target_steps_avoided
              - draft_cost(m)
              - verification_cost(m)
              - extra_memory_cost(m)
              - scheduler_interference(m)
```

The real optimizer predicts p50/p95 user TPOT and aggregate throughput at the expected concurrency, not only average acceptance length. A method can improve one user's TPOT while reducing server throughput; the selected profile determines which trade-off is acceptable.

### 32.4 Synergies with MoE routing: use target-side information, not token guesswork

The earlier statement “draft tokens imply target expert routes” is too strong. Token identity alone does not determine hidden states or router logits. A valid design needs one of:

- target hidden-state features shared with a compatible drafter;
- target-side partial computation to predict next-layer routing;
- a trained route predictor calibrated against the target model;
- probabilistic routing priors used only to stage candidates, with exact target routing determining correctness.

DFlash-style target feature/KV injection suggests a useful integration surface for speculation and MoE prefetch, but only for compatible model pairs and implementations. The system must not claim that speculative token text directly reveals the target's expert choices.

### 32.5 Draft artifact catalog and pair profiles

A speculative artifact should include:

- exact target-model hash and target revision;
- supported target quantization formats and runtime versions;
- draft architecture/config/hash;
- required target hidden-state or KV-injection interface;
- supported sampling/verification semantics;
- measured acceptance distribution by task/context/concurrency;
- draft memory and compute costs;
- quality/correctness class (exact verification vs explicitly lossy method);
- compatible kernel/backend versions.

E2 becomes a portfolio resolver, not “attach the top pair by global acceptance rate.”

## 33. Resident-model acceleration beyond speculative decoding

This section focuses on users with full local models already stored or resident. Weight distribution itself is not the hot-loop accelerator; the runtime execution stack is.

### 33.1 Backend and kernel portfolio

The best runtime depends on model family, accelerator, quant format, concurrency and task. WeightSwarm should discover and benchmark existing best backends before building replacements:

- FlashInfer and runtime-native attention/GEMM/MoE kernels;
- SGLang and vLLM execution paths for supported GPUs and model families;
- TensorRT-LLM where the NVIDIA hardware/software stack supports the model and precision;
- llama.cpp for GGUF, CPU and consumer/local workflows;
- ExLlama where its formats and GPU paths fit;
- MLX/Metal for Apple Silicon;
- ROCm-native paths for AMD GPUs;
- Intel AMX/VNNI/oneDNN/other optimized CPU backends where applicable.

FlashInfer's December 16, 2026 release notes show continued addition of specialized attention, sparse attention, MLA prefill, MoE, all-reduce and low-bit paths for new accelerator generations. This is evidence of how rapidly hardware-specific kernel specialization is moving; WeightSwarm should integrate and profile rather than assume one general kernel is optimal. [S14]

### 33.2 Kernel auto-selection and autotuning

For each model/shape/hardware key, benchmark candidate:

- attention backend and tile/block sizes;
- GEMM backend and matrix tile configurations;
- MoE grouped-GEMM backend;
- activation, normalization and rotary kernels;
- fused sampling/logits processing where supported;
- quantized GEMM/dequant path;
- memory layout and prepacking;
- multi-GPU collective and all-reduce configuration.

Persist selected kernels and performance data. Re-run only when hardware, driver, runtime or workload changes enough to invalidate the profile. Use safe online canaries; do not let autotuning randomly alter production behavior.

### 33.3 CUDA Graphs, compile and warm-up

Capture and reuse execution graphs for common prompt/batch shapes where supported. Add:

- session-start graph warm-up;
- graph caches keyed by model/backend/shape/context/batch;
- piecewise graph capture for dynamic portions;
- torch.compile or equivalent ahead-of-time compilation when beneficial;
- kernel compilation/preloading during idle time;
- graph-aware memory budgeting.

Graph capture is not free: captured variants and padding may consume VRAM, reduce concurrency or waste compute. Keep only the graphs with measurable net value. Use lazy or bounded specialization rather than capturing every possible shape.

### 33.4 Prefill and decode require separate optimization plans

Prefill is typically large matrix work over many prompt tokens; decode is often small-batch, sequential and memory-bound. They can prefer different kernels, batch policies and resource placements.

For local hardware, investigate:

- chunked prefill to protect interactive decode latency;
- continuous batching and iteration-level scheduling;
- separate prefill and decode kernel profiles;
- transfer/compute overlap between layers and devices;
- prefill on one local GPU and decode on another only when the model, KV transfer and local interconnect costs justify it;
- CPU/NUMA placement for tokenizer, sampling, staging and routing support tasks.

Any split should remain inside the user's trusted local system or explicitly configured private cluster; it is not a reason to move default inference compute into the public swarm.

### 33.5 Sampling, tokenizer and structured-output path

On small models, the bottleneck may not be the main GEMM. Examine:

- tokenization and detokenization cost;
- logits transfer from GPU to CPU;
- top-k/top-p/temperature processing;
- grammar-constrained or JSON-schema decoding;
- repetition penalties and custom logits processors;
- synchronization between sampler and GPU.

Fuse supported sampling operations, keep logits processing on-device where appropriate, avoid repeated host/device round-trips, cache compiled grammar state and reduce per-token allocations. Preserve exact sampling semantics; any changed sampling implementation needs equivalence tests.

### 33.6 Memory planning for a fully resident model

A resident model can still be slower due to poor memory budgeting, paging, fragmented allocations, KV-cache contention, unnecessary copies or graph workspace. Reserve and account for:

- model weights and quantized scratch buffers;
- KV cache and prefix-cache allocations;
- speculative drafter and candidate buffers;
- graph capture memory and workspaces;
- GPU expert cache for MoE;
- transfer/staging buffers;
- activation and temporary tensor memory;
- driver/runtime/OS reserve.

E1 should evolve from “largest quant that fits” into a **joint resident-set budgeter**. It must include the target, draft, adapters, hot experts, graph pools, KV cache, workspace and concurrency. A Q4 target that fits alone but forces KV eviction or disables useful speculation may be inferior to a slightly smaller or differently mixed-precision plan.

### 33.7 Attention algorithm, sparsity and architecture-aware execution

The planner must not treat every model as a dense Transformer with one generic attention path. For a compatible architecture, benchmark and select among:

- FlashAttention-style fused tiled attention and the runtime's best decode attention kernel;
- grouped-query and multi-query attention layouts where the model architecture already uses them;
- Multi-head Latent Attention (MLA) paths for models trained with MLA;
- sliding-window and local attention for architectures that define those semantics;
- block-sparse or query-sparse attention when the model supports sparse indexing and the kernel is efficient;
- linear/recurrent/state-space paths for Mamba or hybrid architectures;
- long-context attention backends selected by sequence length and batch shape.

These are not post-hoc switches that can be applied to any model without changing its semantics. The architecture, checkpoint and runtime must support the path. The December 2026 FlashInfer release stream is a useful indicator of active specialization in sparse attention, MLA, Mamba/KDA and low-bit MoE. [S14]

### 33.8 Structured sparsity and conditional computation

Research two distinct categories and keep their claims separate:

1. **Hardware-supported structured sparsity:** N:M/2:4 or other structured patterns that a particular accelerator/kernel can skip efficiently. This can reduce matrix work, but only where the hardware and kernel support the exact sparse layout and the model tolerates the pruning/quantization procedure.
2. **Unstructured weight or activation sparsity:** may reduce theoretical nonzero operations but can be slower if indexing, irregular memory access and low utilization outweigh skipped arithmetic. Do not assume sparse means fast.

For suitable model families, evaluate activation sparsity, structured pruning, expert/channel pruning and token/patch pruning. These are quality-changing unless the method is mathematically exact for the architecture. Keep them in explicitly labeled approximation profiles, and compare task quality plus end-to-end speed—not FLOPs alone.

## 34. KV cache and prefix optimization: add a separate runtime bridge

The original WeightSwarm documents place KV caching outside the weight-distribution core. Keep that boundary. However, because the user now wants the full local-inference acceleration opportunity, provide an **optional local KV/prefix optimization adapter**. It is not part of the public weight swarm and must not export prompt-derived KV data by default.

### 34.1 Why it matters

In long-context and agentic workflows, repeated prefixes can make prefill a larger cost than decode. Caching reusable KV state can reduce TTFT without changing model weights. SGLang HiCache and vLLM prefix caching already make this an established baseline class, so WeightSwarm should integrate with it rather than claim the idea as unique. [S15]

### 34.2 December 2026 research signals

- TileKV focuses on the *cost of reading cached KV*, not only cache capacity. It stores INT8 KV in a way that an Intel AMX matrix engine can consume directly, avoiding repeated conversion; its paper reports up to 48.3× goodput over vLLM on its CPU benchmark. This is a specialized CPU-serving result, not a general GPU multiplier. [S16]
- CoRE/APP coordinate KV residency and prefix eviction for agentic coding workloads. The paper reports up to 38% lower mean TTFT with a host tier and 52% without one for CoRE, and up to 34% from APP alone in its tested workloads. [S17]
- NVIDIA AutoQuant KV uses layer-wise mixed precision for KV under an average bit budget. The lesson is to measure cache-read performance and quality, not just bytes saved. [S18]
- KVCC explores integrating multiple KV-cache optimizations through a compiler/DSL-style approach; it suggests a connector and policy abstraction rather than one-off hand integrations for every technique. [S19]

### 34.3 WeightSwarm-local KV bridge architecture

- use runtime-owned KV APIs (vLLM/SGLang/other supported cache manager) and preserve their correctness/versioning rules;
- keep data local by default; optional sharing only within a user-trusted LAN/workgroup with explicit opt-in and encryption;
- use exact model, tokenizer, layer, adapter, RoPE/position, attention-mask and context identity in cache keys;
- avoid cross-session leakage; bind KV to user/session/security scope;
- support GPU → host RAM → local NVMe tiers when backend supports it;
- choose K and V precision separately by layer/head sensitivity and the actual attention kernel;
- optimize read reuse and memory layout alongside compression;
- evict based on expected prefix reuse, workflow state and invalidation events, not LRU alone.

Do **not** upload KV caches or prompts to the public swarm by default. WeightSwarm's public network should distribute immutable model assets, not private conversation state.

### 34.4 Keep the separation clear

`ws-weights` handles model weights, experts, adapters, drafts and execution packs. `ws-kv-bridge` is an optional runtime integration. The latter can make a user's local workflows faster but should have separate security, correctness and benchmark claims.

## 35. Model/workload-level optimization: reduce work before making kernels faster

The fastest token is often a token the system did not need to generate with the largest model. These methods change task execution and therefore need explicit quality and semantic reporting.

### 35.1 Model cascade and specialist routing

Use a small model/router to handle easy or classifiable requests and escalate to a larger model only when confidence or task difficulty requires it. Maintain a task-level quality gate and fallback. This can improve requests-per-second or task completion time but may not improve per-request speed on difficult queries.

### 35.2 Early exit and adaptive depth

Investigate layer exit, adaptive computation, token-level early exit or specialist routing where supported by model architecture and validated quality. Treat as approximate/task-changing unless the model design provides exact semantics. Never present this as a transparent acceleration if it changes outputs or accuracy.

### 35.3 Context compaction and prompt reuse

For agentic workflows, reduce redundant prefix input through context compaction, retrieval, structured state, prompt caching and prefix/KV reuse. Preserve necessary task information and report quality. The optimizer should reason about the cost of model prefill separately from output generation.

### 35.4 Batch scheduling and queueing

Use dynamic batching and admission control based on SLOs. The interactive profile may prefer smaller batches and lower queue delay; aggregate-throughput profile may batch more aggressively. Include fairness, starvation prevention, prefill/decode interference and request deadlines.

### 35.5 Agentic workflow orchestration

A workflow may require a router, coder, verifier, summarizer and tool model. Keep a set-level resource plan:

- predict the next model/adapter while the current stage runs;
- hold drafts and small routers pinned if memory budget allows;
- prefer adapters for safe task changes over full base-model swaps;
- reuse validated prompt prefixes and local KV where allowed;
- execute independent tool steps concurrently;
- select the smallest model that meets each stage's quality requirement;
- avoid speculative preparation if the workflow transition is unlikely.

Measure total task completion time and pass rate, not just the coder model's isolated tokens per second.

## 36. CPU, Apple, AMD and heterogeneous-device execution

A WeightSwarm optimization profile must not assume NVIDIA CUDA.

### 36.1 CPU path

- select kernels for AVX2/AVX-512/AMX/VNNI or equivalent matrix facilities;
- consider NUMA-local weight placement, pinning, huge pages where beneficial, and thread affinity;
- test INT8/INT4 paths that map to native instructions;
- optimize KV prefix reuse and memory reads, not just quantized cache size;
- keep tokenizer, sampling and I/O threads from contending with compute.

TileKV's design is a strong reminder that a smaller cache is not automatically faster: repeated reads and conversion cost can dominate. [S16]

### 36.2 BitNet / ternary models

BitNet.cpp provides a specialized inference path for models designed for 1.58-bit ternary weights. This should be treated as a distinct model family/backend opportunity, not as a generic conversion that can turn any BF16 model into a no-loss 1.58-bit checkpoint. Include supported BitNet models as a CPU baseline and catalog class where licensing permits. [S20]

### 36.3 Apple Silicon and unified memory

Optimize Metal/MLX-specific layouts and kernels, account for unified-memory bandwidth and pressure, and avoid assuming discrete-GPU H2D staging. A model's “resident” budget is different on unified-memory systems because CPU, GPU and OS share physical memory capacity.

### 36.4 AMD and other accelerators

Use hardware-specific quantization/kernel compatibility matrices. Profile ROCm and supported accelerator backends; do not reuse CUDA-specific execution packs blindly. Backend-specific artifacts should be first-class.

### 36.5 Multiple local GPUs

Model PCIe/NVLink/topology bandwidth, GPU memory capacity, collective overhead and per-device load. Place layers, experts, draft model and KV according to the actual topology. A multi-GPU plan can lose to a single GPU if inter-device transfer dominates. This is still local inference; public-swarm compute splitting remains outside core scope.

## 37. Execution Capsules: package the winning configuration, not only the weights

Introduce an optional **Execution Capsule** associated with a model artifact. It is a signed, content-addressed description of a known-good local execution configuration:

```text
ExecutionCapsule = {
  model_root,
  execution_pack_hashes,
  quant_artifact_hash,
  runtime/backend compatibility,
  kernel selection metadata,
  graph/compile recipe (not blindly trusted executable code),
  speculative method and pair compatibility,
  MoE expert-cache and prefetch profile,
  KV adapter policy (local only),
  memory budget and device placement,
  performance profile key,
  benchmark provenance and confidence interval,
  safety/quality constraints
}
```

The capsule is a recommendation and reproducible recipe, not a remote binary that executes automatically. The user machine validates compatibility, recompiles/trusts local kernels according to policy and may reject any component. Hardware-specific executable code or graph binaries must not be trusted merely because the capsule is content-addressed; signature, provenance, sandboxing and local validation still matter.

Potential network externality: users on matching hardware/backend combinations can share validated profiles and artifact layouts, while each machine keeps private local state and local recalibration.

## 38. Updated benchmark standard: how WeightSwarm proves it is faster

The review now requires a stricter benchmark program. Do not publish a single “tok/s” score as the proof.

### 38.1 Benchmark suites

Run three independent suites:

**Suite A — resident dense model:** full model in VRAM or local RAM, no weight transfer on the hot path. Compare upstream best quant versus WeightSwarm quant; native runtime vs WSEP-selected backend; speculation off/on; graphs off/on; balanced vs interactive profile.

**Suite B — MoE expert streaming:** compare runtime-native offload, best local SSD Expert Pack, WeightSwarm local ExpertPack, WeightSwarm LAN ExpertPack, and WeightSwarm swarm ExpertPack. Test both warm and cold expert caches, route locality, batch size and concurrency.

**Suite C — acquisition/workflow:** compare manual single-origin download, best P2P cache, WeightSwarm cold acquisition, warm cache, adapter/family swaps, workflow prewarming, and local-import-only execution.

### 38.2 Baseline matrix

| Hardware/use case | Baselines that must be tried |
|---|---|
| NVIDIA high-end / data center | Best supported TensorRT-LLM, vLLM and SGLang configurations, FlashInfer-backed paths where applicable, vendor-recommended quant/kernel settings |
| NVIDIA consumer GPU, dense GGUF/local | llama.cpp optimized build, ExLlama where compatible, vLLM/SGLang if model and hardware support are appropriate |
| NVIDIA consumer GPU, oversubscribed MoE | SGLang SSD Expert Pack; llama.cpp expert-aware SSD streaming; model-specific optimized offload baseline |
| Apple Silicon | MLX and current Metal-native backends, plus llama.cpp Metal where relevant |
| AMD GPU | Best supported ROCm-native runtime/kernel combination and llama.cpp ROCm if applicable |
| CPU with matrix extensions | llama.cpp CPU backend, vLLM CPU where supported, oneDNN/AMX-native paths, BitNet-specific engine for compatible models |
| multi-GPU local | Best supported tensor/expert parallel configuration with correct interconnect-aware settings |

Do not run every runtime against every model if it does not genuinely support that architecture. Record unsupported combinations rather than using an artificially slow compatibility fallback as a baseline.

### 38.3 Metrics to publish

**Interactive latency:** TTFT, TPOT, per-token ITL distribution, p50/p95/p99, time to first useful token, stall duration, user-visible streaming gaps.

**Decode:** single-stream output tok/s, accepted speculative tokens per verification cycle, draft overhead, target utilization, token-level variance.

**Serving throughput:** aggregate output tok/s, requests/s, goodput under latency SLO, fairness and per-request throughput at fixed concurrency.

**Prefill:** input tok/s, TTFT, prompt processing time, prefix cache hit and reused-token count.

**Memory and data movement:** VRAM/RAM/CPU/SSD usage, cache hit rate, expert bytes read, bytes transferred per generated token, H2D bytes/time, host-copy time, kernel time, page faults, queue depth.

**Efficiency:** joules per useful output token, power, temperature, clock throttling and CPU utilization.

**Quality and correctness:** perplexity/held-out loss where applicable, task pass rates, code tests, reasoning/structured-output correctness, distributional/speculative equivalence, exactness mode and regressions.

### 38.4 Benchmark controls

- Pin exact model source revision, tokenizer, quant artifact hashes, runtime versions, driver, firmware, compiler and kernel versions.
- Use the same prompt dataset, context-length distribution, output target, sampling policy and stopping conditions for every comparison.
- Warm up JIT/graphs and report warm and cold cases separately.
- Reset or deliberately preserve prefix/KV and expert caches; state which condition is measured.
- Run multiple repetitions, report confidence intervals and raw distributions, not just mean.
- Fix power and thermal policy; monitor throttling.
- Match concurrency and queue depth. Single-request and multi-user results are separate tests.
- Report per-model and per-hardware results; do not extrapolate from one RTX 5090 test to all consumer devices.
- Track ITL and TPOT separately. Speculative methods emit multiple tokens per verify step, so simple inter-token timing can be misleading; report user-visible TPOT and output throughput clearly. [S21]
- Separate end-to-end results from microbenchmarks. An improved kernel does not prove improved task throughput if queueing or memory pressure dominates.

### 38.5 Prebuilt-quant benchmark table template

For each source model and hardware/backend combination, fill the following:

| Field | Upstream prebuilt Q4 | WeightSwarm prebuilt Q4 | WeightSwarm mixed-precision pack | Native FP8/FP4 | Notes |
|---|---:|---:|---:|---:|---|
| Source model root hash | | | | | Must match |
| Nominal quant | | | | | |
| Effective BPE | | | | | Include metadata/exceptions |
| Disk bytes | | | | | |
| Peak VRAM / RAM | | | | | Include scratch/workspace |
| Backend/kernel | | | | | Best supported and same-backend tracks |
| Prefill tok/s | | | | | |
| Decode tok/s | | | | | Single stream |
| TPOT p50/p95/p99 | | | | | |
| Aggregate throughput | | | | | At fixed concurrency |
| Task quality | | | | | Same evaluation |
| Energy/token | | | | | |
| Run-to-run variance | | | | | |

A WeightSwarm prebuilt quant only wins the speed claim if it beats the strongest valid upstream reference on a declared metric without violating the quality/resource constraints. If it only improves quality at the same speed, that is still valuable but it is a different claim.

## 39. Competitive strategy: absorb, orchestrate, specialize

### 39.1 Do not rebuild the whole runtime stack first

A WeightSwarm-native all-in-one inference engine is an expensive diversion unless the integration seams of current runtimes block a measurable optimization. Start by integrating with the best runtime per tier and measuring whether the planner adds value.

### 39.2 Where WeightSwarm can be uniquely strong

- One asset graph for upstream model, variants, adapters, drafts, expert packs and local imported models.
- A method selector across multiple speculative decoding families.
- A joint quant/backend/kernel/workload profile rather than a quant ladder alone.
- ExpertPack delivery from local disk, LAN and WAN through one canonical integrity graph.
- Precision refinement artifacts that can be stored in different tiers and fetched only when justified.
- Performance profiles tied to exact hardware/software/workload combinations, with cohort priors and local validation.
- Workflow orchestration across models and adapters, not just one inference process.

### 39.3 Where it should rely on existing systems

- Best local attention/GEMM/MoE kernels.
- Existing CUDA/Metal/ROCm graph execution and compilation.
- Strong existing inference schedulers and runtime kernels.
- Mature quantization implementations when they are fastest and quality-valid.
- Runtime-owned KV/prefix cache implementation through a connector.

### 39.4 When to build custom kernels or runtime components

Build only when a measured profile identifies a repeatable gap, such as:

- ExpertPack miss delivery cannot overlap with compute sufficiently;
- a WeightSwarm-specific refinement representation needs fused decode;
- a common quant format lacks an efficient backend kernel on a supported hardware tier;
- tensor layout conversion or CPU/GPU staging consumes a measured fraction of TPOT;
- speculative method coordination across E2 and E3 yields a repeatable advantage not available through runtime APIs.

Each custom component needs a baseline, an ablation, correctness/quality tests and a maintenance budget.

## 40. New acceleration lever matrix — additions to original rows 1–70

The original matrix remains unchanged. The rows below capture newly surfaced methods and the state-of-the-art expansion described in this addendum. Rows 71–120 extend the original 1–70 matrix. Effects are research opportunities or measured only when explicitly stated; none are WeightSwarm field results.

Legend: **Loc** = can benefit an already-local model; **Cat** = needs catalog/execution artifact; **Tel** = benefits from population telemetry; **Bw** = needs WAN/LAN bandwidth; **Scope** = R resident, O oversubscribed, P prefill/TTFT, K KV/prefix, W workflow. **Status**: A = adopt/integrate, B = benchmark, C = research prototype, D = longer-term.

| # | Lever | Owner / engine | Loc | Cat | Tel | Bw | Scope | Potential benefit | Status / key condition |
|---:|---|---|---|---|---|---|---|---|---|
| 71 | Balanced multi-objective execution profiles | WSEP | ✓ | — | optional | — | R/O/P/K/W | Choose a stable Pareto point per user goal | A; preserve profiles and guardrails |
| 72 | Joint model–quant–backend–kernel planner | WSEP/E1/E4 | ✓ | ✓ | ✓ | — | R/O | Avoid incompatible or locally suboptimal combinations | A; bounded candidate search |
| 73 | Prebuilt Q4-vs-Q4 tournament | E1/benchmark | ✓ | ✓ | — | — | R/O | Find whether WeightSwarm packs beat strongest upstream packs | A; same model/hardware/runtime/quality controls |
| 74 | Effective-BPE and same-memory-budget quant search | E1b/quantizer | ✓ | ✓ | — | — | R/O | Better quality-speed trade-off at actual bytes | A; report metadata/overhead |
| 75 | Workload-calibrated quantization | Quantization pipeline | ✓ | ✓ | optional | — | R | Improve task quality at same effective BPE | B; avoid calibration leakage/overfit |
| 76 | Quantization–kernel co-design | E4/quantizer | ✓ | ✓ | ✓ | — | R/O | Faster native execution, lower unpack/dequant cost | B; hardware-specific |
| 77 | Backend-specific prepacked quant artifacts | Artifact builder | ✓ | ✓ | — | — | R/O | Avoid startup conversion and bad layouts | A; per-runtime/backend variants |
| 78 | Hardware-native W4A8/W4A16/FP8/FP4 dispatch | E4 | ✓ | ✓ | ✓ | — | R | Use fastest valid matrix engine path | A; exact compatibility matrix |
| 79 | Per-layer/per-tensor/per-expert sensitivity allocation | E1b | ✓ | ✓ | ✓ | — | R/O | Keep sensitive tensors high precision, compress others | B; existing methods are baselines |
| 80 | Nested base-plus-refinement weights | E1c / MoE precision controller | ✓ | ✓ | optional | ✓ | O/P | Keep executable base resident, fetch only precision upgrades | C; APRO-MoE-inspired, quality-gated |
| 81 | Residual/refinement bitplane artifacts | Quant storage | ✓ | ✓ | — | ✓ | O/P | Incrementally improve precision without full pack refetch | C; kernel and numerical validation required |
| 82 | Complete contiguous `(layer, expert)` ExecutionPack | W2/ExpertPack | ✓ | ✓ | — | ✓ | O/P | Reduce scattered reads and assembly overhead | A; direct competitor to SGLang Expert Pack |
| 83 | Aligned direct I/O into pinned host buffers | W2/streaming | ✓ | optional | — | local/LAN/WAN | O | Remove page-cache-to-pinned copy where supported | A; platform-specific and fallback required |
| 84 | Expert-pack H2D ring buffers and asynchronous staging | W2/streaming | ✓ | ✓ | — | — | O | Overlap SSD reads and H2D transfers | A; memory-slot budget |
| 85 | Cross-layer/next-layer expert delivery overlap | E3 | ✓ | — | optional | ✓ | O/P | Hide expert-miss latency behind preceding compute | B; prove overlap and critical path |
| 86 | Confidence/cost-aware expert prefetch | E3 | ✓ | — | ✓ | ✓ | O/P | Reduce misses without flooding cache/network | A/B; net savings must exceed predictor cost |
| 87 | Domain-specific routing tables/prototypes | E3 | ✓ | — | ✓ | optional | O | Improve route priors for task domains | B; overhead and privacy controlled |
| 88 | Cross-request expert demand union | E3/scheduler | ✓ | — | ✓ | optional | O/W | Fetch once for many active requests | B; cache-key/model precision identity |
| 89 | Demand-weighted hot expert replication | ws-core | — | ✓ | ✓ | ✓ | O | Reduce regional/WAN miss tail | B; preserve rare-object redundancy |
| 90 | Per-expert adaptive precision | E1c/E3 | ✓ | ✓ | optional | ✓ | O | Reduce miss bytes while preserving high-impact experts | C; explicit approximate mode |
| 91 | MTP-native speculative method | E2 | ✓ | ✓ | ✓ | — | R | Reduce autoregressive steps for compatible targets | A; target-native only |
| 92 | DFlash/DFlash2 block-diffusion drafting | E2 | ✓ | ✓ | ✓ | — | R | Parallel block drafting with target context conditioning | B; compatible target/drafter pairs |
| 93 | DSpark-style confidence-adaptive verification | E2/runtime | ✓ | ✓ | ✓ | — | R | Allocate verification work by request confidence | A/B; calibration per load shape |
| 94 | DSpine / newer speculative method portfolio | E2 | ✓ | ✓ | ✓ | — | R | Method diversity across architectures and workloads | B; compare current supported implementations |
| 95 | N-gram and suffix speculation | E2 | ✓ | — | local stats | — | R | Low-overhead gains on repetition-heavy workloads | A; no draft weights needed |
| 96 | Dynamic speculative method selection | E2/WSEP | ✓ | ✓ | ✓ | — | R/W | Avoid negative draft overhead at high load or low acceptance | A/B; per-request cost model |
| 97 | Target hidden-state/KV feature interface for draft and route predictor | E2/E3 | ✓ | ✓ | — | — | R/O | Better draft acceptance and route lookahead | C; model/runtime-specific |
| 98 | CUDA graph / piecewise graph warm-up cache | E4/E5 | ✓ | optional | — | — | R | Lower launch overhead and cold-start compilation | A/B; capture memory cost |
| 99 | Runtime kernel auto-tuning and persisted dispatch | E4 | ✓ | optional | ✓ | — | R/O | Select fastest valid kernels for each exact stack | B; bounded safe search |
| 100 | Prefill/decode-specific kernel and scheduling profiles | E4/E6 | ✓ | — | ✓ | — | R/P | Reduce phase interference and optimize each regime | A/B; distinct workload metrics |
| 101 | Fused sampling/logits/grammar processing | E4/runtime adapter | ✓ | — | optional | — | R | Reduce CPU/GPU sync and per-token overhead | B; semantic equivalence required |
| 102 | Local KV/prefix-cache bridge | ws-kv-bridge | ✓ | — | local opt-in | LAN opt-in | K/P/W | Reduce repeated prefill and TTFT | A/B; separate security boundary |
| 103 | Hierarchical KV residency and adaptive prefix eviction | ws-kv-bridge | ✓ | — | optional | local/LAN | K/P/W | Increase useful prefix reuse under memory budget | B; invalidate stale prefixes correctly |
| 104 | Per-layer K/V mixed-precision quantization | ws-kv-bridge | ✓ | — | optional | — | K/P | Reduce KV size without unnecessary conversion cost | B; kernel-native read path required |
| 105 | CPU matrix-engine-aware KV layout (TileKV class) | CPU backend/KV bridge | ✓ | — | — | — | K/R | Improve prefix-cache read cost on AMX-class CPUs | B; CPU-only comparison |
| 106 | Multi-instance/local-workgroup KV residency | ws-kv-bridge | ✓ | — | local opt-in | LAN | K/W | Share cache capacity in a trusted group | C; private LAN only, no public KV swarm |
| 107 | Model cascade / specialist router | WSEP/workflow | ✓ | optional | local telemetry | — | W | Use smaller models when task quality permits | C; report task quality and escalation rate |
| 108 | Context compaction and prompt reuse | WSEP/runtime integration | ✓ | — | local | — | P/K/W | Reduce input tokens and prefill work | B; preserve required information |
| 109 | CPU BitNet-specific execution | E4 | ✓ | ✓ | — | — | R/W | Fast/efficient path for compatible ternary models | B; model-family-specific, not generic quant |
| 110 | Architecture-specific attention/SSM/MLA/sparse dispatch | E4 | ✓ | ✓ | ✓ | — | R/P | Avoid applying dense-attention kernels to different architectures | A/B; kernel support matrix |
| 111 | Topology-aware local multi-GPU placement | E4/E6 | ✓ | — | local profiles | — | R/O | Reduce PCIe/NVLink/NUMA transfer and idle time | B; topology-specific |
| 112 | Execution Capsules | WSEP/catalog | ✓ | ✓ | ✓ | optional | R/O/W | Distribute measured recipes with model/quant/execution artifacts | B; local validation and trust required |
| 113 | Precision-refinement cache admission | E1c/E3 | ✓ | ✓ | optional | ✓ | O | Keep useful residuals and avoid repeated upgrades | C; value-per-byte policy |
| 114 | Per-request speculative confidence calibration | E2 | ✓ | optional | local opt-in | — | R | Reduce unnecessary verify work | A/B; per-request feedback |
| 115 | Cache-aware batch admission and SLO scheduler | E6 | ✓ | optional | local profiles | — | R/O/W | Improve goodput and protect interactive latency | A/B; fairness and SLO controls |
| 116 | Hardware-supported structured sparsity (N:M/2:4) | E4/quantizer | ✓ | ✓ | — | — | R | Skip supported matrix operations or reduce memory traffic | C; model/hardware/kernel compatibility and quality required |
| 117 | Activation sparsity / conditional compute | E4/runtime | ✓ | optional | local | — | R/P | Avoid work on inactive components where semantics permit | C; irregularity overhead and quality must be measured |
| 118 | Architecture-specific sparse/MLA/SSM attention dispatch | E4 | ✓ | ✓ | ✓ | — | R/P/K | Use the correct attention/state-space execution path | B; exact architecture support required |
| 119 | Quant source-lineage and no-double-quant guard | Quant pipeline | ✓ | ✓ | — | — | R/O | Prevent avoidable quality loss in generated packs | A; hash and provenance enforcement |
| 120 | Quant artifact kernel-fit validator | E1/E4 | ✓ | ✓ | ✓ | — | R/O | Reject smaller formats that execute slower on the target backend | A; measured kernel profile required |

## 41. Priority order: what to build and test first

The highest-value work should be sequenced so WeightSwarm gets real wins before taking on every research problem.

### Priority 0 — establish competitive truth

1. Build reproducible benchmark harness for resident dense, MoE offload and model acquisition.
2. Compare best existing runtimes and kernels on representative hardware.
3. Run the prebuilt Q4-vs-Q4 tournament.
4. Capture exact VRAM/RAM, cache, power, driver and quality data.
5. Publish baseline profiles and uncertainty intervals.

**Exit criterion:** WeightSwarm can say exactly which configurations it improves and which it does not.

### Priority 1 — execution-aware quant artifacts

1. Build WeightSwarm quantization pipeline with calibration provenance and reproducible manifests.
2. Generate backend-specific prepacked artifacts.
3. Test importance-matrix/per-layer mixed precision against strongest prebuilt Q4.
4. Build quant/kernel compatibility profiles and runtime dispatch.
5. Add nested refinement representation for a MoE-only research prototype.

**Exit criterion:** At least one prebuilt WeightSwarm pack demonstrates a repeatable quality-matched or memory-matched advantage over an upstream quant, or the data proves the existing quant should simply be preferred.

### Priority 2 — ExpertPack execution path

1. Add complete contiguous expert ExecutionPack sidecars.
2. Add aligned direct-I/O path where supported and fallback path elsewhere.
3. Add pinned staging-buffer ring and asynchronous H2D pipeline.
4. Implement local SSD expert cache with byte-aware cost admission.
5. Reproduce SGLang SSD Expert Pack baselines before adding WAN behavior.

**Exit criterion:** WeightSwarm local ExpertPack equals or beats the best applicable local SSD expert path on declared metrics without quality regression. If it does not, retain SGLang integration rather than duplicate a slower path.

### Priority 3 — MoE predictor and adaptive precision

1. Implement current exact route telemetry and predictor interface.
2. Test APEX-style confidence prefetch and DoMoE-style domain tables.
3. Test route-union prefetch for batch and concurrent requests.
4. Prototype base-plus-refinement expert precision.
5. Add regional/LAN/WAN expert source placement after local SSD baseline is strong.

**Exit criterion:** lower p95/p99 miss stalls and better goodput than best local baseline with explicit accuracy/quality accounting.

### Priority 4 — speculation portfolio

1. Detect target-native MTP.
2. Add compatible EAGLE and draft-model profiles.
3. Integrate DFlash/DSpark or current runtime-supported equivalents where available.
4. Add n-gram/suffix methods.
5. Add cost-based adaptive verification and per-request selector.
6. Include draft training/finetuning as optional supply-chain work only after inference pair tests justify it.

**Exit criterion:** WSEP selects a method that improves the requested profile over no speculation and over the runtime's own best default, without harming aggregate throughput outside declared trade-offs.

### Priority 5 — runtime warm state and workflow optimization

1. Kernel/backend auto-selection.
2. CUDA/compile graph warm-up and bounded graph cache.
3. Joint model/draft/adapter/graph/KV memory planner.
4. Workflow resident sets and staged handover.
5. Optional local KV bridge with private local caching.
6. Model cascade and context compaction experiments.

**Exit criterion:** measurable reduction in total workflow time and/or goodput while meeting task-quality and fairness requirements.

## 42. Revised answer: can WeightSwarm beat and supersede what is available?

### 42.1 Can it make a fully local, fully resident dense model decode faster?

**Yes, on selected models and hardware, but not because it streams weights.** The strongest plausible levers are:

- choose the best speculative method for the target and concurrency (MTP, EAGLE, DFlash, DSpark, n-gram/suffix, etc.);
- select the best quant artifact and kernel/backend for equal quality or memory;
- fuse and tune attention/GEMM/sampling kernels;
- warm graph/compile state;
- jointly budget target weights, KV, draft, workspaces and concurrency;
- reduce synchronization and host/device copies;
- optimize CPU, GPU and NUMA placement;
- use prefix/KV reuse for repeated contexts.

A fully resident dense model with no useful speculative method and already-optimal kernels may have little headroom. WeightSwarm cannot guarantee a further speedup in that case.

### 42.2 Can its prebuilt quant be faster than a prebuilt quant already available today?

**Potentially, yes. This must become one of the most important WeightSwarm experiments.** It needs to beat the best comparable prebuilt artifact, not a locally derived quant or a poorly configured runtime.

Three outcomes are possible:

1. WeightSwarm pack is faster and quality-matched: genuine speed win.
2. WeightSwarm pack preserves more quality at equal speed/memory: genuine quality-density win, but not a raw speed win.
3. Upstream pack is faster or just as fast with better quality: WeightSwarm should adopt/distribute that pack and focus elsewhere.

A new Q4 label is not a breakthrough. A hardware-aware pack plus kernel and execution profile that beats the best supported upstream Q4 on measured quality-speed-resource trade-offs would be.

### 42.3 Can it beat SGLang's SSD Expert Pack for MoE?

**Possibly, but not by assuming that a swarm is inherently faster than NVMe.** The required first step is to match or improve its local expert pack, direct-I/O and GPU cache path. The next potential differentiators are predictive cross-layer overlap, cross-request demand aggregation, adaptive precision refinements, local/LAN cache federation and WAN expert sourcing. If local SSD is the faster source, the planner should use local SSD; the swarm is a capacity/availability tier and a source-selection option, not a mandatory bottleneck.

### 42.4 Can it beat current serving systems overall?

It can plausibly beat **selected end-to-end workloads** by choosing better combinations of existing methods and making model assets and execution profiles available together. It cannot honestly claim it has superseded vLLM, SGLang, TensorRT-LLM, llama.cpp, FlashInfer, MLX or specialized backends until reproducible benchmark results establish that for named models and hardware.

The strategic path is to **orchestrate, absorb and selectively specialize**. A system that picks the best existing backend and improves the whole workflow can be more useful than a system that replaces every backend with an inferior in-house implementation.

### 42.5 What would count as superseding the field?

WeightSwarm should make narrowly scoped, falsifiable claims such as:

- “On model X, GPU Y, backend Z, our prebuilt mixed-Q4 pack delivers N% higher decode throughput than the best public Q4 at equal task quality and memory.”
- “On model X with expert pool larger than VRAM, our ExpertPack pipeline improves p95 TPOT and aggregate goodput over SGLang SSD Expert Pack under the same SSD/GPU/hardware budget.”
- “At concurrency C, our planner selects a speculation profile that raises per-user TPOT or aggregate goodput over the runtime's best default without breaching the selected SLO.”
- “For workflow W, profile P reduces median task completion time while preserving pass rate.”

Only after several such results can WeightSwarm claim category-level superiority. Even then, the claim must name the boundary conditions.

## 43. New research and reference register

The following current sources informed this addendum. Their results are attributed to the authors and should be reproduced before becoming WeightSwarm claims.

### S1 — SGLang SSD Expert Pack (Aug 29, 2026)
[Running DeepSeek-V4-Flash and Kimi-K3 on Consumer Hardware with SSD Expert Pack](https://staging.lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack) — expert-oriented storage, direct I/O, pinned staging, GPU expert cache, experimental setup, performance results and limitations.

### S2 — SGLang Expert Pack implementation
[SGLang `expert_pack.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/expert_pack.py) — implementation details for direct-I/O capability, cache, staging slots and instrumentation.

### S3 — APRO-MoE (Dec 10, 2026)
[APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving](https://arxiv.org/abs/2612.16084) — nested executable low-precision bases with on-demand refinement reads; reported model/workload-specific results.

### S4 — APEX (Aug 12, 2026)
[APEX: Adaptive Expert Prefetching for Memory-Efficient Edge MoE Inference](https://arxiv.org/abs/2608.11688) — confidence-aware prefetching, overlap accuracy and correctness-preserving/stall-free modes.

### S5 — DoMoE (IJCAI 2026)
[DoMoE: Domain-Aware Semantic Expert Prediction for Efficient MoE Inference Under Expert Offloading](https://ijcai.org/proceedings/2026/657) — domain-specific routing tables and prediction-overhead trade-offs.

### S6 — llama.cpp quantization and importance matrix
[llama.cpp quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) and [importance matrix README](https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md) — tensor overrides, target bits-per-weight, calibration and importance-aware quantization.

### S7 — Hugging Face quantization selection
[Transformers quantization method selection](https://huggingface.co/docs/transformers/quantization/selecting) — supported quantization method families and compatibility considerations.

### S8 — NVIDIA ModelOpt AutoQuantize
[AutoQuantize: A Fast Automatic Mixed-Precision Assignment](https://nvidia.github.io/Model-Optimizer/announcements/20260824-autoquantize.html) — per-layer format search under an effective-bit budget.

### S9 — NVIDIA Nemotron 3 Ultra NVFP4 checkpoint (Jun 26, 2026)
[Creating the NVIDIA Nemotron 3 Ultra NVFP4 Checkpoint with NVIDIA Model Optimizer](https://developer.nvidia.com/blog/creating-the-nvidia-nemotron-3-ultra-nvfp4-checkpoint-with-nvidia-model-optimizer/) — model-specific mixed-precision design, per-layer format assignment and quantization calibration. Reported size/quality metrics belong to that model and recipe.

### S10 — vLLM speculative decoding documentation
[vLLM speculative decoding](https://docs.vllm.ai/en/stable/features/speculative_decoding/) — current method portfolio and qualitative method selection by workload.

### S11 — DFlash (ICML/PMLR 2026)
[DFlash: Block Diffusion for Flash Speculative Decoding](https://proceedings.mlr.press/v306/chen26bv.html) — parallel block drafting with target-context conditioning and paper-reported acceleration.

### S12 — DFlash and Spec V2 deployment discussion (Jun 15, 2026)
[LMSYS: The next generation of speculative decoding: DFlash and Spec V2](https://www.lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/) — target KV injection, acceptance-length discussion and task-specific measurements.

### S13 — vLLM adaptive verification (current documentation)
[vLLM adaptive verification](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/) — cost-profiled, per-request verification budget and online acceptance/confidence estimation.

### S14 — FlashInfer release stream (Dec 16, 2026)
[FlashInfer release highlights](https://flashinfer.ai/releases/) — current attention, sparse attention, MLA, MoE, all-reduce and low-bit accelerator-specific kernel work.

### S15 — SGLang HiCache (Sep 10, 2025)
[SGLang HiCache](https://www.lmsys.org/blog/2025-09-10-sglang-hicache/) — hierarchical KV cache and prefix reuse baseline class.

### S16 — TileKV (Dec 7, 2026)
[Rearchitecting the KV Cache for On-CPU LLM Serving](https://arxiv.org/abs/2612.12029) — CPU matrix-engine-friendly KV layout and read-cost-aware execution.

### S17 — CoRE and APP (Dec 10, 2026)
[Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving](https://arxiv.org/abs/2612.16206) — multi-instance KV residency and adaptive prefix eviction for agentic workloads.

### S18 — NVIDIA AutoQuant KV (Oct 8, 2026)
[AutoQuant KV documentation](https://nvidia.github.io/Model-Optimizer/announcements/20261008-autoquant-kv.html) — layer-wise mixed-precision KV cache quantization under a quality/bit budget.

### S19 — KVCC (Dec 10, 2026)
[KV Cache Optimization Compiler](https://arxiv.org/abs/2612.16243) — integration of multiple KV cache optimization methods through a plugin/DSL/compile-time approach.

### S20 — Microsoft BitNet
[BitNet.cpp](https://github.com/microsoft/BitNet) — specialized inference for compatible ternary/1.58-bit models; not a generic no-loss conversion for arbitrary models.

### S21 — vLLM benchmarking metrics
[vLLM benchmarking documentation](https://docs.vllm.ai/en/latest/benchmarking/cli/) — benchmark controls, metrics and reporting considerations.

### S22 — TensorRT-LLM quantization and graph execution
[TensorRT-LLM quantization](https://nvidia.github.io/TensorRT-LLM/latest/features/quantization.html) and [piecewise CUDA graphs](https://nvidia.github.io/TensorRT-LLM/features/torch_compile_and_piecewise_cuda_graph.html) — hardware/format compatibility and graph-capture trade-offs.

### S23 — MoE-APEX (ASPLOS 2026)
[MoE-APEX: An Efficient MoE Inference System with Adaptive Precision Expert Offloading](https://doi.org/10.1145/3779212.3790187) — dynamic expert loading, adaptive precision prefetch and cost-aware expert cache. Its speedup range is from the authors' evaluated edge devices and offloading baselines.

### S24 — SGLang v1.0 (Dec 4, 2026)
[SGLang v1.0 release overview](https://www.lmsys.org/blog/2026-12-04-sglang-v1) — contemporary serving stack features including hierarchical KV caching, adaptive speculation, low-latency execution, sparse-attention memory and low-bit kernels.

---

## 44. Final Revision 2 conclusion

The previous review's core thesis remains correct, but its priority map is now sharper.

**WeightSwarm should not try to win by inventing another generic quant format, another speculative decoder, or another cache in isolation.** It should win by coordinating the best model representation, backend/kernel, speculative method, expert precision, memory placement, cache policy, and workload schedule for each profile—and by making those assets and measurements shareable through one verified graph.

The most important near-term breakthroughs to test are:

1. **Prebuilt quant vs prebuilt quant:** a fair same-source, same-hardware, quality-aware contest between top upstream Q4 and WeightSwarm execution-aware packs.
2. **ExpertPack plus direct I/O:** a first-class complete-expert format with aligned pinned staging and verified multi-tier sources.
3. **Nested adaptive precision:** executable base experts plus selective refinement payloads, inspired by APRO-MoE and related adaptive-precision work.
4. **Speculation portfolio with adaptive verification:** MTP, EAGLE, DFlash, DSpark, n-gram, suffix and compatible future methods selected by online costs and profile.
5. **Execution Planner:** a profile-driven, multi-objective control loop that jointly selects quant, backend, kernel, speculation, cache, placement, graph state and schedule.
6. **Optional private KV bridge:** exploit local prefix/KV reuse for agentic and long-context workflows without moving private conversation state into the public swarm.
7. **Hard competitive benchmarking:** compare against the best available runtime and specialized path, not an intentionally weak baseline.

**Can WeightSwarm beat what is available today?** It can plausibly beat selected systems on selected models, hardware and workloads. The most credible route is coordinated system-level optimization, not a universal claim that one WeightSwarm runtime is faster everywhere. It can supersede the *way users acquire, prepare and coordinate* model assets before it supersedes every inference engine. To supersede inference performance, it must publish reproducible victories over the best applicable baselines in the resident dense, MoE expert-offload, and workflow categories.

**Can its prebuilt quant beat another prebuilt quant?** Yes, that is a concrete and testable target. The winning result may be a faster Q4, a quality-superior Q4 at the same speed, a lower-bit pack at the same quality, or a backend-native mixed format that beats a nominal Q4. WeightSwarm should keep the strongest upstream artifact whenever it wins. The optimizer's job is to choose the fastest valid artifact—not to prefer its own quantization output.

The design should now be judged by measured useful work delivered per unit time, memory, energy and quality loss—not by the number of mechanisms in the matrix.


# Revision 3 — Competitive Performance Envelope and Supersession Plan

**Revision date:** December 20, 2026  
**Purpose:** Preserve Revision 2 in full and add the complete competitive assessment of how much WeightSwarm could outperform available local-inference and serving systems, in which fields, against which baselines, with what evidence, and what would be required.  
**Preservation rule:** Revision 3 is cumulative. Sections 0–44 above are retained unchanged. This addendum does not replace earlier analysis, lever matrices, source registers, caveats, or open questions. Where this addendum sharpens an earlier estimate, it explicitly identifies the refinement rather than silently rewriting historical content.

> **Interpretation rule:** A reported result from another system is not a WeightSwarm result. A proposed WeightSwarm multiplier is a research target, not a forecast or guarantee. A comparison is valid only when the workload, model, hardware, quality, precision, concurrency, cache state, and measurement boundary are matched.

## 45. Executive answer: two competitions, two different ceilings

WeightSwarm is pursuing two independent but complementary victories.

### 45.1 Competition A — best local inference

Question: given the same model, hardware, model quality, effective numerical precision, prompt/output workload, runtime conditions, and concurrency, can WeightSwarm produce more useful tokens per second, lower TTFT/TPOT/ITL, higher goodput, or better energy efficiency than the strongest optimized local runtime?

This is the harder competition for fully resident dense models. Once a mature backend saturates the relevant compute or memory resource, a catalog, network, or cache layer cannot make the same arithmetic run faster. Any additional win must come from doing less work, using a better representation or kernel, increasing useful parallelism, reducing synchronization, or avoiding repeated computation.

### 45.2 Competition B — best overall inference system

Question: can WeightSwarm coordinate artifact choice, quantization, kernels, backend, speculation, memory residency, expert routing, KV/prefix reuse, scheduling, and model transitions to deliver better end-to-end outcomes than a conventional local setup?

This is the larger and more accessible opportunity. Existing tools may each be excellent at one part of the pipeline, while WeightSwarm can select and coordinate their strongest compatible mechanisms around the actual workload and hardware.

### 45.3 The central competitive thesis

WeightSwarm should not require one runtime, one quantization format, one speculative method, or one cache policy to be universally best. Its advantage should come from finding the best compatible combination for a particular workload and then delivering the exact artifacts, runtime state, and execution plan needed to execute it.

The intended distinction is:

- **Best component:** one backend, kernel, quantization, or speculative algorithm wins a particular microbenchmark.
- **Best configuration:** the best compatible combination wins a controlled inference benchmark.
- **Best system:** the configuration plus model acquisition, cache, residency, workflow planning, and operational control delivers the best task-level result.

WeightSwarm must measure all three. It must not claim that winning the third automatically means its kernels beat every competitor's kernels.

## 46. Evidence labels and rules for every multiplier

All performance figures in this revision use these labels:

| Label | Meaning | Permitted wording |
|---|---|---|
| **[R] Reported** | Published or publicly reported by another project under its own stated conditions | “The authors reported…” |
| **[W] WeightSwarm target** | A proposed objective for a matched WeightSwarm benchmark | “WeightSwarm should target…” |
| **[H] Hypothesis** | A plausible research direction without sufficient evidence to predict an outcome | “Could be tested…” |
| **[M] Measured WeightSwarm** | A result reproduced by WeightSwarm with public methodology and raw data | “WeightSwarm measured…” |

No figure is [M] merely because it appears in a design document. All current WeightSwarm target ranges remain [W] or [H].

### 46.1 Comparison formula

For throughput metrics:

`throughput_ratio = candidate_output_rate / baseline_output_rate`

For latency metrics:

`latency_speedup = baseline_latency / candidate_latency`

`latency_reduction_percent = 100 * (1 - candidate_latency / baseline_latency)`

For energy efficiency:

`energy_efficiency_ratio = baseline_joules_per_useful_token / candidate_joules_per_useful_token`

For task/workflow completion:

`workflow_speedup = baseline_completion_time / candidate_completion_time`

These ratios are not interchangeable. A 2× throughput result does not imply 2× lower TTFT. A 50% latency reduction is 2× latency speedup, not 50×. Aggregate tokens/s does not establish individual-request responsiveness.

### 46.2 Do not multiply independent-looking gains

A 5× speculative-decoding result, 1.15× quantization result, and 1.10× kernel result cannot be multiplied into a 6.325× WeightSwarm claim without measuring the joint configuration. The techniques may overlap, compete for GPU compute or memory, alter acceptance length, change batch behavior, or move the bottleneck elsewhere.

Every combined-stack result must be measured end-to-end against the same baseline. Use controlled ablations to estimate marginal contribution and interaction effects.

### 46.3 “Best available” must name the relevant field and configuration

There is no single strongest inference baseline across all devices and workloads. TensorRT-LLM may be the appropriate NVIDIA baseline for one model and precision; vLLM or SGLang may be stronger for a serving workload; llama.cpp or ExLlama may be stronger for a local quantized workload; MLX may be appropriate on Apple Silicon; specialist MoE or KV systems may win their specific paths.

A claim must therefore name the model, backend, version/commit, hardware, precision, batch/concurrency, dataset, and metric. “Beats all inference systems” is not a valid benchmark statement without a defined test matrix.

## 47. Competitive performance atlas — by field and metric

The following table consolidates the latest competitive targets. The ranges are research targets for WeightSwarm, not measured advantages.

| Field | Reported evidence available to adopt [R] | WeightSwarm target against a strong matched baseline [W] | Stretch research ambition [H] | Principal constraints |
|---|---|---:|---:|---|
| Fully resident dense decode, no useful speculation | Usually hardware/algorithm bound; no universal acceleration multiplier | 1.00–1.10× | 1.15× in selected kernels/workloads | Already-saturated hardware leaves little headroom |
| Dense decode with speculative portfolio | NVIDIA Jetson AGX Thor tests report roughly 2.36–5.55× vs vanilla NVFP4, varying by method and benchmark | 1.05–1.20× over the strongest compatible speculative baseline | 1.30× | Draft cost, acceptance, verifier cost, memory and task dependence |
| Dense prefill | FP8 and kernel/layout improvements can be material; workload dependent | 1.05–1.15× | 1.25× | Prefill often compute/activation-bound; prompt length and batch shape matter |
| Same nominal prebuilt Q4 vs Q4 | No universal winner; T4 tests show quant-kernel/backend interactions can reverse outcomes | 1.03–1.15× | 1.20× | Requires compatible packing and a faster kernel; identical layouts/kernels imply little headroom |
| Equal-quality quant vs quant | Mixed precision and calibration provide established methods | 1.05–1.20× | 1.30× | Quality frontier, calibration representativeness, architecture and effective bits |
| Low-bit vs FP16/FP32 resident inference | NVIDIA TensorRT-LLM reports FP8 vs FP16 speedups including 1.40–1.51× in specified H100 tests; more under one latency-constrained setup | Choose the fastest quality-valid native format; no blanket additional ratio | 1.20× beyond selected best pack in narrow cases | Format support, kernel quality, batch/concurrency and accuracy |
| MoE SSD/offload decode | SGLang Expert Pack reports 6.55–6.92× vs its stated baseline on specific DeepSeek-V4-Flash tests; APRO-MoE reports 2.1–2.6× vs evaluated SSD-offload baselines | 1.10–1.30× over a strong matched expert-streaming baseline | 1.50–2.00× | SSD path, expert hit rate, routing predictability, memory, precision and baseline quality |
| MoE prefill/offload | APRO-MoE reports 10.0–20.9× request-level prefill throughput vs its fastest evaluated baseline; SGLang reports 2.28–3.39× vs its baseline | 1.10–1.30× over an optimized matched system | 1.50× | Batch/request-level metric; comparisons depend strongly on baseline and setup |
| MoE concurrent aggregate throughput | APRO-MoE reports 9.86–19.75× vs fastest evaluated baseline at 16 concurrent requests | 1.10–1.30× over a strong adaptive-precision baseline | 1.50× | Do not compare this to single-user decode tok/s |
| Repeated-turn/prefix TTFT | PPD reports about 68% lower Turn 2+ TTFT under its tested settings; CoRE/APP reports up to 38–52% mean TTFT reduction in specific agentic workloads | 10–30% additional TTFT reduction over a strong cache baseline | 1.50× latency speedup for selected highly repetitive workloads | Prefix compatibility, cache capacity, locality and prompt mutation |
| Cross-model shared prefill | PrefillShare reports 3.9× throughput and 4.5× lower p95 latency for a factorized/shared-prefill architecture | 1.10–1.30× over a matched shared-prefill system | 1.50× | Not arbitrary cross-model KV reuse; requires compatible/factorized models |
| KV optimization integration | KVCC reports up to 3.3× output throughput for optimizations without prior hand integration; matches/exceeds some hand integrations | 1.05–1.20× from better selection/integration in matched workloads | 1.30× | Depends on which KV method and serving engine are supported |
| Multi-request aggregate throughput | Continuous batching and paging can greatly exceed single-request throughput; this is concurrency scaling, not necessarily a win over another server | 1.05–1.20× over a strong optimized serving baseline | 1.30–1.50× | Must preserve TTFT/TPOT and goodput SLOs |
| Multi-model workflow completion | PrefillShare reports 3.9× throughput in one multi-model agent workload; workflow scheduling can avoid reloads/repeated prefill | 1.10–1.50× over a well-optimized multi-model workflow baseline | 2.00× | Model compatibility, resident capacity, task graph and reuse |
| Cold model materialization | Parallel multi-peer acquisition has architectural opportunity; prior WeightSwarm target is 1.5–3× vs constrained origin | 1.5–3× vs constrained single origin | 5–10× when origin is severely constrained | Link capacity, peer aggregate goodput, locality and availability |
| Model/adapter transition | Pre-staging can hide expected wait; deltas reduce bytes | Hide 80–100% of predictable transition wait when resources are prepared | Near-zero perceived wait for resident/cached workflows | It does not remove physical transfer or memory allocation |
| Heterogeneous CPU/GPU/accelerator execution | Highly device- and operator-dependent | 1.05–1.25× over generic placement in selected workloads | 1.30× | Transfer and synchronization costs can erase compute gains |
| Energy per useful token | Precision, scheduling and residency can change joules/token | 1.05–1.20× | 1.30× | Power measurement, quality, thermal state, idle energy and utilization |

**Reading rule:** the reported results are not one leaderboard. They come from different papers, models, devices, baselines, metrics, and batch/concurrency conditions. Do not rank or combine their multipliers as though they were produced by one standardized experiment.

## 48. Fully resident dense models — the exact path to beating local inference

A fully resident dense model has no cold-weight transfer on the decode critical path. WeightSwarm only wins if it improves execution or avoids computation.

### 48.1 The resident dense execution stack

The candidate execution path is:

1. Choose the best quality-valid prebuilt artifact for the target hardware.
2. Choose a compatible backend and kernel family.
3. Select speculative method or no speculation based on measured end-to-end cost.
4. Tune draft depth, tree width, acceptance/verification budget and scheduling.
5. Warm up the model, graph, allocator, kernels and memory pools.
6. Plan KV cache, activations, workspace and model residency together.
7. Reduce CPU launch, sampling, synchronization, and host-side overhead.
8. Re-measure online and revert when actual workload behavior differs from the profile.

### 48.2 The NVIDIA speculative-decoding evidence

The TensorRT Edge-LLM speculative-method comparison on Jetson AGX Thor gives a useful example of why WeightSwarm needs a portfolio rather than a single preferred method.

For Qwen3-8B, NVFP4, batch size 1, HumanEval, the published table reports:

| Method | Decode tok/s | Reported speedup vs vanilla NVFP4 |
|---|---:|---:|
| Vanilla NVFP4 | 55.38 | 1.00× |
| EAGLE-3 | 162.77 | 2.94× |
| DSpark | 212.77 | 3.84× |
| DFlash | 244.38 | 4.41× |
| JetSpec | 268.52 | 4.85× |
| DFlash + DDTree | 301.94 | 5.45× |
| Domino + DDTree | 307.21 | 5.55× |

The same source reports lower multipliers on MT-Bench: Domino + DDTree is 3.27×; DFlash + DDTree is 3.09×; JetSpec is 2.98×. On SPEED-Bench, Domino + DDTree is 3.34× and DFlash + DDTree is 3.27×. These results show task sensitivity: acceptance length changes, but draft/verify cost remains, so a method that wins on code completion need not win on general conversation.

For Qwen3.8-27B, the same comparison reports other leaders and different gains, including DFlash2 + DDTree at 3.85× on one shown dataset, EAGLE-4 at 2.91×, and MTP + DDTree at 2.79×. DDTree improves some candidate methods by 3.5–31.5% depending on model/method/benchmark. These are results on the cited platform and configuration, not universal multipliers.

**WeightSwarm implication:** the planner must profile the full method × target model × quantization × backend × hardware × workload matrix. The objective is the highest end-to-end useful-token rate under quality, latency, and memory constraints—not maximum draft acceptance length alone.

### 48.3 Speculative method portfolio

Candidate families to integrate or test:

- EAGLE family, including current model-compatible variants.
- Medusa-style multiple heads.
- Native multi-token prediction (MTP), where the model exposes compatible prediction heads.
- DFlash and DFlash2 block-diffusion drafting.
- DSpark.
- Domino.
- JetSpec.
- N-gram and prompt/output repetition methods.
- Suffix/prefix-match speculation.
- Tree verification, including DDTree-like methods.
- Adaptive verification and adaptive draft budgets.
- Model-specific draft models and draft heads.

Do not assume all candidate methods are mutually composable. Each pair requires compatibility checks, correctness validation, memory accounting and measured profiles.

### 48.4 Selection and control policy

For each request class, measure:

- Target model step time.
- Draft step time.
- Verification time.
- Accepted tokens per round.
- Rejected tokens and wasted draft compute.
- Peak extra VRAM/RAM.
- Impact on prefill and other concurrent requests.
- Quality/correctness equivalence.
- End-to-end TPOT and ITL distribution.

Select speculation only when expected marginal benefit exceeds draft, verification, scheduling, and memory costs. Disable or reduce speculation when it hurts p95 latency, aggregate goodput, or other users' SLOs.

### 48.5 Kernel/backend portfolio

Integrate and profile, rather than blindly recreate:

- TensorRT-LLM and compatible NVIDIA kernel paths.
- vLLM execution and attention backends.
- SGLang execution and attention/MoE paths.
- llama.cpp and GGUF-specific CPU/GPU kernels.
- ExLlama paths where their quant/kernel combination is best.
- MLX on Apple Silicon.
- ROCm/HIP and AMD-supported backends.
- FlashInfer and other compatible specialized kernel libraries.
- Triton/CUTLASS or equivalent custom kernels only when a reproducible gap remains.

The engine should select backend by model architecture, device, quant format, prompt/output mix, batch, and required serving API. It should not force all models through one generic backend.

### 48.6 Resident dense target interpretation

A 1.05–1.20× WeightSwarm target over the strongest comparable resident baseline means a 5–20% additional throughput improvement, not an additional 2–5×. The target is intentionally modest because a mature backend may already be close to a hardware ceiling.

A 1.30× stretch target is worth exploring only where WeightSwarm identifies a real source of avoidable overhead—such as a better compatible speculative method, kernel/quant co-design, reduced synchronization, or workload-specific compute elimination.

For a fully resident dense model without a beneficial speculative or compute-reduction method, WeightSwarm must be prepared to report parity. That is a valid result and better than claiming an artificial win.

## 49. Prebuilt quantization versus prebuilt quantization — the competitive tournament

The quant competition is a central WeightSwarm objective and must not be reduced to “derive locally versus fetch a file.” The relevant question is whether a WeightSwarm-produced prebuilt artifact can beat the best available prebuilt artifact for the same original model and execution conditions.

### 49.1 Five separate quant competitions

**Competition Q1 — same nominal quant label.** Compare upstream Q4_K_M against WeightSwarm Q4_K_M with the same backend, kernel, hardware and runtime. This isolates packing, alignment, tensor layout, metadata, and artifact-level differences.

**Competition Q2 — equal effective bits per weight.** Compare actual effective BPE, including scales, zero points, metadata, embeddings, output heads, and any higher-precision exceptions. Nominal “Q4” labels are not sufficient.

**Competition Q3 — equal quality.** Compare the fastest artifact meeting the same model-quality and task-quality tolerance. One artifact may use fewer bits through sensitivity-aware allocation while preserving equivalent output quality.

**Competition Q4 — equal memory footprint.** Compare artifacts within the same actual VRAM/RAM budget, including KV cache, activation buffers, workspace, runtime allocations and fragmentation reserve. A slightly larger weight format can lose if it squeezes KV capacity and reduces concurrency.

**Competition Q5 — hardware-native execution.** Compare formats and packings that map to the target device's supported matrix instructions and actual kernels: FP8, NVFP4, MXFP4, INT8, AWQ/GPTQ-style INT4, GGUF families, W4A16/W4A8 and hardware-specific mixed precision where supported.

A WeightSwarm Q4 is not a winner merely because it has a different name or lower file size. It must win on throughput, latency, memory, quality, or a clearly defined Pareto combination.

### 49.2 Why nominal Q4 versus Q4 can still differ

Two nominally Q4 artifacts can differ in:

- Group size and scale granularity.
- Symmetric versus asymmetric quantization.
- Zero-point representation.
- Per-channel/per-group/per-block decisions.
- Outlier handling.
- Tensor-specific precision exceptions.
- Calibration dataset and token distribution.
- Importance-matrix inputs.
- Activation-aware calibration.
- Clipping and range selection.
- Packing order and alignment.
- Padding and stride decisions.
- Scale/metadata overhead.
- Support for fused kernels.
- Whether the format maps efficiently to the target hardware.

However, if the byte representation, layout, kernels, memory placement and runtime behavior are effectively identical, WeightSwarm cannot expect a meaningful speed advantage from the artifact label alone.

### 49.3 Evidence that quantization must be benchmarked with its backend

An independent T4 benchmark harness reports for one AWQ INT4 checkpoint:

- vLLM, one user: FP16 51 output tok/s; AWQ 106 tok/s, approximately 2.08×.
- vLLM, 64 users: FP16 609 output tok/s; AWQ 637 tok/s, approximately 1.05×.
- SGLang, one user: FP16 45 output tok/s; AWQ 27 output tok/s, making the AWQ path slower in that test.
- SGLang, 64 users: FP16 384 output tok/s; AWQ 354 output tok/s, again slower in that test.

This is a small, specific T4 benchmark, not a universal ranking of those engines. Its value is showing that the same checkpoint and GPU can yield opposite quantization outcomes depending on backend kernels and workload. At higher concurrency, the benefit of smaller weights can shrink because KV-cache and attention traffic become more important.

NVIDIA's TensorRT-LLM quantization documentation reports FP8 versus FP16 speedups including 1.40–1.51× for specified GPT-J and Llama-2-7B H100 tests (batch sizes 1 and 8; input 1024/output 128; TP=1). It also describes a separate latency-constrained Llama-2-7B setup where FP8 at batch size 16 reached a reported 2.3× speedup. These are format/backend/hardware-specific results and do not show that every low-bit format beats every FP16 implementation.

### 49.4 WeightSwarm quantization tournament pipeline

For every model family and supported hardware class:

1. Fetch and verify the original source model and tokenizer.
2. Build a reference execution and quality suite.
3. Gather calibration corpora representative of target workload classes, with provenance and privacy controls.
4. Generate candidates across quant algorithms, group sizes, tensor overrides, calibration settings and packing formats.
5. Generate importance/sensitivity information where useful.
6. Evaluate quality on multiple task families, not one aggregate score alone.
7. Reject candidates outside the quality tolerance or with unacceptable regressions on critical capabilities.
8. Convert/pack artifacts for supported kernels and hardware.
9. Run backend compatibility and numerical correctness tests.
10. Benchmark prefill, decode, short/long contexts, batch/concurrency, memory, energy and end-to-end completion.
11. Pareto-rank candidates by quality, throughput, latency, memory, energy and file/transfer size.
12. Publish signed manifests with exact provenance and profile metadata.
13. Retain the upstream winner when it beats WeightSwarm's candidate.
14. Re-run the tournament when kernels, drivers, runtimes or hardware profiles materially change.

### 49.5 Quantization candidates to evaluate

- AWQ-style activation-aware quantization.
- GPTQ-style reconstruction/second-order approaches.
- GGUF quant families and tensor overrides.
- Importance-matrix-aware quantization.
- ModelOpt mixed-precision assignment.
- FP8 formats supported by the relevant hardware.
- NVFP4 and MXFP4 on compatible devices.
- W4A16 and W4A8 where the backend has optimized kernels.
- Per-layer, per-tensor, per-channel and per-expert allocation.
- Outlier-aware/hybrid precision.
- Nested/base-plus-refinement representation for oversubscribed models.
- BitNet/ternary-family models where the model was trained or specifically converted under a compatible method; do not present arbitrary FP16-to-1.58-bit conversion as quality preserving.

### 49.6 Initial quant competition targets

| Contest | Initial WeightSwarm target [W] | Stretch [H] | Required proof |
|---|---:|---:|---|
| Same nominal Q4, identical runtime/backend | 1.03–1.15× | 1.20× | Same source, same device, quality parity and profiler attribution |
| Equal-quality mixed-precision pack | 1.05–1.20× | 1.30× | Multi-task quality tolerance plus real inference speed |
| Equal-memory artifact | 1.05–1.20× useful throughput | 1.30× | Account for KV capacity, activations and concurrency |
| Hardware-native precision choice | Choose the fastest valid native representation | Model-specific | Backend-specific profile across supported driver/runtime versions |

These are target ranges, not evidence that WeightSwarm currently outperforms an upstream quant pack.

### 49.7 Derived quantization decision remains a separate problem

The earlier local-derivation conclusion remains unchanged: locally deriving a quant is not inherently faster than downloading a prebuilt artifact. The planner must compare:

- Source artifact already local or remotely available.
- Target artifact byte size.
- Effective peer/origin goodput.
- Quantization compute time.
- CPU/GPU contention with active inference.
- Output artifact validation/packing time.
- Whether the derived artifact is reusable across future sessions or LAN peers.
- Whether the canonical source must remain pinned.

A published, tested artifact should usually win for immediate readiness. Local derivation is attractive when the source is already resident, a precise variant does not exist, or the artifact will be reused enough to amortize derivation. The tournament and Execution Planner decide; there is no universal rule.

## 50. MoE competitive strategy — ExpertPack, adaptive precision and multi-tier execution

MoE remains one of the largest potential competitive opportunities because storage capacity and active per-token compute are different quantities. But the architecture must distinguish between work reduction, expert delivery, and expert execution.

### 50.1 SGLang SSD Expert Pack — the baseline WeightSwarm must meet

SGLang's published SSD Expert Pack path uses:

- A contiguous, independently addressable block for each layer/expert pair.
- Explicit metadata/offset calculations rather than scattered role reads.
- Aligned direct I/O (`O_DIRECT`) into pinned staging buffers where supported.
- Asynchronous H2D transfer into a byte-budgeted GPU expert cache.
- Complete expert entries containing the necessary gate/up/down data.
- Cache sizing that protects model, CUDA, activation and non-cache allocations.

The cited August 29, 2026 tests used an Intel Ultra5 230F, 32 GB host memory, 2 TB TiPro9000 NVMe and RTX 5090 32 GB VRAM. The SGLang article reports DeepSeek-V4-Flash decode improvements of 6.92× on Alpaca and 6.55× on MMLU against its stated Ollama baseline, and prefill improvements of 2.28× and 3.39×. The article also describes the Kimi-K3 path and validation details.

These results prove the value of expert-oriented physical layout and optimized transfer. They do not show that WeightSwarm can beat SGLang Expert Pack or that the same ratios apply to arbitrary models, storage devices, or batch sizes. The baseline is the exact one in the article, not every possible optimized local runtime.

### 50.2 What WeightSwarm must absorb

ExpertPack must be more than an index over generic tensor chunks. It should use an execution-oriented layout with:

- Per-layer/per-expert contiguous payloads.
- Role offsets and shape/dtype metadata.
- Alignment-aware storage extents.
- Direct-I/O-compatible offsets and lengths where applicable.
- Pinned buffer pools with bounded staging slots.
- Asynchronous read and H2D event chains.
- Complete-expert admission, unless an architecture justifies smaller indivisible execution blocks.
- Cache byte budgets and reserve calculations.
- Correctness checks, checksums and fallback counters.
- Support for local NVMe, LAN peer and WAN source resolution.

The system must benchmark direct I/O against page-cache reads per device. `O_DIRECT` removes a staging copy in the supported path; it does not raise the SSD's physical bandwidth and is not guaranteed to win on every filesystem/device/runtime.

### 50.3 APRO-MoE adaptive precision — the next critical baseline

APRO-MoE (arXiv:2612.16084, submitted December 10, 2026) proposes nested expert weights with an executable low-precision base held in memory and separate refinement data for precision upgrades. Its policy uses recent routing history and accumulated gating weight to decide which experts receive higher precision, while frequently invoked selected experts receive priority in GPU residency.

The authors report on Qwen3.5-122B-A10B and Qwen3.5-397B-A17B:

- 10.0–20.9× request-level prefill throughput versus the fastest evaluated SSD-offloading baseline for the corresponding metric/setting.
- 2.1–2.6× single-request decode rate versus the fastest evaluated baseline.
- At 16 concurrent requests, 19.75× and 9.86× aggregate output throughput versus the fastest evaluated baseline on the two models.
- MMLU and HellaSwag scores within 0.3 percentage points of the uniform high-precision baseline in the authors' evaluation setting.

These unusually large figures are not comparable to generic tok/s ratios without their exact request-level metric and tested conditions. They are not incremental WeightSwarm gains and must not be presented as the expected advantage over APRO-MoE itself.

### 50.4 WeightSwarm MoE extension beyond the current design

The new MoE control plane should jointly select:

1. Which experts are resident in VRAM.
2. Which experts are staged in pinned host memory.
3. Which experts stay on NVMe.
4. Which expert packs are available from LAN or WAN peers.
5. Which expert predictions are worth prefetching.
6. Which precision base is immediately executable.
7. Which refinement data is worth fetching.
8. Which CPU/GPU kernel path executes the expert.
9. Whether requests can share a working set or coalesce reads.
10. Which cache entries to evict under a memory/deadline budget.

The planner must account for predicted routing probability, gating weight, confidence, expert byte size, precision sensitivity, transfer latency, compute cost, cache reuse across requests, current queue, and the cost of a wrong prediction.

### 50.5 Confidence-aware prefetch and correctness

A prediction does not change the model's actual router decision. Prefetch is speculative resource preparation only. When a prediction is wrong, the correct selected expert must still be fetched and executed. The system may not silently replace a selected expert with a predicted expert or reduce top-k without an explicit model change and quality validation.

For each predicted expert `e`, estimate:

`expected_prefetch_value(e) = P(activation_e) * miss_latency_saved(e) - transfer_cost(e) - staging_cost(e) - eviction_cost(e) - contention_cost(e)`

Prefetch only when expected value is positive and the request deadline/cache policy supports it. Use confidence buckets, not a single hard threshold. Include false-positive bandwidth and cache pollution in the objective.

### 50.6 Cross-request expert locality

If multiple independent requests repeatedly activate the same experts, the system can exploit shared locality even if their token streams are not identical.

Candidate mechanisms:

- Aggregate live demand by model/layer/expert.
- Coalesce concurrent reads of the same expert pack.
- Retain high-value experts based on cross-request reuse, not only one session's LRU history.
- Schedule batches to exploit common expert residency while respecting latency SLOs.
- Use swarm-wide aggregate popularity only as a cold-start prior; local actual routing overrides it.
- Replicate popular expert packs in regional/LAN locations when storage and privacy policies permit.

The router remains authoritative. Popularity predicts resource demand; it does not prescribe routing.

### 50.7 MoE competitive target ranges

| Comparison | Initial target [W] | Stretch [H] | Evidence boundary |
|---|---:|---:|---|
| Against naive demand SSD offload | 2–5× in suitable models/conditions | Higher where baseline exposes severe stalls | Not a claim against optimized ExpertPack/APRO |
| Against matched SGLang SSD Expert Pack | 1.10–1.30× | 1.50× | Same GPU, SSD, model/format, request mix, batch and correctness |
| Against matched APRO-MoE | 1.10–1.30× | 1.50× | Must use same model, quality tolerance, memory and concurrency |
| Prefill on heavily oversubscribed MoE | 1.10–1.30× vs optimized path | 1.50× | Report request-level throughput and TTFT separately |
| Concurrent aggregate throughput | 1.10–1.30× vs strongest matched path | 1.50× | Same concurrency and SLO attainment |

A 1.5–2.0× lead over a strong adaptive-precision specialist would be an exceptional research result, not an assumed outcome. It may require a new execution path, additional hardware bandwidth, or a demonstrably weaker baseline bottleneck.

## 51. Prefill, KV, prefix reuse and multi-model context

KV cache was previously a non-goal of WeightSwarm's weight-distribution protocol. That remains a valid separation for the network data plane. However, a complete inference acceleration platform should provide an optional local runtime bridge for KV/prefix optimization.

### 51.1 PPD: repeated-turn TTFT

The PPD paper, published in Proceedings of Machine Learning Research in 2026, observes that append-prefill for later turns can reuse cached KV states and is less disruptive to decode than full prefill. It dynamically routes compatible later-turn prefill to decode nodes with existing KV state. The authors report about 68% lower Turn 2+ TTFT while maintaining competitive TPOT in their evaluation.

WeightSwarm should adopt the idea as a local/cache-aware scheduling option where the runtime topology and cache ownership make it applicable. It is not a 68% universal improvement to all prompts or first-turn requests.

### 51.2 PrefillShare: shared computation for compatible specialist models

PrefillShare addresses multi-agent workflows where several task-specialized models repeatedly process a common prompt prefix. It factorizes models into shared prefill and per-task decode modules, with a frozen prefill module and fine-tuned decode modules. Its paper reports 4.5× lower p95 latency and 3.9× higher throughput in its multi-model agent workload.

This is not generic arbitrary KV sharing across unrelated models. It requires compatible/factorized model architecture and training. WeightSwarm should create a model-family compatibility registry and investigate this for model families where shared-prefix computation can be made semantically valid.

### 51.3 CoRE and APP: global cache residency and prefix eviction

The December 10, 2026 CoRE/APP paper proposes coordinated multi-instance KV residency and adaptive prefix eviction. On four agentic coding workloads served by vLLM with Mooncake, the authors report:

- CoRE: up to 38% lower mean TTFT with a host tier and 52% without one in their settings.
- APP: up to 34% lower mean TTFT.
- APP raises contiguous-prefix hit rate by 6.4 percentage points over LRU in simulation.

These results support a separate global cache controller for multiple local inference instances, with duplicate copies reclaimed and eviction informed by context mutation and revisit behavior.

### 51.4 KVCC: avoid hard-coding every KV optimization into every runtime

KVCC proposes a DSL/compiler/runtime for integrating KV-cache optimization methods into unmodified serving engines through a set of common primitive operations. It reports matching or exceeding hand-integrated performance with substantially fewer lines of code, and up to 3.3× higher output throughput for methods without prior hand-written integration in its evaluations.

WeightSwarm should study a plugin/compiler boundary for cache methods. The goal is to keep optimization algorithms modular without injecting high overhead or maintenance complexity into every backend.

### 51.5 WeightSwarm KV bridge

Proposed optional component: `ws-kv-bridge`.

Responsibilities:

- Prefix hashing and identity with tokenizer/model/template/version metadata.
- Safe cache compatibility checks.
- Local GPU/CPU/NVMe KV placement.
- Cache admission, eviction and deduplication.
- Repeated-turn append-prefill recognition.
- Agent/workflow shared-context tracking.
- Model-family shared-prefill compatibility when explicitly supported.
- KV quantization/format selection using quality and memory budgets.
- Integration with serving-engine cache APIs.
- Optional trusted LAN sharing, disabled by default for private conversation state.

KV and prompts must not be uploaded to the public swarm by default. WeightSwarm's population telemetry must not contain prompt content, KV tensors, completions, or per-user context identifiers.

### 51.6 KV and prefill target interpretation

A target of 10–30% additional TTFT reduction over a strong matched cache baseline is a plausible early WeightSwarm objective for selected repetitive workloads. A 1.5× latency-speedup outcome may be possible in a highly repetitive, capacity-constrained workflow, but it must be measured against an already optimized cache implementation. The 68%, 38–52%, 34%, and 3.9×/4.5× figures belong to the cited research systems and their own metrics.

## 52. Concurrency, queueing, goodput and workload scheduling

A local inference system has at least two competing goals:

- Minimize one request's latency.
- Maximize useful completed work across concurrent requests.

Maximizing batch size or aggregate output tokens/s can harm individual TTFT, TPOT, tail latency and user experience. WeightSwarm needs a configurable profile objective rather than one global throughput number.

### 52.1 Required scheduler inputs

- Request priority and deadline.
- SLO class.
- Prompt length and predicted output length.
- Model, quantization and backend.
- Model and adapter residency.
- KV cache occupancy and prefix hit opportunity.
- Draft model and speculative method availability.
- Expert working-set overlap.
- GPU/CPU utilization and memory bandwidth.
- Compute and memory queue depth.
- Expected prefill/decode interference.
- Model transition and staging cost.
- Energy/thermal state where available.

### 52.2 Scheduling strategies

- Continuous batching with bounded wait and deadline-aware admission.
- Chunked prefill to prevent long prompts from monopolizing execution.
- Prefill/decode separation when it improves the target SLO and hardware topology supports it.
- Append-prefill routing to cache-owning decode resources where appropriate.
- Expert-aware batch formation without starving low-frequency experts/requests.
- Speculation-aware resource budgeting so drafts do not harm other active requests.
- Model-set scheduling for multi-model workflows.
- Queue-aware model selection when equivalent-quality alternatives exist.
- Backpressure and admission control to prevent overload from creating unbounded tail latency.

### 52.3 Target against a strong serving baseline

Initial WeightSwarm goals:

- 1.05–1.20× aggregate output throughput at the same SLO/concurrency.
- 10–20% lower p95 latency in workloads where scheduling waste is measurable.
- 5–15 percentage-point improvement in goodput under an agreed SLO where the baseline has avoidable misses or queueing.
- 10–20% lower GPU idle time where idle periods are caused by avoidable scheduling, data readiness or model transitions.

Stretch ambition: 1.30–1.50× throughput or materially better goodput for carefully selected workflows. These figures must not be stated as universal improvements.

### 52.4 Concurrency scaling is not a competitor speedup

A benchmark where aggregate throughput rises from one user to 64 users demonstrates the value of batching/concurrency under additional demand. It does not show that one inference system is 64× faster than another. Compare engines at the same concurrency and report both aggregate output tokens/s and per-request p50/p95/p99 TTFT, TPOT and ITL.

## 53. Multi-model workflows and task-level performance

For agentic tasks, tokens/s is not the only useful objective. The system should measure successful completed tasks per hour, time to verified result, cost/energy per task, and failure/retry rate.

### 53.1 Resident workflow sets

A workflow may include a router, planner, coder, reviewer, verifier, retrieval model, embedding model, reranker, draft model and adapters. The optimizer should plan a set of resources instead of choosing each model independently.

For every workflow graph, calculate:

- Which model(s) should remain in VRAM.
- Which models should remain in host RAM.
- Which weights/experts should remain on NVMe.
- Which adapters should be pinned.
- Which execution graphs should be warm.
- Which prefixes/KV states are reusable.
- Which transitions can be prepared in parallel.
- Which resources must be reserved for the next critical node.
- Whether concurrent model execution or sequential execution is better.

### 53.2 Predictive preparation

Prediction should be based primarily on the actual workflow graph, prior transitions, task type and local session state. Time-of-day habits may be a low-confidence hint, not the primary signal.

Prepare the likely next model, adapter, draft, kernel/graph state and context when the current stage has slack. The system must avoid preloading speculative models that evict the current working set or consume resources needed for the active task.

### 53.3 Model cascade and specialist routing

Where semantics permit, a small/cheap model can handle simple requests and escalate harder cases to a larger model. WeightSwarm can make the cascade hardware- and quality-aware by profiling task classes, calibration confidence and escalation rates.

Do not silently route difficult tasks to a weaker model to increase throughput. The routing policy must preserve task success and provide an explicit quality/speed profile.

### 53.4 Context compaction and reuse

Candidate mechanisms:

- Reuse unchanged prefix/KV state.
- Avoid repeating tool outputs in each model prompt where a structured context reference is semantically safe.
- Compact history with explicit preservation of high-value facts and tool state.
- Reuse compatible embeddings/reranker results.
- Cache deterministic transformations and retrieval results.
- Share prefill only where architecture and model compatibility allow it.

### 53.5 Workflow target ranges

Against sequential cold model execution, 2–4× lower task completion time can be a worthwhile target for workflows with repeated context, multiple model transitions, and predictable stages. Against an already optimized multi-model workflow, target 1.10–1.50×. The reported PrefillShare 3.9× throughput belongs to its factorized shared-prefill setting and must not be generalized to arbitrary agent workflows.

## 54. Model acquisition, transitions and network contribution

The network remains a separate competitive field. Its gains are primarily load-time, availability, storage, and transition improvements—not steady-state decode acceleration for a fully resident dense model.

### 54.1 Multi-peer materialization

A 1.5–3× target over a constrained single origin is reasonable when multiple peers provide independent aggregate goodput, the content is sufficiently replicated, and receiver/downlink constraints do not dominate. A 5–10× result is possible against an extremely throttled origin but should be labeled as a specific network comparison, not a general WeightSwarm multiplier.

### 54.2 Delta and adapter transfers

Fine-tunes and adapters can be much smaller than full model artifacts. A delta can reduce bytes by 10–100× or more in favorable cases depending on the actual changed parameters and representation. Report the exact delta/full size ratio for each family; do not assume all fine-tunes share a compact delta.

### 54.3 Predictive transition

The orchestrator can hide 80–100% of predictable wait if the next model's hot set is staged before the workflow needs it and there is sufficient spare memory/bandwidth. This means the user experiences little or no wait; it does not mean the physical materialization is instantaneous.

### 54.4 Best source selection

The source hierarchy must be selected by predicted time-to-ready, correctness, and policy:

1. Existing VRAM/unified-memory tensor.
2. Local RAM/pinned cache.
3. Local NVMe.
4. Trusted LAN cache.
5. Nearby/regional peers.
6. Other WAN peers or origin.

The best source can differ per expert/tensor. Do not force WAN delivery when local SSD is faster or re-fetch an artifact already resident.

## 55. Hardware and energy strategy

WeightSwarm's optimizer needs hardware-specific execution profiles. It must not assume CUDA semantics apply to all devices.

### 55.1 NVIDIA

Profile tensor-core paths, FP8/FP4 support, memory bandwidth, CUDA graphs, launch overhead, attention/MoE kernels, H2D overlap and device-specific quant formats. TensorRT-LLM is a key baseline for supported NVIDIA setups, alongside vLLM, SGLang and specialized local runtimes.

### 55.2 AMD

Profile ROCm/HIP kernels, memory placement, supported low-bit matrix paths, attention/MoE backends, host-device transfers and graph support. Compare with the best AMD-tuned stack, not a default CUDA-oriented implementation.

### 55.3 Apple Silicon

Treat unified memory as a different placement problem. Profile Metal/MLX kernels, CPU/GPU split, memory bandwidth, thermal behavior, unified-memory pressure, quant format and graph/warm-up behavior. Do not apply discrete-GPU VRAM assumptions directly.

### 55.4 CPU execution

Evaluate AVX2/AVX-512/AMX or applicable architecture-specific paths, NUMA placement, thread affinity, vectorized dequantization, cache blocking, low-bit GEMM, and expert execution. CPU work may be faster for some operations or devices, but CPU/GPU placement must include transfer and synchronization costs.

### 55.5 Multiple local GPUs

Optimize tensor/pipeline parallel placement, topology, peer-to-peer transfer, layer grouping, interconnect bandwidth, model shard residency and pipeline balance. A larger GPU count does not automatically improve single-stream latency; measure both single-request and aggregate workloads.

### 55.6 BitNet and low-bit-native models

Include BitNet/ternary-specific inference where the model is trained or released for the representation. Specialized ternary execution can offer a different memory/compute regime, but arbitrary model conversion to 1.58-bit is not a quality-preserving shortcut. Treat low-bit-native model families as separate catalog classes with their own tokenizer, architecture, quality and backend profiles.

### 55.7 Energy and thermal management

Add energy-aware profiles that measure joules per useful token/task, power, temperature, clock throttling and idle energy. A configuration that wins a short benchmark but thermally throttles during a long workload is not the winner. Optimize quality-adjusted energy, not just instantaneous tok/s/W.

### 55.8 Hardware target ranges

Against generic/default configurations, a 1.10–1.25× improvement in selected workloads may be a reasonable tuning target. Against the strongest hardware-specific implementation, 1.05–1.10× is a more conservative initial target. The actual headroom must be measured per device, architecture and backend.

## 56. Integrated WeightSwarm Execution Planner (WSEP)

The latest competitive findings make the Execution Planner the central missing control architecture. It should coordinate the levers already captured in Revisions 1 and 2 rather than treating the catalog as a loose collection of optimizations.

### 56.1 Planner responsibilities

Given a request/workflow, WSEP selects or recommends:

- Model and model family.
- Prebuilt artifact and precision.
- Backend and device placement.
- Kernel/attention/MoE implementation.
- Speculative method, draft and verification policy.
- Weight and expert residency.
- KV/prefix cache policy.
- Batch/queue/scheduling policy.
- Model/adapter transition plan.
- Source location and prefetch strategy.
- Profile objective: interactive, balanced, throughput, quality-first, memory-constrained, energy-aware or custom.

### 56.2 Multi-objective objective function

Do not optimize one unweighted score. The planner should expose profile-specific objectives and hard constraints. Candidate objective dimensions:

- TTFT.
- TPOT/ITL distribution.
- End-to-end latency.
- Aggregate output throughput.
- Goodput under SLO.
- Task success/quality.
- Peak VRAM/RAM/NVMe usage.
- Energy per useful output/task.
- Model/artifact acquisition time.
- Transition wait.
- Network egress and storage cost.

One possible abstract objective is:

`minimize J = w1*TTFT + w2*TPOT_p95 + w3*E2E + w4*energy_per_task + w5*resource_cost + w6*quality_loss_penalty`

subject to:

- Quality >= required threshold.
- Memory <= configured budget.
- Deadline/SLO constraints.
- Artifact/license/security validity.
- Runtime/kernel compatibility.
- Correctness invariants.

Weights are profile-dependent. Some constraints should be hard constraints, not tradeable penalties. A quality-first profile must not silently accept quality loss to improve tok/s.

### 56.3 Three timescales of control

**Offline/installation timescale:** build candidate artifacts, compile kernels, run full benchmark tournaments, learn hardware profiles, and publish signed Execution Capsules.

**Session/request timescale:** select model/quant/backend/speculation/cache/scheduling configuration, reserve memory, warm or retrieve required assets, and plan model transitions.

**Runtime timescale:** update batch decisions, expert cache admission, speculative budget, request scheduling and bounded prefetch decisions from actual telemetry. Do not put heavyweight model selection or profile search into a per-token critical path.

### 56.4 Controller overhead and stability

The optimizer itself must not become the bottleneck. Requirements:

- Cache recommendations and reuse profiles.
- Make hot-path decisions with bounded, predictable CPU cost.
- Separate control-plane operations from device execution.
- Use hysteresis before changing backend/configuration.
- Avoid rapid oscillation between quant, draft, cache or placement strategies.
- Enforce per-session resource reservations.
- Revert to a known-safe configuration on timeout, incompatibility or failed validation.
- Log why a decision was made without exposing prompt or private content.

### 56.5 Profile and balance system

Retain the profile and balance idea as a first-class product mechanism.

Recommended profiles:

| Profile | Primary objective | Trade-off policy |
|---|---|---|
| Interactive | Low TTFT and p95 ITL | Sacrifice aggregate throughput if necessary |
| Balanced | Pareto-balanced latency, throughput, quality and energy | Avoid extreme single-metric choices |
| Maximum speed | Best per-request throughput on current workload | Use speculation and compute where beneficial |
| Maximum throughput | Aggregate output tokens/s and goodput | Batch and schedule within SLO |
| Quality-first | Best quality at allowed latency/memory | Prefer higher precision and validate |
| Memory-constrained | Fit the workload without pathological paging | Aggressive residency/precision planning |
| Energy-aware | Minimize joules per useful token/task | Include thermal and idle power |
| Workflow | Minimize end-to-end task completion time | Use residency, reuse, prefetch and cascade |
| Custom | User-defined priorities and hard bounds | Preserve transparent trade-offs |

Profiles must be recommendations backed by benchmark data, not fixed marketing tiers. The UI should show expected trade-offs, confidence and profile freshness.

## 57. Execution Capsules and reproducible deployment

An Execution Capsule packages the measured winning combination, not just model weights.

Candidate contents:

- Model/manifest hash.
- Tokenizer and chat template version.
- Artifact hash and quantization provenance.
- Backend/runtime version and build flags.
- Kernel and attention implementation identifiers.
- Hardware capability requirements.
- Speculative method/draft/head/verification configuration.
- Memory plan and KV cache budget.
- ExpertPack/refinement references where applicable.
- Warm-up and graph-capture recipe.
- Benchmark profile and quality report.
- Expected metrics by workload class.
- Signed compatibility and execution metadata.

An Execution Capsule is a reproducible recipe with exact content hashes, not an opaque executable or a guarantee that results transfer to different driver/runtime versions. It should be safe to reject and fall back when the hardware or software environment no longer matches its compatibility predicates.

## 58. Competitive baseline matrix and required proof

### 58.1 Dense local inference baseline set

For each selected model/hardware combination, compare the strongest applicable configurations of:

- TensorRT-LLM on supported NVIDIA hardware.
- vLLM.
- SGLang.
- llama.cpp.
- ExLlama/ExLlamaV2 where applicable.
- MLX on Apple Silicon.
- Hardware/vendor-specific optimized backend.

Include both normal autoregressive decode and the strongest compatible speculative configuration. Comparing WeightSwarm speculation only against vanilla decode is not sufficient to claim superiority over a competitor that already supports speculation.

### 58.2 Quant baseline set

For each source model and hardware class, include the strongest relevant upstream artifacts and formats:

- Official/vendor optimized checkpoint where available.
- Well-maintained community quant artifacts.
- AWQ/GPTQ where backend-supported.
- GGUF quant families and tensor overrides.
- FP8/NVFP4/MXFP4/INT8 where hardware-native.
- WeightSwarm tournament winner.

Run the same backend where possible to isolate artifact differences, then the best backend per artifact to compare the real user-facing system.

### 58.3 MoE baseline set

- SGLang SSD Expert Pack.
- APRO-MoE and compatible adaptive-precision implementations.
- llama.cpp/SSD MoE streaming paths.
- Mixtral-offloading and other relevant offload systems.
- vLLM/SGLang CPU or expert-offloading configurations.
- Local NVMe and local RAM baselines.

Use the same model, quantization, expert top-k, SSD, CPU, GPU, host memory, request trace and concurrency. Include baseline and optimized-cache states.

### 58.4 KV and workflow baseline set

- vLLM prefix caching.
- SGLang RadixAttention/HiCache and relevant cache features.
- PPD where applicable.
- CoRE/APP-like multi-instance residency/eviction.
- PrefillShare only for compatible factorized/shared-prefill model architectures.
- KVCC or equivalent plugin/compiler approaches where relevant.
- Sequential cold workflows and best available resident workflow scheduling.

### 58.5 Benchmark metrics

Every run should report:

- TTFT p50/p95/p99.
- TPOT p50/p95/p99.
- ITL distribution.
- End-to-end request latency.
- Request throughput.
- Output tokens/s and total tokens/s.
- Goodput at stated SLOs.
- Task success/correctness/quality.
- Peak and time-varying VRAM/RAM/pinned memory/NVMe use.
- KV hit rate and prefix hit rate.
- Expert cache hit/miss rate and prediction precision/recall.
- SSD, LAN, WAN and H2D bytes/time.
- Speculative acceptance length, draft time and verification time.
- GPU utilization, SM occupancy, memory bandwidth and stall reason.
- CPU utilization, NUMA traffic and thread scheduling.
- Energy per token/task and thermal behavior.
- Cold-start and warm-start results.

The vLLM benchmark documentation explicitly warns that metric terminology varies among tools. WeightSwarm should publish measurement points and formulas, not just metric names.

### 58.6 Controlled benchmark classes

**Microbenchmarks:** isolate kernel, quantization, transfer, cache and scheduler costs.

**Single-request benchmarks:** measure interactivity, TTFT, TPOT and end-to-end latency.

**Concurrent-serving benchmarks:** measure output throughput, goodput, queueing and p95/p99 latency under fixed arrival rates.

**Long-context benchmarks:** stress KV, prefill, attention and cache policies.

**MoE benchmarks:** include expert skew, router traces, cold/warm working sets, prefill and decode, and realistic concurrent request traces.

**Multi-model workflow benchmarks:** replay identical task graphs, contexts, model transitions, adapter selections and tool outputs.

**Network benchmarks:** vary peer count, RTT, loss, uplink/downlink, churn, NAT, peer reliability and locality.

**End-to-end user benchmarks:** measure completed correct tasks, perceived wait, memory, energy and reliability.

### 58.7 Statistical and experimental controls

- Publish exact machine configuration, GPU/CPU model, memory, SSD, OS, driver, runtime versions and commits.
- Pin CPU affinity/NUMA where relevant.
- Fix clocks or record dynamic clocks and thermal state.
- Report warmup and repetitions.
- Separate cold-cache, warm-cache and steady-state measurements.
- Use identical prompt/output token targets where semantics permit.
- Use fixed arrival patterns and concurrency.
- Include multiple workload/task categories.
- Report distributions and confidence intervals, not only averages.
- Use paired runs and randomized ordering where possible.
- Preserve raw traces and scripts.
- Make quality/correctness checks part of the benchmark, not a separate afterthought.
- Publish baseline configuration and tuning effort; do not compare WeightSwarm tuned against competitor defaults only.

## 59. Final competitive target table and priority plan

### 59.1 Near-term target table

| Field | First success criterion | Strong win | Exceptional breakthrough |
|---|---|---|---|
| Resident dense inference | Match strongest backend; no regression | 1.05–1.10× matched throughput/latency improvement | 1.20–1.30× on multiple representative workloads |
| Speculative portfolio | Match best available method per task | 1.05–1.20× over strongest compatible speculative configuration | 1.30× or greater repeatedly on matched tasks |
| Prebuilt quant | Match upstream quality/performance | 1.03–1.15× at equivalent quality and conditions | 1.20× or better without quality regression |
| MoE ExpertPack | Match SGLang Expert Pack/APRO under equal hardware | 1.10–1.30× over strongest matched baseline | 1.50×+ with clear bottleneck attribution |
| KV/prefix reuse | Match leading cache system | 10–30% additional TTFT reduction on repeated workflows | 1.50× latency speedup on selected workload classes |
| Concurrent serving | Match goodput/latency at target SLO | 1.05–1.20× goodput/throughput | 1.30–1.50× without worsening SLOs |
| Multi-model workflows | Match optimized resident workflow | 1.10–1.50× task completion throughput | 2× on repeated-context/multi-transition tasks |
| Model acquisition | Match origin/CDN path where it is best | 1.5–3× against constrained single origin | 5–10× only where origin bottleneck supports it |
| Transitions | Reduce visible wait | Hide 80–100% of predictable wait | Near-zero perceived transition for resident/cached workflows |
| Heterogeneous hardware | Match best platform-native backend | 1.05–1.10× over strongest tuned baseline | 1.20–1.30× in selected cases |
| Energy | Match useful work/J | 1.05–1.20× energy efficiency | 1.30× with equivalent quality and SLO |

The table is a staged target system. A target is considered reached only if reproduced on more than one workload trace and with a published baseline configuration.

### 59.2 Priority 0 — Competitive truth before optimization

Build the benchmark matrix and reproducibility harness first. Establish which backend actually wins on each target machine. Benchmark default and tuned competitors. Include speculative and quantized baselines. Without this baseline, WeightSwarm cannot know which mechanism deserves investment.

### 59.3 Priority 1 — Execution Planner and profile store

Implement the hardware/workload capability inventory, profile schema, multi-objective candidate selection, compatibility checks, recommendation cache, safe fallback and decision trace. Keep optimizer overhead off the token critical path.

### 59.4 Priority 2 — Prebuilt quant tournament

Build the candidate-generation, calibration, quality gate, packing, kernel-compatibility, benchmark and signed artifact pipeline. Start with a small set of popular model families and two hardware targets. Publish upstream artifact winners as winners; do not force WeightSwarm artifacts.

### 59.5 Priority 3 — ExpertPack path

Implement contiguous expert artifact layout, alignment-aware direct I/O, pinned staging pool, asynchronous H2D, byte-budgeted GPU cache and precise instrumentation. Reproduce the SGLang benchmark before attempting to beat it.

### 59.6 Priority 4 — Adaptive precision and MoE controller

Implement nested base/refinement representation, confidence-aware prefetch, per-expert sensitivity, cross-request locality, precision/refinement cache, and cost-based source selection. Compare directly against APRO-MoE and other available adaptive-precision baselines.

### 59.7 Priority 5 — Speculative portfolio

Integrate the best compatible speculative methods, tree verification and adaptive budget selection. Profile by task, target, hardware, quant and concurrency. First reproduce the strongest known methods before adding custom algorithms.

### 59.8 Priority 6 — KV and prefix bridge

Integrate supported local prefix/KV reuse, repeated-turn append-prefill scheduling and multi-instance cache coordination. Investigate PrefillShare only for compatible factorized model families. Evaluate KVCC-style modular integration.

### 59.9 Priority 7 — Workflow optimizer and execution capsules

Model the workflow graph, resident set, adapters, contexts, warm graphs, transitions and task-success metrics. Generate signed execution capsules that reproduce the benchmarked configuration.

### 59.10 Priority 8 — WAN/LAN federation and population profiles

Expand expert and tensor delivery across LAN/WAN. Keep private KV/context local by default. Use anonymized aggregates as priors, with local telemetry overriding them. Measure actual contribution of network priors to performance through ablation.

## 60. Corrected interpretation of ambitious multiplier claims

This section is added to prevent the competitive tables from being misread.

### 60.1 Ordinary baseline versus state-of-the-art baseline

A technique can produce a large improvement against a naive or older implementation and only a small improvement against the current best implementation. Both results can be valid, but they answer different questions.

Examples:

- Speculative decoding can produce 2.36–5.55× vs vanilla NVFP4 in the cited Jetson benchmark. That does not imply 2.36–5.55× over the best speculative method.
- APRO-MoE reports large gains over its fastest evaluated SSD-offload baseline. That does not imply 10–20.9× over SGLang Expert Pack or every optimized MoE path.
- SGLang Expert Pack reports large improvements over its stated baseline. That does not prove it beats APRO-MoE or all local NVMe systems.
- Quantization can provide a large gain at batch 1 and a small gain at high concurrency when another resource becomes limiting.
- Shared prefill can produce large gains for compatible model families; it is not arbitrary KV transfer between any two model architectures.

### 60.2 Why the strongest baseline may leave little headroom

If the strongest baseline already uses the same quantization, kernel, attention implementation, speculative method, cache policy and batch scheduler, the remaining headroom may be small. WeightSwarm then needs one of:

- A genuinely better algorithm or representation.
- A better combination whose interaction is not present in the baseline.
- More effective memory/compute bandwidth through different placement or additional resources.
- Elimination of duplicated computation.
- Better workload scheduling under the same SLO.
- A stronger artifact at equivalent quality and memory.

Otherwise parity is the correct expectation.

### 60.3 “Supersede” is field-specific

WeightSwarm may supersede a system in expert delivery while using another system's backend for resident dense decode. It may win on multi-model workflow completion while matching vLLM on one-model serving. It may produce a better Q4 artifact while using TensorRT-LLM to execute it.

The end goal is broad system superiority across defined workloads, not the false premise that one codebase must replace every specialist implementation in every domain.

## 61. Updated research register — competitive comparison evidence

These sources extend, rather than replace, the Revision 2 source register. The result descriptions below retain each source's own comparison scope.

### S25 — NVIDIA TensorRT Edge-LLM speculative method comparison

[Speculative Decoding Method Comparison on Jetson AGX Thor](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/tech_blogs/speculative-decoding-method-comparison.html) — Qwen3-8B and Qwen3.8-27B results for EAGLE-3/4, DSpark, DFlash/DFlash2, JetSpec, Domino, MTP and DDTree. Includes decode and end-to-end tokens/s, acceptance length, draft/verify time, memory and multiple benchmark sets. The large gains are against vanilla NVFP4 in the same evaluation, not against all state-of-the-art speculative systems.

### S26 — TensorRT-LLM quantization benchmark

[Quantization in TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/quantization-in-TRT-LLM.md) — FP8/INT8 versus FP16 performance and quality tables. Reports selected H100 results, including FP8 1.40–1.51× for specified configurations and a separate latency-constrained 2.3× result. Model, batch, input/output length and hardware are part of the claim.

### S27 — T4 vLLM/SGLang quantization benchmark harness

[llm-serving-bench](https://github.com/Nirmitdagli/llm-serving-bench) — one public benchmark harness with T4 FP16/AWQ results illustrating strong backend dependence. The results are specific to its environment, checkpoint, runtime versions and workload. Reproduce before treating them as canonical.

### S28 — PPD multi-turn prefill/decode routing

[Not All Prefills Are Equal: PPD Disaggregation for Multi-turn LLM Serving](https://proceedings.mlr.press/v306/li26dq.html) — PPD uses cached KV state for later-turn append-prefill and reports about 68% lower Turn 2+ TTFT in its evaluation while maintaining competitive TPOT.

### S29 — PrefillShare

[PrefillShare: A Shared Prefill Module for KV Reuse in Multi-LLM Disaggregated Serving](https://arxiv.org/abs/2602.12029) — shared prefill for compatible/factorized task-specific models; reports 4.5× lower p95 latency and 3.9× higher throughput in its multi-model agent workload.

### S30 — CoRE and APP

[Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving](https://arxiv.org/abs/2612.16206) — global multi-instance KV residency, duplicate-copy reclamation, adaptive prefix eviction; reports up to 38%/52% mean TTFT reductions for CoRE in its settings and up to 34% for APP.

### S31 — KVCC

[KVCC: Compiling KV Cache Optimizations into Production Inference Engines](https://arxiv.org/abs/2612.16243) — DSL/compiler/runtime that implements a set of KV-cache primitives for vLLM/SGLang. Reports matching/exceeding some hand-written integrations with substantially fewer lines and up to 3.3× output throughput for methods that lacked prior hand integration.

### S32 — vLLM benchmark metric definitions

[vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) — definitions and measurement boundaries for TTFT, ITL, TPOT and serving metrics. Useful because tool terminology can differ; compare formulas and measurement points.

### S33 — NVIDIA ModelOpt / AutoQuantize

[ModelOpt AutoQuantize](https://nvidia.github.io/Model-Optimizer/announcements/20260824-autoquantize.html) and [Nemotron 3 Ultra NVFP4 checkpoint creation](https://developer.nvidia.com/blog/creating-the-nvidia-nemotron-3-ultra-nvfp4-checkpoint-with-nvidia-model-optimizer/) — mixed-precision assignment and model-specific quantization calibration. Supports the conclusion that WeightSwarm's quant tournament must treat layer/tensor precision as an optimization variable, not a single nominal bit width.

## 62. Final Revision 3 conclusion

The full competitive goal is now explicit.

**Best local inference:** WeightSwarm must match the strongest applicable runtime first, then beat it in defined fields through a better artifact, backend/kernel choice, speculation portfolio, memory plan, or avoidance of duplicated work. For a fully resident dense model that already runs at the hardware limit without a beneficial speculative or compute-reduction method, parity may be the correct result. A universal 2× claim is not credible.

**Best overall inference system:** This is the larger opportunity. WeightSwarm can coordinate model/quant/backend selection, kernels, speculative decoding, MoE expert execution, adaptive precision, KV/prefix reuse, concurrency, model residency, predictive transitions, LAN/WAN delivery and workflow scheduling. Its strongest advantage may be a better joint decision and a better end-to-end task result even when it uses another system's best backend.

**Prebuilt quant versus prebuilt quant:** This is a concrete tournament, not a hypothetical side topic. WeightSwarm should compete against upstream prebuilt Q4/Q5/FP8/FP4 artifacts at equal quality, effective BPE, memory and runtime conditions. The initial 1.03–1.15× same-nominal-Q4 target and 1.05–1.20× equal-quality target are research objectives, not current wins. An upstream quant that performs better should remain the recommended artifact.

**MoE:** The architecture must now treat SGLang Expert Pack and APRO-MoE as direct competitive baselines. WeightSwarm's differentiating research opportunity is coordinating expert-oriented physical layout, direct I/O, pinned staging, GPU/RAM/NVMe/LAN/WAN sources, adaptive precision refinements, cross-request locality and swarm priors under one cost-aware planner.

**Speculation:** The latest public NVIDIA comparison demonstrates that methods and tree verification can differ materially by task. WeightSwarm should select per workload and compare against the strongest compatible speculative baseline, not vanilla decoding alone.

**KV and workflow:** The previous weights-only scope remains valid for the distribution protocol, but the complete inference acceleration platform should include an optional local KV/prefix bridge. PPD, PrefillShare, CoRE/APP and KVCC show distinct opportunities; each has a compatibility boundary that must be preserved.

**How much faster?** The best credible answer is field-specific: large reported multipliers exist against particular weaker baselines in speculation, MoE offload, adaptive precision and shared-prefill settings. Against already optimized specialists, the sensible initial target is often 5–30% additional improvement, with higher stretch goals for highly wasteful MoE or repetitive multi-model workloads. These targets must be validated through direct matched experiments.

The system should be considered successful not when its acceleration matrix is longest, but when it repeatedly delivers more correct useful work per second, with better latency, quality, memory use or energy, against the strongest relevant competitor—and publishes enough evidence for another team to reproduce the result.

---

# Revision 4 Addendum — Lever-First Model-Family Specialization and the WeightSwarm Engine Foundry

**Revision:** 4.0 additive continuation  
**Date:** December 20, 2026  
**Relationship to prior revisions:** This addendum extends Revision 3. It does not replace, rewrite, compress, or supersede any prior section. All material in Revision 3 remains intact.  
**New architectural thesis:** WeightSwarm first inventories the full acceleration space, then uses that inventory to design specialized model-family execution systems. The backend is the realization of the research—not the starting point that limits the research.

## Revision 4 preservation and scope statement

This revision is cumulative. The complete Revision 3 file is preserved byte-for-byte before this addendum. Sections 1–62, the prior acceleration-lever matrix, prior research notes, competitive findings, numerical ranges, qualifications, and prior conclusions remain present. The following sections add the model-family specialization direction and connect it to the existing 120-lever optimization inventory.

The purpose of this revision is not to replace the 120 acceleration levers with a backend design. It is the opposite: the 120-lever inventory remains the research foundation. The new specialized-backend architecture is designed around the opportunities, constraints, dependencies, conflicts, and synergies discovered by that earlier work.

The central sequence is:

1. Discover and classify acceleration levers across the entire system.
2. Record each lever's prerequisites, applicable model structures, hardware requirements, quality constraints, performance metric, costs, and interactions.
3. Build a model execution blueprint from the actual checkpoint architecture and tensor graph.
4. Select a model-family implementation and a checkpoint/hardware-specific ModelCore.
5. Generate or assemble specialized execution targets for prefill, decode, verification, offload, batching, and other workload states.
6. Apply the applicable acceleration levers jointly, including cross-layer and cross-system combinations that generic backends may not expose.
7. Search candidate implementations using controlled compilation, autotuning, code generation, agent-assisted optimization, and benchmark feedback.
8. Validate correctness, output quality, memory safety, compatibility, reproducibility, and performance.
9. Package validated implementations as signed, content-addressed execution capsules.
10. Let the WeightSwarm Execution Planner select the best validated engine and runtime target for the user's actual hardware, model, workload, quality target, and resource budget.
11. Collect privacy-preserving performance evidence and feed it back into future optimization campaigns.

This order is a deliberate design principle. WeightSwarm must not let the constraints of an existing general-purpose backend define which acceleration possibilities are considered. The lever inventory precedes backend specialization and remains the source of candidate opportunities.

---

## 63. Why the lever-first research sequence matters

### 63.1 The original research order is intentional

WeightSwarm did not begin by selecting an inference backend and asking which optimizations that backend exposes. The project first identified a broad acceleration space across:

- Model representation and quantization.
- Tensor and expert storage layouts.
- Model loading and materialization.
- Local and distributed data movement.
- GPU, CPU, RAM, VRAM, unified memory, and NVMe placement.
- Dense-model kernels and operator fusion.
- Attention and KV/state handling.
- MoE routing, expert prediction, and expert residency.
- Speculative decoding and verification.
- Multi-request scheduling and batching.
- Multi-model workflows and model transitions.
- Population telemetry and performance profiles.
- Cache admission, replacement, and cross-tier locality.
- Runtime orchestration and hardware-aware configuration.

The 120-lever inventory is therefore a system-level research map. It describes what might be optimized before committing to a particular implementation structure.

The family-specialization proposal follows from that map. The new question is no longer merely, "Which existing backend should WeightSwarm select?" It becomes:

> Given this model's actual computational structure, this checkpoint's representation, this hardware topology, this workload and its constraints, which subset and combination of the known acceleration levers can be realized most effectively—and what specialized execution engine should implement them?

### 63.2 Backend-first design can hide opportunities

A backend-first design usually inherits decisions already embedded in its abstractions:

- Fixed layer boundaries.
- Shared generic operator implementations.
- Predefined attention or MoE interfaces.
- Fixed memory ownership and lifetime rules.
- Generic scheduler decisions.
- A limited set of supported quantization layouts.
- A fixed model-loading pathway.
- A constrained set of kernel fusion boundaries.
- A fixed relationship between prefill, decode, draft, and verification.

These abstractions are valuable for compatibility and maintainability. They can also prevent optimizations that cross those boundaries.

A specialization system should preserve the stable interfaces needed by the overall platform while allowing its inner model execution graph to be restructured for the particular model and deployment.

### 63.3 The lever inventory is not a feature checklist

The 120 levers must not be interpreted as 120 independent runtime switches. Each lever should be represented as an optimization capability with:

- Applicability conditions.
- Required architecture features.
- Required runtime signals.
- Required artifacts.
- Required hardware features.
- Memory and compute costs.
- Expected benefit metric.
- Quality and correctness constraints.
- Warm-up and compilation costs.
- Interaction with other levers.
- Conflicts and exclusions.
- Measurement evidence and confidence.
- A fallback when unavailable or unprofitable.

Some levers are mutually reinforcing; others compete for the same memory, compute, bandwidth, register file, cache capacity, or latency budget. The planner must reason about combinations rather than sum their individual headline gains.

### 63.4 New principle: discover broadly, specialize selectively

The research process should remain comprehensive. The implementation process should be selective.

Every relevant optimization is eligible for investigation. Only optimizations that are applicable, measurable, maintainable, and worthwhile for a defined model/hardware/workload region should enter a production execution capsule.

This preserves the ambition of the complete research inventory without creating an unmaintainable requirement to implement all 120 levers for every model.

---

## 64. New architectural pillar: WeightSwarm Specialized Engine Foundry

### 64.1 Name and role

Introduce the **WeightSwarm Specialized Engine Foundry (WSEF)** as the offline system that constructs, optimizes, validates, and publishes specialized execution implementations.

WSEF is not another inference server and does not replace the WeightSwarm Execution Planner (WSEP). WSEF builds candidates and verified artifacts. WSEP chooses among those artifacts at runtime.

WSEF owns:

- Model architecture analysis.
- Model Execution Blueprint generation.
- Family and ModelCore creation.
- Kernel and graph candidate generation.
- Quantization/packing co-design.
- Workload-specific target construction.
- Hardware-specific autotuning.
- Agent-assisted optimization campaigns.
- Correctness and quality verification.
- Performance tournaments and Pareto selection.
- Execution capsule construction and signing.
- Optimization history and regression tracking.

### 64.2 The full system relationship

| System | Responsibility | When it operates |
|---|---|---|
| WeightSwarm Network | Distributes model weights, variants, adapters, expert packs, drafts, and execution assets | Continuous, background and on demand |
| WeightSwarm Storage | Content addressing, chunking, fragments, caches, replication, repair, and data integrity | Continuous |
| WeightSwarm Inference | Runtime-side inference acceleration and orchestration | Runtime |
| WeightSwarm Execution Planner (WSEP) | Chooses execution capsule, ModelCore, target, configuration, and live policy | Load time and runtime |
| Quantization Tournament | Generates and compares quality-valid model representations | Offline / background |
| Expert Execution Engine | Coordinates expert prediction, residency, precision, staging, and execution | Offline and runtime |
| Speculative Portfolio | Discovers and selects compatible draft/proposal/verification strategies | Offline and runtime |
| Workflow and Context Engine | Coordinates model sets, adapters, shared context, KV/prefix reuse, and transitions | Runtime |
| WeightSwarm Specialized Engine Foundry (WSEF) | Creates specialized model-family and model-core implementations | Offline / scheduled optimization |
| Performance Intelligence | Stores and analyzes benchmark profiles and population measurements | Continuous, privacy-controlled |
| Execution Capsule Registry | Stores signed, versioned, content-addressed specialized implementations | Distribution and lookup |

### 64.3 The foundational principle

**The Foundry builds; the Registry distributes; Performance Intelligence measures; the Planner selects; the runtime executes.**

No one component should absorb all responsibilities.

---

## 65. The specialization hierarchy: Family → ModelCore → Target → Ops

### 65.1 Why this hierarchy is appropriate

A useful external precedent is NVIDIA TensorRT-LLM Modeling V2. Its December 2026 design separates model-specific modeling code from a shared serving runtime and describes the hierarchy **Family → ModelCore → Target**. It routes a checkpoint, GPU, parallel layout, and arguments to a ModelCore at load time, then routes runtime steps such as prefill or decode to a Target. It deliberately allows each ModelCore to own its weight representation, forward path, and specialized kernels, while retaining common serving infrastructure. See Research Reference S34.

WeightSwarm should adopt the architectural lesson, not blindly copy a particular implementation.

### 65.2 Family

A **Family** represents a computational architecture or a closely related set of architectures that can share a coherent execution blueprint and optimization knowledge.

A family owns:

- Architecture recognition and routing rules.
- Reusable architectural semantics.
- Known operator patterns.
- Model-specific graph transformations.
- Family-level weight semantics.
- Family-level reference tests.
- Shared optimization knowledge where it genuinely applies.
- ModelCore discovery and compatibility rules.

Family classification must be based on the actual computation, not only the marketing model name or publisher.

### 65.3 ModelCore

A **ModelCore** is an executable specialization for a particular combination of:

- Model family.
- Exact checkpoint or compatible checkpoint lineage.
- Weight representation and quantization.
- Hardware architecture and capability.
- Parallel topology and sharding.
- Relevant runtime and compiler capabilities.
- Deployment objective where it changes persistent layout or compiled structure.

A ModelCore owns:

- Its weight mapping, transformation, packing, and sharding.
- Derived dimensions and communication groups.
- Its specialized forward path.
- Its compatible Targets.
- Its family- or checkpoint-specific kernels.
- Its compiled artifacts and graph captures where applicable.
- Its correctness and benchmark certifications.

Factors that change the persistent weight format, packing, sharding, or model state generally belong at ModelCore selection time.

### 65.4 Target

A **Target** is a specialized execution path for a runtime step or workload mode using the ModelCore's resident or staged weights.

Targets can include:

- Prefill.
- Decode.
- Chunked prefill.
- Long-context prefill.
- Speculative draft.
- Speculative verification.
- Tree verification.
- MTP execution.
- MoE routing and expert dispatch.
- Expert prefetch and staging.
- High-throughput batched decode.
- Low-latency interactive decode.
- CPU fallback or CPU/GPU hybrid steps.
- Encoder or multimodal subgraph execution.

Runtime signals such as token count, context length, batch shape, number of active contexts, and cache occupancy can select a Target without changing the underlying ModelCore weights.

### 65.5 Ops and kernels

An **Op** is the smallest unit with a defined computation contract and reference implementation. It may wrap:

- A vendor library call.
- A hand-written kernel.
- A generated kernel.
- A fused operation.
- A multi-kernel sequence where fusion is not profitable.
- A communication primitive.
- A runtime-specialized operation.

Ops must expose supported configuration cells, architecture requirements, numerical tolerances, and validated shapes.

### 65.6 Thin contracts, unconstrained internals

The interface between Family, ModelCore, Target, and the runtime should be thin. It must define ownership, semantics, routing, and lifecycle, but it should not dictate the internal implementation of the forward pass.

Rigid base classes and mandatory layer abstractions can prevent cross-layer fusion, unusual scheduling, or family-specific execution structures. Specialization code should be allowed to express the optimal graph, while contracts preserve integration and testability.

### 65.7 Do not over-share too early

Code belongs at the smallest scope that covers all its actual users:

1. ModelCore-local implementation first.
2. Promote to Family scope when multiple ModelCores in that family genuinely share it.
3. Promote to a shared operator/catalog scope only when multiple families benefit and the semantics are truly common.

Do not force all models through a premature universal attention, MoE, or quantization abstraction. Do not copy sibling ModelCore code sideways. Promote shared fixes deliberately and validate every affected implementation.

---

## 66. Model Execution Blueprint (MEB)

### 66.1 Purpose

Introduce the **Model Execution Blueprint (MEB)**: a normalized, inspectable, machine-readable description of how a specific checkpoint computes and how its weights, state, and operators relate.

The MEB is the input to the Foundry. It is not the runtime itself and should not force the generated backend to follow a generic layer structure.

### 66.2 Blueprint inputs

The MEB builder examines:

- Model configuration and architecture identifiers.
- Checkpoint tensor names, shapes, dtypes, and layouts.
- Tokenizer and vocabulary metadata where relevant.
- Model source/config semantics.
- Attention variants and head dimensions.
- Normalization and activation operations.
- Position encoding and context mechanisms.
- Dense and routed feed-forward paths.
- Expert counts, top-k routing, shared experts, and router semantics.
- Linear/recurrent state mechanisms.
- Vision, audio, video, or other modality components.
- Draft heads, MTP components, or compatible speculative metadata.
- Existing quantization and calibration metadata.
- Hardware and compiler capabilities.
- Observed runtime traces and representative tensor shapes when available.

The builder must distinguish verified metadata from inferred properties. Unknown or unsupported semantics must block unsafe code generation rather than be guessed.

### 66.3 Blueprint contents

A blueprint should represent:

1. **Architecture graph:** operators, data dependencies, branches, loops, and state transitions.
2. **Tensor graph:** weights, activations, shapes, dtypes, quantization, layout, and aliasing.
3. **Execution phases:** load, prefill, decode, draft, verify, routing, expert dispatch, and modality-specific phases.
4. **State model:** KV tensors, recurrent state, caches, temporary buffers, and persistent buffers.
5. **Parallel structure:** tensor, pipeline, expert, attention, data, or sequence parallel dimensions.
6. **Data movement:** host/device transfers, inter-GPU collectives, disk reads, network fetches, and staging dependencies.
7. **Optimization constraints:** numerical semantics, ordering constraints, precision requirements, and unsupported transformations.
8. **Hardware hints:** alignment, matrix tile candidates, memory footprints, occupancy estimates, and supported instruction paths.
9. **Lever applicability:** which of the existing 120 levers apply, with reasons and prerequisites.
10. **Benchmark coverage:** required workload shapes and quality tests.

### 66.4 Architecture fingerprint

Create a stable architecture fingerprint from normalized structural properties, not only the model name. It can identify candidate family reuse across checkpoints that share computational structure.

The fingerprint must not imply that two models are interchangeable. It only indicates that they may share architectural analysis or optimization techniques. Weight mapping, numerical semantics, tokenizer, attention details, or routing differences can still require separate ModelCores.

### 66.5 Static analysis plus measured profiling

The Foundry should combine:

- Static architecture inspection.
- Checkpoint tensor inspection.
- Existing graph/compiler metadata.
- Runtime traces.
- Hardware microbenchmarks.
- Representative end-to-end profiling.

Static analysis suggests possible optimizations. Profiling determines which bottlenecks dominate. Neither should be treated as sufficient alone.

---

## 67. Computational family taxonomy and compositional architecture

### 67.1 Families should describe compute structure

The initial family inventory should include at least the following categories. These categories are not mutually exclusive labels; hybrid models can compose multiple architecture capabilities.

| Family / architectural class | Typical structures | Specialization opportunities |
|---|---|---|
| Dense decoder Transformer | Dense attention and MLP/FFN blocks | GEMM, attention, fusion, quantization, KV, speculation, memory scheduling |
| GQA/MQA Transformer | Grouped-query or multi-query attention | KV footprint, attention kernels, head mapping, bandwidth and cache layout |
| MLA / latent-attention Transformer | Compressed or latent KV representations and specialized attention projections | Latent-state layout, absorbed projections, cache bandwidth, attention fusion |
| Dense long-context Transformer | Full attention or long-context variants | Flash/paged attention, context tiling, chunking, KV placement, prefix reuse |
| Sliding-window / hybrid-attention Transformer | Full, sliding-window, compressed, or sparse attention across layers | Per-layer dispatch, heterogeneous cache policies and attention-specific targets |
| Sparse-attention Transformer | Block-, token-, or pattern-sparse attention | Sparse indexing, block selection, locality, dynamic sparsity and fused kernels |
| MoE Transformer | Routed experts, shared experts, router, dispatch/combination | ExpertPack, routing prediction, expert residency, adaptive precision, communication overlap |
| Hybrid MoE + sparse/MLA attention | MoE combined with nonstandard attention | Joint expert/attention scheduling and combined memory planning |
| Linear/recurrent attention | State-space, gated linear attention, DeltaNet/Mamba-like components | Recurrent-state kernels, scan/chunk execution, state cache and streaming |
| Hybrid linear/recurrent + standard attention | Different attention mechanisms at different layers | Per-layer target specialization and transitions between state forms |
| Hybrid MoE + linear/recurrent | Expert routing combined with recurrent or linear-attention blocks | Expert/state co-scheduling, per-layer memory plans and asynchronous pipelines |
| Encoder-only Transformer | Bidirectional attention, pooling, embedding heads | Throughput batching, sequence packing, fused pooling and memory reuse |
| Encoder-decoder / seq2seq | Separate encoder and decoder graphs | Encoder output caching, cross-attention, prefill/decode separation and batch coordination |
| Reranker / cross-encoder | Pairwise or listwise scoring | Candidate batching, sequence packing, fused scoring and throughput targets |
| Embedding models | Encoder or decoder-derived embedding heads | High-throughput batching, pooling, quantized GEMM and vectorization |
| Vision-language models | Vision encoder, projector/resampler, language model | Vision token processing, image/video patch layouts, multimodal cache and pipeline overlap |
| Audio/speech models | Audio encoders, codec/token components, streaming decoders | Chunked audio, low-latency streaming, codec kernels, stateful execution |
| Video / spatiotemporal models | Spatial-temporal tokenization and multimodal sequences | Frame batching, temporal cache, patch/sequence scheduling and memory movement |
| Diffusion / flow / generative image-video models | Iterative denoising or flow-matching graph, often with attention and large activation reuse | Step fusion, scheduler specialization, attention kernels, activation memory and repeated-weight reuse |
| Time-series and structured generation models | Temporal encoders, stateful or structured decoders | Sequence kernels, rolling state, batch layouts and task-specific heads |

### 67.2 Treat architecture as compositional capabilities

A single enum is insufficient. A useful classification should compose facets such as:

- Attention type: MHA, GQA, MQA, MLA, sliding-window, sparse, linear, hybrid.
- Feed-forward type: dense, gated, expert-routed, shared-expert, hybrid.
- State type: KV, latent KV, recurrent state, external memory, mixed.
- Modality: text, image, audio, video, spatial/action, mixed.
- Parallel structure: tensor, pipeline, expert, context, sequence, data.
- Draft capability: none, MTP, draft model, draft head, tree proposal, other.
- Weight layout: dense, packed low-bit, mixed precision, expert-contiguous, custom.

This representation allows a family backend to compose optimized modules without pretending all models of a broad category are identical.

### 67.3 Model families are not company families

Models from different publishers may share enough architectural structure to reuse an optimization. Models from one publisher may need completely different execution strategies. The family boundary follows semantics and compute structure, not branding.

### 67.4 Model family and checkpoint versioning

An architecture update can change tensor mapping, normalization, routing, rotary semantics, attention, or state behavior. The family registry must version structural contracts and refuse to route incompatible checkpoints to an older ModelCore.

---

## 68. Target specialization by workload phase

### 68.1 One model, multiple execution targets

A model should not be assumed to have one optimal execution graph. Its best path changes with phase, batch shape, prompt length, concurrency, memory pressure, and objective.

At minimum, consider separate Targets for:

- Model loading and weight transformation.
- Warm-up and graph capture.
- Short-prompt prefill.
- Long-prompt prefill.
- Chunked prefill.
- Decode at batch one.
- Decode at small interactive batch.
- High-concurrency decode.
- Speculative draft.
- Speculative verification.
- Tree verification.
- MTP execution.
- MoE routing.
- Expert fetch and staging.
- Expert execution.
- CPU fallback.
- GPU/CPU hybrid execution.
- Multimodal encoder stages.
- Embedding and reranking batches.

### 68.2 Load-time versus per-step decisions

A useful rule follows the weight-state boundary:

- If a decision changes weight packing, quantization, sharding, persistent state layout, communication groups, or compiled assumptions tied to the weight representation, select it when choosing the ModelCore.
- If a decision changes only how the same ModelCore weights are executed for a particular step, select a Target at runtime.

A Target can still have multiple candidate kernels or schedules, but it must obey the ModelCore's weight and state invariants.

### 68.3 Low latency versus high throughput

A low-latency ModelCore may favor:

- Fewer ranks or a different tensor-parallel layout.
- Aggressive fusion.
- Small-batch kernels.
- Fewer synchronization points.
- Persistent or specialized decode graphs.
- Different KV format where quality and compatibility permit.

A high-throughput ModelCore may favor:

- More parallel instances.
- Expert parallelism.
- Larger batch shapes.
- Attention data parallelism.
- Better KV capacity.
- More aggressive request packing.
- Different communication topology.

They may use different weight layouts and therefore need separate ModelCores rather than a single configuration flag.

### 68.4 Target validity regions

Every Target must define the region where it is expected to lead:

- Batch size and number of active sequences.
- Prompt length and decode length.
- Context length.
- Number of tokens per step.
- Concurrency and request mix.
- KV occupancy.
- Memory headroom.
- Hardware and driver range.
- Parallel topology.
- Quality and precision constraints.

Outside that region, the generic or alternate Target may be faster. Routing must be able to choose the fallback.

---

## 69. Mapping the 120 acceleration levers into specialized engines

### 69.1 The lever registry

The existing 120-lever inventory remains the master research catalogue. WSEF adds an explicit **Lever Registry** so each lever can be reasoned about by a family backend and the global planner.

Each lever record should include:

| Field | Description |
|---|---|
| Lever ID | Stable identifier linking to the existing acceleration matrix |
| Mechanism | What is changed or avoided |
| Layer | Artifact, kernel, graph, memory, network, runtime, workflow, telemetry, or orchestration |
| Applicability | Architecture and workload conditions under which it is relevant |
| Inputs | Required model metadata, router signals, runtime data, or profiles |
| Dependencies | Other levers, interfaces, hardware features, or artifacts required |
| Conflicts | Levers that compete for memory, compute, layout, or scheduling resources |
| Quality constraints | Numerical, semantic, output, or determinism constraints |
| Cost | Compilation, warm-up, memory, compute, network, energy, and maintenance overhead |
| Primary metric | TTFT, TPOT/ITL, decode throughput, prefill throughput, aggregate throughput, stalls, memory, quality, energy, or workflow completion |
| Evidence | Literature, microbenchmark, family benchmark, field measurement, or hypothesis |
| Confidence | Verified, reproduced, promising, speculative, or rejected |
| Fallback | Safe alternative if unavailable, invalid, or unprofitable |
| Owner | Family, ModelCore, Target, shared runtime, WSEF, WSEP, or network subsystem |

### 69.2 Applicability matrix

For each Model Execution Blueprint, the Foundry creates a mapping:

`ModelCore × Hardware × Workload × Lever → applicable / inapplicable / unknown`

Unknown is a valid state. It triggers analysis or testing, not automatic activation.

### 69.3 Lever interaction graph

Build a graph where:

- Nodes are levers or groups of levers.
- Positive edges indicate measured or hypothesized synergy.
- Negative edges indicate resource competition or incompatibility.
- Conditional edges indicate that an interaction depends on workload or hardware.
- Evidence metadata records whether the edge is measured or inferred.

Examples of positive interactions:

- Quant layout + matching low-bit GEMM kernel.
- Expert popularity priors + cross-layer router prediction.
- Draft-token lookahead + MoE expert prefetch.
- Direct I/O + contiguous ExpertPack layout + pinned buffers.
- Prefill/decode phase split + separate Targets and graph captures.
- Speculation + adaptive verification + task-class acceptance profiles.
- KV reuse + workflow-level context identity + model-family compatibility.
- Family-specific weight packing + multi-GPU sharding.

Examples of conflicts:

- Over-fusion + register pressure or occupancy loss.
- Large speculative trees + verification memory and compute cost.
- Excessive prefetch + cache pollution or network contention.
- More batch throughput + higher per-request latency.
- Higher weight precision + reduced KV or activation headroom.
- Multiple pinned ModelCores + memory fragmentation or eviction pressure.
- Additional parallelism + communication/synchronization overhead.

### 69.4 Specialization should expose cross-boundary combinations

The family backend must be able to combine levers that are normally owned by separate systems. The Foundry should not stop at optimizing kernels, then separately optimizing caching, then separately optimizing quantization.

It should evaluate the full path:

`representation → weight access → memory staging → operator graph → communication → scheduler → output`

A model-family backend can be faster precisely because it sees and co-optimizes this path.

### 69.5 Not every lever belongs in every backend

The same 120-lever inventory is shared as research knowledge, but the Family and ModelCore decide which subset applies. A dense Transformer will not activate expert routing. A model without a compatible draft will not use that speculative path. An architecture without a KV cache may use a different state strategy. The planner must not force irrelevant features into a backend merely to claim completeness.

---

## 70. Kernel-graph and cross-layer specialization

### 70.1 Explicit execution graph

A specialized Target should expose an execution graph whose nodes represent kernel operations, communication, staging, synchronization, and state transitions. Edges represent actual data and ordering dependencies.

This graph must be expressive enough to represent:

- Multiple kernels fused into one implementation.
- One operation split into multiple kernels when this improves parallelism or resource use.
- Asynchronous copies.
- Compute/communication overlap.
- Inter-GPU collectives.
- Conditional expert paths.
- Speculative branches and verification.
- Per-layer dispatch.
- Persistent state updates.
- Dynamic but bounded target choices.

### 70.2 Fusion is a search decision, not a rule

The Foundry should test:

- Operator fusion.
- Multi-operator fusion.
- Cross-layer fusion.
- Attention-plus-projection combinations.
- Normalization/quantization/projection combinations.
- MoE routing/dispatch/combination fusion.
- Speculative proposal/verification integration.
- Fusion with asynchronous staging where semantically safe.

It must also test the unfused alternatives. Fusion can increase register pressure, shared-memory consumption, instruction count, code size, or reduce occupancy. A larger fused kernel may be slower.

### 70.3 Fine-grained synchronization

Where data dependencies permit, begin downstream work when the required tile, expert, block, or partial result is ready rather than waiting for an entire upstream operator. This is especially relevant to:

- Attention and projection pipelines.
- MoE expert fetch and dispatch.
- Multi-GPU sharding and collectives.
- Prefill/decode boundaries.
- Overlapped H2D and compute.

All synchronization transformations must preserve semantics and satisfy race and memory-safety checks.

### 70.4 Compute/communication overlap

The engine graph must be able to coordinate:

- GPU compute with peer-to-peer GPU transfers.
- GPU compute with CPU work.
- GPU compute with NVMe reads.
- GPU compute with LAN/WAN staging.
- Expert execution with future-expert fetch.
- Draft generation with target verification preparation.
- One request's prefill with another request's decode.

Overlap only helps when the hidden operation would otherwise occupy the critical path and resources do not contend destructively.

### 70.5 Kernel candidates and hardware search

The Foundry may explore:

- Vendor libraries and tuned primitives.
- Hand-written CUDA/C++ kernels.
- Triton-style or other kernel DSLs.
- CUTLASS-like template kernels.
- ROCm/HIP implementations.
- Metal/MLX-oriented paths for Apple hardware.
- CPU SIMD and AMX-style paths.
- Compiler-generated kernels and graph transformations.

The choice is per family and hardware. The engine must not require all backends to use the same kernel language or compiler.

### 70.6 Hardware-specific tuning dimensions

Potential search dimensions include:

- Tile sizes and matrix shapes.
- Warp and thread-block allocation.
- CTA scheduling.
- Shared-memory usage and swizzling.
- Register count and occupancy.
- Vectorization and memory coalescing.
- Split-K and reduction strategies.
- Persistent kernels.
- Warp-specialized pipelines.
- Asynchronous copy mechanisms.
- Tensor-memory and matrix-instruction use where supported.
- Kernel launch count.
- Graph capture boundaries.
- Stream scheduling.
- Interconnect-aware partitioning.

The tuning search must be constrained by correctness, resource limits, and representative end-to-end benchmarks.

---

## 71. WSEF optimization factory and agent-assisted engine generation

### 71.1 Evidence and design inspiration: μSmith

The December 1, 2026 μSmith paper, *An Agentic Factory for the Fastest Specialized LLM Serving Engines*, is a direct research precedent for model/hardware/workload-specific inference engine generation. Its system represents each serving step as an explicit graph of kernels compiled from source. Coding agents can decide how kernels are implemented, which operations are fused, and how operations overlap.

The paper reports experiments across six models on NVIDIA GB300 where specialized engines exceeded the best published vLLM, SGLang, and TensorRT-LLM results along the evaluated Pareto frontier. It reports up to 16.0× throughput per GPU at equal per-user speed and up to 1.70× single-user speed. It also reports a DeepSeek-V4.1-Flash A100 deployment whose throughput per GPU reached up to 1.72× the best published vLLM result on a newer H100. These are the paper's selected configurations and comparison conditions—not universal or directly transferable WeightSwarm results. See Research Reference S35.

The essential lesson is that general-purpose modularity can leave performance on the table, and coding agents plus an explicit kernel graph can make deep specialization economically more practical.

### 71.2 Foundry pipeline

The proposed WSEF pipeline:

```text
Model/checkpoint intake
        │
        ▼
Architecture and tensor inspection
        │
        ▼
Model Execution Blueprint (MEB)
        │
        ▼
Family classification and capability decomposition
        │
        ▼
ModelCore candidate definition
        │
        ▼
Workload and hardware target matrix
        │
        ▼
Lever applicability + interaction analysis
        │
        ▼
Baseline profiling and bottleneck diagnosis
        │
        ▼
Candidate execution graph generation
        │
        ▼
Kernel / quant / layout / schedule search
        │
        ▼
Agent-assisted implementation and optimization
        │
        ▼
Correctness, quality, safety and compatibility gates
        │
        ▼
End-to-end performance tournament
        │
        ▼
Pareto selection and fallback retention
        │
        ▼
Execution capsule build, sign and publish
```

### 71.3 Agent roles

Agents may assist different engineering tasks, but their output must remain constrained by explicit contracts and benchmark gates.

| Agent role | Responsibility |
|---|---|
| Foundry coordinator | Plans campaigns, chooses targets, allocates budgets and manages candidate lineage |
| Architecture analyst | Inspects checkpoint/model semantics and builds the MEB |
| Kernel engineer | Proposes or implements operator kernels |
| Graph engineer | Explores fusion, splitting, dependency changes and overlap |
| Memory engineer | Optimizes layouts, buffers, cache policy, copies and residency |
| Quantization engineer | Generates candidate precision and packing configurations |
| Parallelism engineer | Explores tensor/expert/pipeline/context parallel layouts and collectives |
| Speculation engineer | Integrates and tunes draft, proposal, tree and verification paths |
| MoE engineer | Optimizes routing, expert prediction, dispatch, residency and precision |
| Runtime engineer | Integrates Targets with scheduler, KV manager, request lifecycle and APIs |
| Verification agent | Checks operator semantics, numerical results, memory safety and output quality |
| Benchmark controller | Runs reproducible experiments and determines whether candidate improvements are real |
| Security/release validator | Verifies provenance, build reproducibility, permissions and capsule integrity |

### 71.4 Agents must not write directly into production

The safe flow is candidate branch → static checks → unit/reference comparison → targeted numerical tests → full-model correctness → task-quality evaluation → performance evaluation → signed release. A candidate that fails a gate cannot be selected by WSEP.

### 71.5 Optimization memory and experiment lineage

Every campaign should preserve:

- Baseline source and exact revision.
- Candidate source and patch.
- Compiler and dependency versions.
- Hardware and driver identifiers.
- Benchmark inputs and seeds.
- Kernel configurations.
- Measured results and variance.
- Correctness and quality results.
- Failed hypotheses and reasons.
- Compute budget consumed.
- Candidate parent/child relationships.

This prevents rediscovery of failed ideas and makes performance claims reproducible.

### 71.6 Search-budget allocation

The Foundry should prioritize expected value, not merely novelty. Campaign priority should incorporate:

- Model popularity and network demand.
- Current gap to strongest comparable baseline.
- Expected frequency of the workload.
- Estimated bottleneck and optimization headroom.
- Number of users/hardware classes benefiting.
- Compilation and benchmark cost.
- Runtime maintenance cost.
- Expected artifact lifetime.
- Confidence in the candidate improvement.

A rare model with a huge theoretical speedup may be a lower priority than a modest improvement used by many users.

### 71.7 Avoid combinatorial explosion

A naïve cross-product of families, checkpoints, GPUs, precisions, parallel layouts, contexts, batch sizes, and objectives can create thousands of configurations. WSEF must prune this search using architecture rules, analytical cost models, representative shape sets, hardware capability checks, and measured workload distributions.

The target is not an engine for every possible combination. It is a validated set of engines that covers the valuable regions of the deployment space.

---

## 72. Specialized backend routing and runtime behavior

### 72.1 Two-level routing

Adopt two principal decisions:

**Load-time route:** Select a ModelCore using architecture, checkpoint, quantization/weight format, hardware, parallel layout, memory budget, and deployment objective.

**Per-step route:** Select a Target using phase, batch shape, token count, context length, concurrency, cache state, and runtime signals.

This avoids trying to switch a persistent weight layout during a step while allowing runtime scheduling to adapt to changing workload conditions.

### 72.2 Multi-dimensional route key

A route candidate can be indexed by:

- Architecture family and version.
- Checkpoint identity and compatibility range.
- Weight/quantization representation.
- Hardware model, compute capability, memory size and bandwidth.
- Driver, compiler and runtime compatibility.
- GPU/CPU topology and interconnect.
- Parallel layout.
- Context length and prompt distribution.
- Batch and concurrency range.
- Target service objective (low latency, throughput, long context, memory constrained, etc.).
- Draft/speculative compatibility.
- KV/state format.

Not all fields need to be hard-coded into a unique engine identity. The routing policy should decide which factors truly require a distinct ModelCore and which can be handled by a Target or runtime setting.

### 72.3 Runtime route decision

At each step, the planner should consider:

- Is this prefill, decode, draft, verify, routing, or multimodal processing?
- What is the batch and token shape?
- What is the current KV/state occupancy?
- What memory is available?
- Are expert weights resident?
- Is a fetch already in flight?
- Is the next operation compute-bound, memory-bound, communication-bound, or latency-bound?
- Which Target has a valid certification for this region?

Runtime decisions should be lightweight and bounded. The planner should not run an expensive general-purpose search on every token.

### 72.4 Fallback and graceful compatibility

If no specialized ModelCore matches, WeightSwarm should use an existing supported backend or generic path. If no specialized Target is valid for a particular step, it should dispatch to a safe fallback. Unsupported configurations must fail clearly rather than silently using an unverified kernel.

A specialized backend should only be selected when its exact compatibility and validation envelope match the deployment.

---

## 73. Family-specific acceleration opportunities

### 73.1 Dense Transformer family

Specialization priorities:

- Hardware-specific QKV and output projection layout.
- GEMM tiling and weight packing.
- Attention variant selection.
- RMSNorm/RoPE/activation fusion.
- Quantization and kernel co-design.
- Weight-only versus weight/activation quantization.
- KV cache format and page/block size.
- CUDA graph and launch overhead reduction.
- Speculative decoding integration and verification fusion.
- Prefill/decode target split.
- Batch-size-specific targets.
- Memory placement and persistent buffers.

Goal: improve resident dense inference without depending on the network. If the runtime already saturates the device, parity may be the only realistic result unless the specialized engine reduces work or improves a bottleneck.

### 73.2 GQA/MQA family

Specialization priorities:

- Grouped-query head mapping.
- KV storage and reuse.
- Attention kernel shape for query/key head counts.
- Cache layout, block size and memory coalescing.
- Query-to-KV group reuse.
- Quantized KV compatibility.
- Short versus long context targets.
- Tensor-parallel partition choices.

### 73.3 MLA / latent-attention family

Specialization priorities:

- Latent KV representation and storage.
- Projection fusion and absorbed projections.
- Latent-state bandwidth reduction.
- Attention computation over compressed states.
- Per-layer latent memory planning.
- Quantized latent storage and quality validation.
- Context-length-specific kernels and graph targets.

### 73.4 MoE family

Specialization priorities:

- Router and top-k selection.
- Expert token permutation and dispatch.
- ExpertPack physical layout.
- Contiguous expert weights and direct I/O.
- Pinned staging buffers.
- GPU expert cache and hot-set pinning.
- RAM/NVMe/LAN/WAN multi-tier placement.
- Local and population routing priors.
- Cross-layer router prediction.
- Draft-token expert lookahead.
- Cross-request expert demand aggregation.
- Expert replication and popularity-aware placement.
- Adaptive expert precision and refinement blocks.
- Fused expert GEMM and grouped GEMM.
- Expert parallelism and token communication.
- Cache admission/eviction by expected reuse and fetch cost.
- Decode and prefill-specific expert policies.

The family backend should consume the strongest known techniques from SGLang Expert Pack, APRO-MoE and related work, then test whether WeightSwarm's cross-tier coordination adds further value. It must not assume that WAN access can replace local memory bandwidth.

### 73.5 Hybrid attention / recurrent family

Specialization priorities:

- Separate kernels for different attention/state mechanisms.
- Per-layer Target dispatch.
- State layout and update fusion.
- Scan/chunk processing where appropriate.
- Attention/recurrent boundary scheduling.
- State cache management.
- Mixed execution graphs that overlap independent layer work.
- Correct state semantics across chunk and request boundaries.

A generic attention backend is insufficient for architectures that mix attention with linear/recurrent blocks.

### 73.6 Multimodal and vision-language family

Specialization priorities:

- Vision encoder and language model subgraphs.
- Image/video patch and token processing.
- Projector/resampler execution.
- Modality-specific batching.
- Encoder output caching when safe.
- Cross-modal attention.
- Pipeline overlap between modality encoders and language prefill.
- Memory planning for large image/video inputs.
- Temporal/frame chunking.

### 73.7 Audio/speech family

Specialization priorities:

- Streaming chunk size and latency.
- Audio encoder/decoder kernels.
- Codec and token pipeline.
- State management for streaming.
- CPU/GPU staging.
- Batch scheduling across audio segments.
- End-to-end real-time latency and audio quality.

### 73.8 Embedding and reranker families

Specialization priorities:

- High-throughput batching.
- Sequence length bucketing and packing.
- Fused normalization and pooling.
- Candidate pair packing for cross-encoders.
- Matrix operations and CPU/GPU selection.
- Quantized score quality.
- Cache and model residency for retrieval workflows.

### 73.9 Diffusion and other iterative generative families

If these model categories remain within WeightSwarm's asset scope, they deserve distinct execution families. Their repeated denoising/flow steps and activation patterns differ from autoregressive token generation. Candidate optimizations include step graph capture, repeated-weight residency, attention specialization, activation-memory reuse, scheduler fusion, and pipeline scheduling. Do not force autoregressive LLM targets onto these models.

---

## 74. Cross-family reuse without flattening specialization

### 74.1 Shared runtime, not shared everything

WeightSwarm should share stable infrastructure where it has a real common contract:

- Request lifecycle and API.
- Sampling and output streaming.
- Memory allocator interfaces.
- KV/state manager interfaces where semantics match.
- Scheduler and metrics infrastructure.
- Logging and tracing.
- Device discovery.
- Artifact verification and loading lifecycle.
- Benchmark harnesses.
- Security and capsule verification.

Model-specific computation should remain free to specialize.

### 74.2 Operator/catalog promotion

A kernel may begin as a ModelCore-local implementation. If another ModelCore in the same family needs it with the same semantics, it may be promoted to Family scope. If another family needs the exact same operation and contract, it may be promoted to a shared op catalog.

Promotion requires:

- Equivalent mathematical semantics.
- Equivalent supported shape/precision contract.
- Independent correctness certification.
- Performance evidence that shared use remains appropriate.
- No loss of model-specific optimization opportunity.

### 74.3 Similar shape does not mean identical semantics

Two operations with similar tensor shapes may differ in numerical semantics, masking, state updates, rounding, quantization, or ordering. Sharing by shape alone is unsafe.

### 74.4 Shared kernel catalog with certified cells

A reusable op should include:

- Callable implementation.
- Reference implementation.
- Supported shapes/configuration cells.
- Hardware architectures tested.
- Dtypes/quantization support.
- Numerical tolerances.
- Determinism requirements where applicable.
- Performance profile.
- Version and compiler identity.

A kernel change must rerun the tests of all ModelCores using the op.

---

## 75. Execution capsules: distributing validated ways to execute models

### 75.1 New asset category

WeightSwarm should extend its catalog beyond model weights to include **execution capsules**: signed, versioned, content-addressed bundles containing a validated specialized implementation and its compatibility metadata.

An execution capsule may include:

- MEB reference and architecture fingerprint.
- Family and ModelCore identity.
- Checkpoint and weight representation identity.
- Target implementations.
- Kernel binaries or source/build recipes where appropriate.
- Compiled execution graphs or graph recipes.
- Weight mapping and transformation definitions.
- Quantization/packing configuration.
- Parallel layout and topology constraints.
- Draft/speculative compatibility.
- KV/state format and constraints.
- Memory requirements.
- Required runtime/driver/compiler capabilities.
- Benchmark profiles and measured validity regions.
- Correctness/quality certification.
- Build provenance and signatures.
- Fallback identifiers.

### 75.2 Distribution and portability

The capsule registry should support different portability classes:

1. **Portable recipe:** A reproducible source/configuration package that must be compiled locally.
2. **Architecture-specific binary:** Compiled for a defined instruction set or GPU architecture.
3. **Device-family binary:** Valid for a declared set of compatible devices and runtime versions.
4. **Exact deployment capsule:** Valid only for a specific checkpoint, hardware architecture, parallel layout, and runtime envelope.

A precompiled capsule must never be assumed portable beyond its declared envelope.

### 75.3 Security

Execution capsules can contain executable code. They require stricter controls than model weights:

- Publisher and builder signatures.
- Reproducible or attestable builds where feasible.
- Content-addressed identity.
- Dependency and compiler provenance.
- Capability restrictions and sandboxing during build/test.
- Static and dynamic validation.
- No arbitrary code execution from an untrusted peer during normal inference.
- Explicit trust policy for community-submitted capsules.
- Revocation and compatibility withdrawal.
- Rollback to a known-good capsule.

Model weights and executable code must remain distinct asset classes with distinct trust policies.

### 75.4 Local compilation remains available

If no compatible capsule exists, the client can compile a validated family backend locally, use a generic backend, or request an offline Foundry campaign. Cold compilation time must be measured and surfaced rather than hidden.

### 75.5 Capsule variants and cache economy

Content addressing allows identical kernel binaries, graph recipes, or metadata to deduplicate. However, only truly identical artifacts deduplicate. Hardware-specific binaries should not be described as one universal object.

---

## 76. Quantization and specialized backend co-design

### 76.1 Quantization must be co-designed with execution

The quantization tournament from earlier revisions becomes an input to family ModelCore generation. A quantization artifact cannot be judged only by nominal bit width or file size.

The Foundry must evaluate:

- Effective bits per weight.
- Per-tensor/per-channel/per-group precision.
- Outlier representation.
- Scale/zero-point layout.
- Group size and alignment.
- Packing and unpacking cost.
- Kernel support and instruction availability.
- Memory coalescing.
- Dequantization fusion.
- Activation precision.
- Accumulator precision.
- KV/state precision.
- Output quality and task-specific regressions.
- Peak memory and cache residency.

### 76.2 Prebuilt quant versus prebuilt quant remains a primary tournament

WeightSwarm-generated Q4 must be compared against the strongest upstream Q4 artifact under controlled conditions. Do the same for Q5, Q6, FP8, FP4, NVFP4, MXFP4, and other supported formats.

Comparison modes:

1. Same nominal format and same backend.
2. Same effective bits per weight.
3. Same peak memory.
4. Equivalent output quality.
5. Best hardware-native execution for each artifact.
6. End-to-end execution with the same prompt, output, batch, and concurrency.

A WeightSwarm artifact wins only in the categories it actually improves. If an upstream artifact is faster or higher-quality at equivalent constraints, the planner must recommend it.

### 76.3 ModelCore may own a transformed weight representation

A ModelCore can map the published checkpoint into an execution-oriented layout:

- Reorder tensors.
- Fuse or pre-pack weight blocks.
- Transform quantization group organization.
- Shard for a selected topology.
- Precompute scales or auxiliary metadata.
- Build expert-contiguous blocks.
- Create hardware-specific representations.

Such transformations must preserve checkpoint provenance and be fully described in the capsule.

### 76.4 Adaptive precision is a runtime/family contract

For MoE and other selectively executed structures, adaptive precision may keep a low-precision executable base resident and acquire refinement information for selected components. The Family/ModelCore must define mathematically correct reconstruction or correction semantics. Precision refinement must not be treated as arbitrary mid-session replacement of tensors where it changes output semantics unpredictably.

### 76.5 Derived versus fetched quantization

The planner still compares:

- Already-resident published artifact.
- Published artifact available from local cache.
- Published artifact available from LAN.
- Published artifact available from WAN.
- Locally derived representation.
- Locally compiled/packed representation.

It uses measured time-to-ready, quality, compute contention, output reuse, storage cost, and source reliability. Derivation is not universally faster.

---

## 77. How family specialization amplifies existing WeightSwarm levers

This section connects the new Foundry to the existing engines and preserves their original ownership. The following are examples of family-aware application, not a reassignment of the prior lever IDs.

| Existing lever group | Family-specific realization |
|---|---|
| E1 quant-ladder resident optimizer | Each ModelCore advertises weight layouts, memory footprints, and kernels; WSEP chooses among compatible cores |
| E1b derived quantization | Foundry generates architecture-aware packed variants and calibration profiles |
| E2 speculative portfolio | Family declares compatible MTP/draft/head structures; Targets integrate draft and verification where beneficial |
| E3 expert prediction | MoE family exposes router signals and expert execution graph; priors become inputs to prediction and prefetch |
| W1 parallel materialization | ModelCore weight mapping determines fetch order, placement, shard and tensor priority |
| W2 family-delta swaps | Family-aware manifests and tensor mappings accelerate compatible checkpoint transitions |
| W3 predictive orchestration | Workflow planner prepares compatible ModelCores, Targets, adapters, graphs and weights |
| ExpertPack | Family-specific contiguous expert storage and dispatch format |
| Adaptive precision | Family-specific refinement semantics and per-expert precision plans |
| KV/prefix bridge | Attention/state family defines valid cache identity, layout, reuse and conversion semantics |
| Kernel/backend optimization | Target-specific graph and kernel candidates |
| Memory planning | ModelCore owns persistent weight/state layout; Target describes phase-specific working set |
| Multi-request scheduling | Family exposes cost profiles and batch compatibility |
| LAN/WAN cache | Family-specific asset access hints and data deadlines |
| Telemetry/performance profiles | Benchmarks indexed by ModelCore, Target, hardware, workload and capsule version |

### 77.1 Cross-layer example: hybrid MoE decode

A specialized hybrid MoE Target may:

1. Use the family-specific router implementation.
2. Consult local router history and population priors.
3. Predict likely expert use and confidence.
4. Ask ExpertPack for the required precision tier.
5. Check VRAM, RAM, NVMe and LAN residency.
6. Fetch or refine only the required blocks.
7. Stage data using direct I/O and asynchronous transfers where supported.
8. Execute experts with the best certified quantized kernel.
9. Overlap future expert preparation with current compute.
10. Feed actual routing and miss measurements back to the advisor.

The important point is that the family-specific Target can coordinate E3, ExpertPack, adaptive precision, cache policy, data movement, kernel selection and scheduling as a single execution plan.

### 77.2 Cross-layer example: resident dense decode

A specialized dense Target may:

1. Select a ModelCore whose packed weights match the hardware.
2. Use a quantization with equivalent quality and efficient native kernels.
3. Choose a compatible attention and KV format.
4. Select MTP or another draft strategy if it improves net throughput.
5. Fuse operations where the measured register/occupancy trade-off is favorable.
6. Capture stable prefill/decode graphs.
7. Use low-overhead sampling and output handling.
8. Adapt Target selection to batch and sequence shape.

This is how the family engine applies resident-model levers that do not depend on swarm data delivery.

### 77.3 Cross-layer example: multi-model agent workflow

A workflow-level optimizer may:

1. Predict the next model and adapter.
2. Select compatible specialized ModelCores.
3. Pin the resident set under an aggregate memory budget.
4. Reuse compatible context/KV state where semantics permit.
5. Prepare drafts and verification assets.
6. Fetch missing capsule or weight blocks in the background.
7. Schedule prefill and decode across models.
8. Avoid evicting assets needed by the next likely stage.
9. Measure completed successful tasks per hour, not merely individual model tokens/s.

---

## 78. Performance objectives for specialized engines

### 78.1 Keep comparisons distinct

Every result must specify whether it compares:

- Generic backend against specialized backend.
- Existing best specialized backend against WeightSwarm specialized backend.
- One user against one user.
- Aggregate throughput at equal per-user latency/SLO.
- Cold-start versus warm steady state.
- Same numerical representation versus equal quality.
- One model versus an entire multi-model workflow.

A throughput multiplier cannot be presented as a single-user decode multiplier.

### 78.2 μSmith reference point

μSmith's reported up-to-1.70× single-user speed and up-to-16× throughput per GPU at equal per-user speed demonstrate a specialization opportunity on its tested models and hardware. The 16× result is an aggregate throughput result, not a single-request token-rate result. WeightSwarm should reproduce relevant methodology on its own target families and hardware before making any comparative claim.

### 78.3 Proposed WeightSwarm objectives

These are research targets for the incremental benefit of WeightSwarm's specialized engine over a strong, matched baseline. They are not measured results or guarantees.

| Field | Initial objective | Ambitious objective | Conditions |
|---|---:|---:|---|
| Single-user decode | 1.10–1.25× | 1.50–1.70× | Specialized model/hardware path with identifiable headroom; compare same quality and output settings |
| Prefill throughput | 1.15–1.30× | ≥1.50× | Long/batched prompts and a measurable prefill bottleneck |
| Aggregate throughput | 1.20–1.50× | 2–4× | Same per-user SLO/interactivity and workload mix; high headroom or specialized execution |
| MoE expert execution | 1.20–1.40× | 1.50–2× | Matched offload baseline, memory limits, expert locality and precision quality |
| Long-context execution | 1.15–1.30× | 1.50× | Long-context architecture where attention/KV/memory are limiting |
| Quantized execution | 1.05–1.20× | 1.30× | Equivalent quality and memory, measured on the same hardware/backend comparison conditions |
| Family-specific multi-model workflows | 1.20–1.50× | 2× | Repeated context, transitions, shared residency and scheduling opportunities |

Targets must be narrowed or abandoned where the baseline is already near a hardware roofline and no work can be removed or better overlapped.

### 78.4 No multiplier stacking

Do not multiply individual literature gains or engineering targets to estimate a combined WeightSwarm result. Kernel fusion, quantization, speculation, batching, expert caching and scheduling can overlap or compete for resources. The final combined system must be benchmarked end-to-end.

### 78.5 Per-family Pareto frontiers

Maintain a Pareto frontier for every valuable family/hardware/workload region over at least:

- Single-user decode latency/throughput.
- TTFT and prefill throughput.
- Aggregate throughput at a defined SLO.
- Peak VRAM/RAM and storage footprint.
- Model quality and task success.
- Energy per token or per completed task where measurable.
- Load/transition time.

A single “fastest” artifact is not enough. WSEP should choose among Pareto-optimal capsules based on the user's profile.

---

## 79. Correctness, numerical validation, and certification

### 79.1 Operator-level references

Every specialized Op must have a reference implementation or an independently validated reference path. Inputs, shapes, layouts, dtypes, and supported hardware configurations must be explicit.

### 79.2 Certification cells

Each Op and Target should declare certified cells, such as:

- Hardware architecture.
- Compiler and driver range.
- Input shapes and sequence lengths.
- Batch and concurrency range.
- Weight and activation dtypes.
- KV/state formats.
- Parallel topology.
- Numerical tolerance.

A runtime router must not send an unsupported shape/configuration to a specialized path.

### 79.3 Validation layers

1. Static analysis and type/shape checks.
2. Operator comparison against reference.
3. Numerical tolerance and determinism tests where required.
4. Memory safety, bounds and concurrency checks.
5. Layer/subgraph comparisons.
6. Full-model output and logit comparisons.
7. Task-quality benchmark.
8. Speculative correctness and distributional behavior checks.
9. Long-running stability and resource-leak tests.
10. End-to-end serving performance tests.

### 79.4 Quality is part of the performance contract

A candidate is not faster in the relevant sense if it achieves higher token rate by silently degrading answers, changing the model, changing task difficulty, truncating outputs, or lowering quality beyond the defined tolerance.

Every quantization and approximate optimization must specify its quality envelope.

### 79.5 Runtime self-protection

If an optimization produces an unexpected numerical result, memory fault, unsupported input, or a performance regression, the runtime should be able to switch to a certified fallback and report the failure for future Foundry analysis.

---

## 80. Benchmarking and measurement methodology for the Foundry

### 80.1 Baseline hierarchy

For every specialized engine, compare against:

1. A reliable generic/reference implementation.
2. The strongest applicable current general-purpose runtime.
3. The strongest applicable existing model-specific backend.
4. The strongest applicable quantization/kernel combination.
5. The strongest applicable speculative or MoE method.
6. The best published result under a genuinely comparable hardware/workload setup, when available.

The most important comparison is the strongest directly reproducible matched baseline, not a loosely comparable headline from another paper.

### 80.2 Workload suite

Each family needs representative workloads covering:

- Short prompt / short output.
- Short prompt / long output.
- Long prompt / short output.
- Long prompt / long output.
- Low concurrency.
- High concurrency.
- Mixed request lengths.
- Interactive/streaming.
- Batch processing.
- Speculative decoding.
- Memory constrained.
- Cache cold and cache warm.
- Repeated context and new context.
- Model transitions and multi-model workflows.
- Representative task-quality tests.

### 80.3 Metrics

Capture at least:

- TTFT.
- Inter-token latency (ITL) and/or TPOT, with definitions recorded.
- End-to-end request latency.
- p50, p95 and p99.
- Prompt/prefill tokens per second.
- Decode tokens per second.
- Aggregate output tokens per second.
- Completed requests per second.
- Workload/task completion rate.
- GPU utilization and occupancy.
- Memory bandwidth and utilization where available.
- Kernel launch and synchronization overhead.
- CPU utilization and wait time.
- VRAM/RAM/NVMe usage.
- KV/state cache occupancy and hit/reuse rates.
- Expert cache hits, misses and fetch stalls.
- H2D/D2H and peer transfer volume.
- Network bytes and effective goodput.
- Energy per token/task where measurable.
- Quality/task-success metrics.

### 80.4 Test fairness

Control:

- Exact checkpoint and tokenizer hashes.
- Exact prompt and output set.
- Sampling configuration.
- Output length or stopping criteria.
- Precision and effective BPE where applicable.
- Quality threshold.
- Batch and concurrency.
- Context length.
- Warm-up and graph-capture policy.
- Hardware clocks/power mode where practical.
- Driver/compiler/runtime versions.
- Number of repetitions and confidence intervals.

### 80.5 Ablations

For every winning specialization, run ablations that isolate the contribution of:

- Model-family code.
- ModelCore weight layout.
- Target split.
- Kernel choice.
- Fusion and synchronization.
- Quantization.
- Speculation.
- Memory and cache policy.
- Expert prediction.
- Communication and overlap.
- Scheduler.
- Execution capsule precompilation.

This establishes whether a performance gain comes from specialization or from an unrelated configuration difference.

### 80.6 Reproducibility package

Publish the model, hardware, software, configuration, test set, quality results, baseline source revisions, raw measurements, confidence intervals, and benchmark scripts for every public claim.

---

## 81. Family-specific research priorities and implementation order

### 81.1 First three specialized families

The first Foundry prototypes should cover different bottleneck classes.

**A. Dense Transformer**

Purpose: establish the resident-model baseline and test quantization, kernel, attention, speculative, graph, and memory optimization without depending on WeightSwarm network delivery.

**B. DeepSeek-style sparse-attention + MoE**

Purpose: test family-specific attention, expert dispatch, ExpertPack, adaptive precision, direct I/O, routing prediction, and multi-tier residency together.

**C. Qwen-style hybrid attention + linear/recurrent blocks, including MoE variants where appropriate**

Purpose: test per-layer heterogeneity, recurrent-state management, hybrid attention, expert execution and Target routing.

The exact checkpoint must be inspected. A product line or model family name is not proof that all versions share the same execution structure.

### 81.2 Subsequent families

After the first three:

- GQA/MQA and long-context variants.
- MLA/latent attention.
- Encoder/embedding/reranker.
- Vision-language and multimodal.
- Audio/speech.
- Video/spatiotemporal generation.
- Diffusion/flow-based generative models where included in scope.

### 81.3 Implementation phases

| Phase | Work | Exit criterion |
|---|---|---|
| F0 — Blueprint | MEB schema, family taxonomy, lever applicability schema, benchmark contract | Accurately describe and validate selected checkpoints |
| F1 — Dense ModelCore | One dense family, one hardware target, prefill/decode Targets | Match strong backend and demonstrate a reproducible improvement or explain parity |
| F2 — Foundry prototype | Candidate graph/kernel generation, autotune, experiment database, validation gates | Automatically generate and validate a candidate that beats the baseline on a defined cell |
| F3 — Quant tournament integration | Generate and evaluate hardware-specific representations | Publish quality-valid quantization winner with full provenance |
| F4 — MoE ModelCore | ExpertPack and family-specific routing/dispatch | Reproduce leading offload baseline and identify a matched improvement |
| F5 — Adaptive precision | Low-precision resident bases and refinement semantics | Quality-valid improvement under fixed memory budget |
| F6 — Hybrid family | Mixed attention/state/expert Targets | Correct per-layer specialized execution with measured gains |
| F7 — Execution capsule registry | Sign, distribute, validate and load capsules | Safe deployment on a second machine with compatible hardware |
| F8 — Performance Intelligence | Cohort profiles, opt-in telemetry, benchmark aggregation | Population profiles predict held-out local results better than generic defaults |
| F9 — Multi-family expansion | Additional families and backends | Shared infrastructure remains stable while family code remains independently maintainable |

### 81.4 Avoid premature broad coverage

Do not start with dozens of families. Build a Foundry that can prove the process on a few strategically different families, then expand. The architecture must be general enough to support later families without requiring every family to use the same internal implementation.

---

## 82. Code organization and ownership model

### 82.1 Proposed repository layout

```text
weightswarm/
├── crates/
│   ├── ws-core/                 # storage, DHT, identity, reciprocity
│   ├── ws-stream/               # fetch, cache tiers, prefetch, transfer
│   ├── ws-provider/             # weight-provider contract
│   ├── ws-infer/                # runtime orchestration and WSEP
│   ├── ws-model-ir/             # MEB schema and architecture representation
│   ├── ws-lever-registry/       # 120-lever metadata and interaction graph
│   ├── ws-capsule/              # capsule schema, signing, loading, verification
│   └── ws-telemetry/            # local metrics and opt-in aggregates
├── inference/
│   ├── planner/                 # load-time and per-step routing
│   ├── quant/                   # quantization selection interfaces
│   ├── speculation/             # draft/verify portfolio interfaces
│   ├── memory/                  # residency, allocators and cache policy
│   ├── workflow/                # multi-model and context orchestration
│   ├── kv-bridge/               # optional KV/prefix subsystem
│   └── runtime-adapters/        # llama.cpp, vLLM, SGLang, TensorRT, MLX, etc.
├── families/
│   ├── dense_transformer/
│   │   ├── shared/
│   │   └── model_cores/
│   ├── moe_transformer/
│   │   ├── shared/
│   │   └── model_cores/
│   ├── mla_sparse_attention/
│   ├── hybrid_linear_attention/
│   ├── multimodal/
│   ├── audio_speech/
│   └── embedding_reranking/
├── catalog/
│   ├── ops/                     # only genuinely shared, certified ops
│   ├── kernels/
│   ├── weight_layouts/
│   └── quant_formats/
├── foundry/
│   ├── analyzer/                # MEB extraction and architecture fingerprinting
│   ├── generator/               # candidate ModelCore/Target/graph generation
│   ├── autotune/                # hardware and kernel search
│   ├── agents/                  # constrained optimization agents
│   ├── verification/            # correctness, quality, safety gates
│   ├── tournaments/             # baseline/candidate benchmark comparison
│   ├── experiment_db/           # lineage and measurements
│   └── capsule_builder/         # packaging and signing
├── registry/
│   ├── model_manifests/
│   ├── execution_capsules/
│   └── benchmark_profiles/
└── sim/
    ├── workload_sim/            # queue, batch and workflow simulation
    └── cost_models/             # compute/memory/network cost estimates
```

This is a conceptual layout, not a mandate to create every directory immediately. Crate and language boundaries should follow performance and ownership needs.

### 82.2 Ownership scopes

| Scope | Owns | Change validation |
|---|---|---|
| ModelCore | Checkpoint/weight/hardware/topology-specific execution | ModelCore certification suite |
| Family | Shared architecture semantics and family-level tools | All ModelCores depending on the family |
| Shared op catalog | Truly reusable operator semantics and implementations | All ModelCores using the op |
| Runtime core | Scheduler, API, common state and serving lifecycle | Runtime regression suite |
| Foundry | Generation, search, validation, packaging | Foundry campaign tests and capsule certification |

### 82.3 Change isolation

An optimization for one ModelCore should not force every model through a new generic hook. Conversely, a shared fix should remain shared when it truly applies. The goal is deliberate scope, not code duplication for its own sake.

### 82.4 Retirement policy

Retire a ModelCore, Target, kernel, or capsule when it no longer leads in any valuable region, is no longer supported, or imposes unacceptable maintenance/security cost. Preserve its provenance and benchmark history, but do not keep every historical implementation active indefinitely.

---

## 83. Engineering risks and controls

| Risk | Why it matters | Control |
|---|---|---|
| Model taxonomy mistakes | Wrong family route can produce incorrect execution | Blueprint validation, exact checkpoint identification and fallback |
| Combinatorial growth | Too many ModelCores and Targets become unmaintainable | Search pruning, demand scoring, validity regions and retirement |
| Agent-generated defects | Agents can introduce incorrect math, races, memory faults or regressions | Thin contracts, reference ops, staged tests and signed releases |
| Overfitting to benchmark | Specialized engine may win one shape and lose real workloads | Workload suite, Pareto frontier and field profile validation |
| Kernel over-fusion | Register pressure and occupancy can worsen | Compare fused and unfused candidates, collect hardware counters |
| Compilation overhead | Specialized path may take too long to build/warm | Prebuilt capsules, compile cache, fallback and cold-start metrics |
| Hardware drift | Driver/compiler updates can invalidate assumptions | Compatibility envelope, certification and rollback |
| Executable capsule compromise | Malicious code is more dangerous than malicious weights | Signatures, provenance, sandboxed build, trusted publisher policies |
| Numerical divergence | Fused/reordered/low-precision paths can alter results | Reference comparison, error bounds and task-quality gates |
| Shared abstraction pressure | A generic interface can suppress breakthrough optimizations | Thin contracts and freedom inside ModelCore/Target |
| Excessive code divergence | Model-specific code can become difficult to port | Family/catalog promotion, CODEOWNERS, agent-assisted porting and retirement |
| Weak telemetry | Population profiles may not generalize | Hardware/workload segmentation, minimum cohorts and confidence estimates |
| Incorrect performance claims | Different metrics/baselines can be conflated | Benchmark provenance and explicit comparison type |

### 83.1 Do not over-generalize the runtime contract

A shared runtime is still useful for request lifecycle, API, scheduling infrastructure, KV management interfaces, and distribution. But the modeling code must be able to specialize across traditional layer boundaries. Keep the contract thin enough that it does not prevent cross-layer fusion, speculative execution inside the forward path, or unusual graph scheduling.

### 83.2 Do not create a new engine for every artifact by default

A new quantized checkpoint might reuse an existing ModelCore if its weight mapping, kernel compatibility and runtime semantics fit. A distinct ModelCore is justified when the representation or execution structure materially differs. The Foundry should decide based on actual requirements.

---

## 84. New performance intelligence for specialized backends

### 84.1 Profile key

Performance profiles should be keyed by:

`Family × ModelCore × Target × Capsule × Hardware × Runtime × Workload Cell`

A vague profile such as "this GPU runs this quant at 34 tok/s" is insufficient without the exact checkpoint, context, output, concurrency, backend, precision, and hardware conditions.

### 84.2 Profile contents

- TTFT and prefill throughput.
- TPOT/ITL and decode throughput.
- Aggregate throughput at a declared SLO.
- p50/p95/p99.
- Peak memory and memory-bandwidth indicators.
- Cache and expert hit rates.
- Fetch/staging stalls.
- Kernel and synchronization breakdown.
- Energy where available.
- Quality and task-success metrics.
- Confidence intervals and sample counts.

### 84.3 Local data dominates population priors

Population measurements provide initial estimates, but the local machine's measured performance should override them as evidence accumulates. Profiles must account for hardware revision, cooling/power mode, driver, runtime, workload and concurrency.

### 84.4 Learn the specialization frontier

The system should identify not only which artifact is fastest, but where each Target is best. For example:

- Target A leads for batch 1 and short prompts.
- Target B leads for long prefill.
- Target C leads for high concurrency.
- Target D leads when KV is near capacity.
- Target E leads when experts are oversubscribed.

WSEP routes to the appropriate region rather than picking one global winner.

---

## 85. Competitive interpretation and what the new research does—and does not—prove

### 85.1 What μSmith demonstrates

It demonstrates that agent-assisted, deeply specialized serving engines can beat published general-purpose serving results on selected models and hardware, including the stated single-user and aggregate-throughput results. It supports the feasibility of an Engine Foundry concept.

It does not prove that WeightSwarm will achieve the same results, that every model benefits equally, or that a specialized engine always beats a mature model-specific production backend.

### 85.2 What TensorRT-LLM Modeling V2 demonstrates

It independently validates the architectural decomposition of Family → ModelCore → Target, with model-specific code isolated above a shared runtime and per-step Target selection. It shows how a production inference stack can support multiple specialized implementations for the same model and different deployment objectives.

It does not make WeightSwarm's lever-first research redundant. WeightSwarm's distinctive research process is to derive which specialization capabilities matter from the broader acceleration inventory before designing the specialized execution system.

### 85.3 What NVIDIA's DeepSeek-V4 results demonstrate

NVIDIA's published DeepSeek-V4 Blackwell optimization progression reports a peak measured output throughput change from 984 to 1,618 tokens/s/GPU (+64.5%) across milestones. The source explicitly notes that the maximizing configuration changes across sweeps, so this is a system-evolution summary rather than a strict single-configuration waterfall. It demonstrates the value of model-specific and agentic-workload optimization across top-k, compression, MoE, fused operations, attention overlap and runtime refinements. It is not a direct WeightSwarm comparison.

### 85.4 What TensorRT Edge-LLM speculative comparisons demonstrate

The published Jetson AGX Thor comparison covers multiple speculative methods—MTP, EAGLE-3/4, DFlash/DFlash2, LiLiCorr, DSpark, JetSpec, Domino and tree verification—on Qwen models. On Qwen3-8B at batch 1, NVFP4, reported speedups versus vanilla NVFP4 vary by dataset: approximately 2.94–5.55× on HumanEval, 2.36–3.27× on MT-Bench, and 2.47–3.34× on SPEED-Bench in the cited table. The best method changes with the task and acceptance length. These are gains over the vanilla baseline in that benchmark, not incremental gains over the strongest speculative method.

### 85.5 What the combined findings justify

They justify building a Foundry that can:

- Represent a serving step as an explicit kernel/communication graph.
- Generate specialized implementations for a model, hardware and workload.
- Route one model to multiple ModelCores at load time.
- Route one ModelCore to different Targets at runtime.
- Apply the existing acceleration-lever inventory in combinations.
- Benchmark the complete result against matched strong baselines.
- Distribute validated specializations as execution assets.

They do not justify promising a universal multiplier or assuming that all levers compose positively.

---

## 86. Research references added in Revision 4

The following sources are added to the existing research register. The source-specific claims are intentionally scoped to the exact evaluations described.

### S34 — NVIDIA TensorRT-LLM Modeling V2

NVIDIA, *Modeling V2: Exploring a Refactor of Modeling Code for the Agent Era*. December 2026 documentation. Describes model-specific Family code, checkpoint/GPU/parallel-layout-specific ModelCores, per-step Targets such as PrefillTarget and DecodeTarget, two-level routing, thin contracts, reference ops, certification cells, and shared runtime infrastructure.  
https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog34_Modeling_V2_Exploring_a_Refactor_of_Modeling_Code_for_the_Agent_Era.html

### S35 — μSmith

Yaoyao Ding et al., *μSmith: An Agentic Factory for the Fastest Specialized LLM Serving Engines*, arXiv:2612.02898, December 1, 2026. Describes an agentic factory for model/hardware/workload-specific serving engines using explicit kernel graphs. Reports results across six models on NVIDIA GB300: up to 16× throughput per GPU at equal per-user speed and up to 1.70× single-user speed; also reports a DeepSeek-V4.1-Flash A100 result up to 1.72× the throughput per GPU of the best published vLLM result on a newer H100 in the evaluated setting.  
https://arxiv.org/abs/2612.02898

### S36 — NVIDIA DeepSeek-V4 on Blackwell model-specific and agentic workload optimizations

NVIDIA TensorRT-LLM, *DeepSeek-V4 on NVIDIA Blackwell: Model-Specific and Agentic-Workload Optimizations in TensorRT LLM*. Reports a progression from 984 to 1,618 peak output tokens/s/GPU (+64.5%) across optimization milestones, while explaining that the best configuration changes during the sweep. Discusses hybrid attention, Compressor, mHC, MoE, parallelism, cache management, attention overlap and runtime optimizations.  
https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.md

### S37 — TensorRT Edge-LLM speculative decoding method comparison

NVIDIA TensorRT Edge-LLM, *Speculative Decoding Method Comparison on Jetson AGX Thor*. Compares MTP, EAGLE-3/4, DFlash/DFlash2, LiLiCorr, DSpark, JetSpec, Domino and DDTree on specified Qwen models, Jetson AGX Thor, batch 1, NVFP4. Reports task-dependent results and acceptance/verification costs.  
https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/tech_blogs/speculative-decoding-method-comparison.html

### Research evidence qualification

A prior discussion mentioned a count of "714 optimizations" and a "57–87%" contribution for kernel/inter-kernel optimization in relation to μSmith. Those exact figures were not confirmed from the accessible primary-source abstract and source lines inspected for this revision. Do not treat either as a verified paper statistic or reuse them in performance claims without confirming the paper's full text and exact definition. The verified high-level results listed under S35 are supported by the primary abstract.

---

## 87. Revised architectural thesis and final design decision

WeightSwarm's research order is deliberate and should remain unchanged:

**First identify the full acceleration space. Then design specialized execution systems capable of exploiting that space.**

The 120-lever inventory remains the source of candidate mechanisms and their relationships. Model-family specialization is the architecture that lets the system apply those mechanisms deeply, including across boundaries that generic backends may keep separate.

The resulting architecture is:

```text
                 WEIGHTSWARM ASSET NETWORK
       weights · quants · experts · drafts · capsules
                          │
                          ▼
               PERFORMANCE INTELLIGENCE
                          │
                          ▼
                WEIGHTSWARM EXECUTION PLANNER
                          │
              ┌───────────┴────────────┐
              │                       │
              ▼                       ▼
        EXISTING BACKENDS       SPECIALIZED ENGINE FOUNDRY
      vLLM / SGLang / TRT /     MEB + lever graph + agents
      llama.cpp / MLX / etc.              │
              │                           ▼
              │                  FAMILY → MODELCORE
              │                           │
              │                           ▼
              │                         TARGETS
              │                           │
              │                           ▼
              │                    KERNEL/EXECUTION GRAPHS
              │                           │
              │                           ▼
              │                   VERIFIED EXECUTION CAPSULES
              │                           │
              └──────────────┬────────────┘
                             ▼
                     LOCAL INFERENCE RUNTIME
                             │
                             ▼
                       LOCAL HARDWARE
```

### 87.1 What this means in practice

- WeightSwarm does not need to replace every existing inference backend.
- Existing backends remain compatibility paths and competitive baselines.
- Family-specific implementations are built where measured specialization justifies them.
- ModelCore routing chooses the best persistent weight representation and deployment specialization.
- Target routing chooses the best execution graph for the current phase and workload.
- The 120 levers inform candidate generation and combination search.
- Execution capsules distribute reproducible, validated implementations.
- Network assets and local assets feed the same inference planner.
- Population telemetry informs future campaigns but never overrides local evidence.

### 87.2 The competitive objective

The goal is not one universal backend that claims to be fastest at everything. It is a system that can discover, produce, distribute and select the best validated execution approach for each meaningful model/hardware/workload region.

WeightSwarm can use another backend when it is best, specialize beyond it where there is headroom, and retire its own implementation when it no longer leads. The measure of success is correct useful work per second, at the required quality and latency, under explicit memory, energy, hardware and network constraints.

### 87.3 Final decision

**Add the WeightSwarm Specialized Engine Foundry as a major architectural pillar. Preserve the lever-first research methodology. Build model-family backends as outputs of that research, not as containers that constrain it.**

The next proof point is a Foundry prototype that takes one selected model family and hardware target, builds a Model Execution Blueprint, maps applicable existing levers, generates or assembles at least two execution candidates, validates them, and demonstrates a reproducible improvement—or a defensible parity result—against the strongest matched baseline.

That proof will establish whether WeightSwarm can turn its comprehensive acceleration research into a repeatable engine-generation capability.

---

*End of Revision 4 additive continuation. Revision 3 content preceding this point is preserved unchanged.*
