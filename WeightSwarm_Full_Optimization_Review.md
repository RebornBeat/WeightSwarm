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
