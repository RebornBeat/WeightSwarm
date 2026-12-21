# WeightSwarm — Full Development Roadmap
**Roadmap revision:** 1.0  
**Date:** December 20, 2026  
**Purpose:** A dependency-ordered implementation roadmap from the original distributed weight-streaming foundation through the complete inference optimization platform and specialized model-family Engine Foundry.

> **Core sequencing decision:** WeightSwarm begins with the thing that makes it WeightSwarm: verified, content-addressed, peer-to-peer weight distribution that can feed local inference progressively. The specialized backend and optimization architecture comes later, built on top of a working asset fabric and informed by the complete acceleration-lever research. Do not invert this order by starting with a model-specific inference runtime before the streaming substrate exists.

---

## 0. Executive direction

WeightSwarm should be built as a sequence of independently useful, testable layers:

1. **Weight asset and streaming foundation** — models are represented as verified content-addressed objects, distributed among peers, fetched from multiple sources, cached locally, and exposed to a local runtime as tensors, layers, experts, or compatible file views.
2. **Reliable local execution integration** — the streaming client feeds an existing inference runtime without changing the fundamental rule that inference computation stays on the user's machine.
3. **Operational swarm** — peer discovery, availability, replication, repair, contribution accounting, trust, privacy, and LAN/WAN coordination make the asset fabric dependable.
4. **Instrumentation and baseline truth** — measure the complete path, including transfer, cache, staging, load, TTFT, prefill, decode, quality, energy and stalls.
5. **Local inference advisor** — improve model selection, cache policy, prefetch, residency and runtime configuration even for users who never use swarm-hosted models.
6. **Acceleration engines** — quantization tournament, speculative portfolio, MoE expert execution, memory/KV/context integration, and workflow scheduling.
7. **Specialized Engine Foundry** — use the previously captured acceleration-lever inventory to generate, optimize, validate and distribute model-family/model/hardware/workload-specific execution engines.
8. **Population intelligence and continuous improvement** — aggregate privacy-preserving measurements, improve cold-start decisions, and continuously refresh execution capsules.

The roadmap is deliberately not “build all 120 levers, then integrate them.” The levers are a research and candidate space. Implement a small number of complete vertical slices, measure them, and expand only where the measured result justifies the complexity.

### 0.1 Product modes that must remain supported

- **Swarm-first:** model assets are obtained from peers and streamed into local inference.
- **Local-import:** user already has a model; WeightSwarm indexes it privately and can manage local streaming/cache behavior.
- **Pure-local:** networking is disabled; the local advisor and runtime integrations remain useful.
- **Hybrid:** local models coexist with swarm variants, drafts, adapters, expert packs and execution capsules.
- **LAN:** several trusted devices share a local asset cache while inference remains local to each device.
- **Advanced distributed asset mode:** peers contribute fragments and derived artifacts; no remote prompt or activation processing is required.

### 0.2 Non-negotiable architectural invariants

1. **Inference stays local by default.** WeightSwarm distributes and prepares artifacts; it does not silently turn into remote inference.
2. **Every object is content-addressed and verified before use.**
3. **A manifest is the authoritative description of model identity, tensor layout, object references, variants and provenance.**
4. **Streaming is a first-class interface, not merely a downloader with a progress bar.**
5. **The runtime must be able to request granular data:** tensor, layer, expert, block, adapter or other architecture-defined unit.
6. **The local cache is a tier in the same asset graph:** VRAM/unified memory, RAM, NVMe, LAN and WAN/swarm.
7. **The fastest source is selected per object and situation.** The swarm must not be forced into the hot path when local storage or a single origin is faster.
8. **No performance claim without a matched baseline, quality check and reproducible measurement.**
9. **Population telemetry is a prior, not an authority.** Local measurements override population averages.
10. **Specialized backends are generated after the acceleration space is understood.** The 120-lever research remains upstream of backend design.
11. **General-purpose backends remain valid choices.** WeightSwarm should use an existing backend when it is best.
12. **No single speed number represents the system.** TTFT, prefill, decode, aggregate throughput, switching, availability, quality, memory and energy are reported separately.

---

# Part I — Build the weight-streaming foundation

## Phase 0 — Scope, contracts and proof harness

**Goal:** Define the smallest correct end-to-end streaming system before implementing advanced optimization.

This phase is not a detour from streaming. It prevents the streaming protocol, manifest, runtime API and benchmark assumptions from diverging.

### Deliverables

- Canonical model/asset identity and manifest schema.
- Content-addressed object and chunk format.
- Fragment and reconstruction protocol.
- Weight-provider API contract.
- Local cache and tier interfaces.
- Peer transport interface.
- Runtime adapter contract.
- Threat model and integrity requirements.
- Initial end-to-end benchmark harness.
- A small reference model and deterministic test fixture.

### Design contracts

**Manifest**
- Publisher/model identity and immutable revision.
- Architecture metadata and configuration hash.
- Tensor table: name, shape, dtype, quantization, layout and offsets/references.
- Ordered object/chunk references and hashes.
- Base/delta and variant relationships.
- Tokenizer/configuration references where needed.
- License and provenance references.
- Signature and schema version.

**Object/chunk**
- Stable cryptographic content hash.
- Explicit size and encoding.
- Bounded chunk sizes; support content-defined boundaries where useful.
- Integrity checked before bytes are admitted to trusted cache or exposed to a runtime.
- Compression/encoding metadata separated from logical tensor identity.

**Weight-provider API**
- Resolve manifest and tensor metadata.
- Request a tensor, layer, expert or byte range by logical identity/hash.
- Return readiness, partial availability, cancellation and backpressure signals.
- Support synchronous compatibility and asynchronous streaming.
- Expose source, cache and transfer telemetry.
- Never return unverified bytes as usable weights.

### Initial test matrix

- One model, one local source.
- One model, multiple local sources.
- One peer unavailable mid-transfer.
- Corrupt chunk and corrupt manifest.
- Interrupted transfer and resume.
- Duplicate objects and deduplication.
- Partial tensor availability.
- Cache eviction during concurrent requests.
- Runtime cancellation and retry.
- Slow source and straggler source.

### Exit criteria

- Manifest and object identity are deterministic.
- A model can be reconstructed exactly from verified objects.
- Interrupted fetch resumes safely.
- Corruption is detected before use.
- Runtime-facing API semantics are stable enough for the first adapter.
- Benchmark can distinguish transfer time from runtime load and inference time.

---

## Phase 1 — Single-machine weight streaming and local cache

**Priority: first major implementation milestone.**  
**Goal:** Make a local model stream through WeightSwarm's own asset/cache/provider path before introducing a real peer network.

This proves the data plane and runtime boundary with controlled sources. It also lets development proceed without waiting for decentralized peer discovery.

### 1.1 Ingestion and local import

Implement:
- Scan/index a local model without copying it unnecessarily.
- Parse supported model metadata and tensor layouts.
- Register tensor-to-object mappings.
- Content-address chunks and record a manifest.
- Support a private local-only import that uploads nothing.
- Preserve original files and make indexing reversible.
- Detect already-indexed objects and deduplicate.
- Support a local canonical source and prebuilt quantized variants as distinct artifacts.

**Important:** local import must not imply that every model is immediately re-quantized or moved. Index first; transform only when an explicit plan justifies it.

### 1.2 Local object store and cache

Implement:
- NVMe/SSD object cache.
- RAM staging cache.
- Pinned and unpinned buffers.
- LRU baseline with explicit pinning.
- In-flight request coalescing.
- Concurrent reads and writes.
- Cache admission and eviction events.
- Checksums and crash-safe metadata.
- Separate hot inference fetches from background work.

Establish the initial tier model:

```text
L1  VRAM / accelerator / unified-memory resident tensors
L2  RAM and pinned staging
L3  Local NVMe / SSD cache
L4  LAN peers and WAN swarm sources
```

The hierarchy is logical, not a claim that every platform has identical tiers. The planner chooses among the tiers that exist.

### 1.3 Streaming provider

Implement:
- Tensor/layer/expert fetch interface.
- Asynchronous request queue.
- Priority lanes: inference-critical, prefetch, background replication/repair, seeding.
- Cancellation and deadline propagation.
- Partial readiness where the runtime can consume it safely.
- Double-buffered staging where appropriate.
- Backpressure when compute or destination memory cannot consume data.
- A direct local-source path that avoids unnecessary network abstractions.

### 1.4 First runtime integration

Select one existing runtime and one supported model format for the first adapter. The initial integration should prove:
- Model metadata can be resolved through the manifest.
- Runtime weight requests reach the provider.
- The provider supplies exact, verified tensors.
- Runtime can start when the required first execution units are ready, where the runtime supports progressive loading.
- The runtime can fall back to conventional file loading when progressive loading is unsupported.
- Cancellation, errors and cleanup work correctly.

Do not build multiple runtime adapters simultaneously. Establish one end-to-end contract first.

### 1.5 First streaming benchmarks

Measure:
- Cold model materialization time.
- Time to first required tensor.
- Time until runtime initialization.
- TTFT.
- Prefill throughput.
- Decode throughput.
- Local NVMe read throughput.
- Cache hit/miss rate.
- Bytes fetched but never consumed.
- Staging-copy count and bytes.
- CPU utilization and memory footprint.

Compare:
1. Native runtime loading from ordinary local files.
2. WeightSwarm local-import with cold cache.
3. WeightSwarm with warm cache.
4. WeightSwarm progressive/on-demand path.
5. WeightSwarm with prefetch disabled and enabled.

### Exit criteria

- A supported model runs correctly through the WeightSwarm provider.
- Cold and warm paths are both reliable.
- The provider adds no material steady-state overhead when all required weights are resident.
- Progressive loading is demonstrated only on a runtime/model path that genuinely supports it.
- A complete benchmark report identifies where streaming helps and where native loading remains faster.

**Milestone M1: Local Weight Streaming Demonstrator.**

---

## Phase 2 — Peer-to-peer swarm transport

**Goal:** Replace the controlled local source with real peers without changing the runtime-facing provider contract.

### 2.1 Peer discovery and coordination

Implement:
- Peer identity and authenticated sessions.
- Manifest and object availability lookup.
- DHT/gossip or other decentralized discovery mechanism.
- Peer liveness and availability expiry.
- NAT traversal strategy and relay fallback where needed.
- LAN discovery and WAN discovery as separate paths.
- Rate-limited metadata exchange.
- Protection against poisoned availability claims.

### 2.2 Multi-peer fetch

Implement:
- Parallel fragment retrieval from multiple peers.
- Peer scoring by measured RTT, sustained goodput, reliability, locality and contribution policy.
- Adaptive request width.
- Hedged requests for predicted stragglers.
- Cancellation of redundant requests after sufficient fragments arrive.
- Per-connection and global congestion control.
- Retry and source substitution.
- Request coalescing for concurrent local consumers.
- Receiver-downlink-aware scheduling.

Do not assume aggregate peer bandwidth automatically becomes aggregate client goodput. Measure source upload, receiver ingress, CPU, disk, coding overhead and path contention.

### 2.3 Erasure coding and repair

Implement:
- k-of-n fragment reconstruction.
- Adaptive redundancy classes.
- Fragment audit and integrity sampling.
- Repair when redundancy margin drops.
- Repair traffic in a lower-priority lane.
- Placement across independent peers/failure domains.
- Tombstones and immutable object identity.
- Rebuild and re-placement from verified surviving fragments.

**Security qualification:** fragment placement can avoid requiring one peer to store a complete model, but it does not guarantee confidentiality for open model weights. An adversary that collects enough fragments can reconstruct the object. Do not market erasure coding as encryption.

### 2.4 Contribution and reciprocity

Implement:
- Bytes served and consumed accounting.
- Reliability and availability history.
- Service-class policy.
- Abuse-resistant accounting and rate limits.
- Optional proof-of-storage/audit mechanisms where economically justified.
- Clear rules for new users, seeders, priority contributors and offline periods.
- Privacy-preserving accounting that does not expose prompts or private local file contents.

### 2.5 End-to-end swarm validation

Test:
- One origin versus multiple peers.
- Fast and slow peer mixtures.
- Churn during a fetch.
- Peer poisoning and corrupt fragments.
- NAT/relay conditions.
- LAN-only transfer.
- WAN-only transfer.
- Concurrent clients requesting the same object.
- Receiver bandwidth saturation.
- Peer upload saturation.
- Repair competing with inference traffic.

### Exit criteria

- Runtime API remains unchanged when the source changes from local to swarm.
- Multi-peer retrieval improves completion time in conditions where the receiver and peers have spare capacity.
- Integrity and availability survive peer churn.
- The client falls back cleanly to local/origin sources when the swarm is slower.

**Milestone M2: Verified P2P Weight Streaming.**

---

## Phase 3 — Streaming-aware runtime integration and local performance hardening

**Goal:** Make streaming useful to real inference rather than merely proving that bytes can move.

### 3.1 Runtime adapter maturity

For the first runtime:
- Stable tensor identity mapping.
- Lazy tensor access.
- Expert-level requests where supported.
- Prefetch hints.
- Cache residency hints.
- Cancellation and deadline propagation.
- Explicit distinction between “not fetched,” “fetching,” “verified,” “staged,” and “resident.”
- Correct handling of tensor alignment, packing and quantization layouts.
- Native fallback for unsupported operations.

Then add additional runtimes through the same provider contract, prioritizing the ecosystems that match the initial model and hardware targets.

### 3.2 Progressive loading policies

Support multiple policies rather than one universal mode:
- Full materialization before inference.
- Layer-wise staged loading.
- Expert-on-demand loading.
- Tensor/block streaming.
- Warm-set plus cold-tail loading.
- Background completion after inference begins.

Only expose a policy to a model/runtime when its execution semantics support it.

### 3.3 Transfer/compute overlap

Implement and measure:
- Double buffering.
- Asynchronous disk reads.
- Pinned host staging.
- H2D overlap.
- Layer pipeline overlap.
- Expert fetch overlap.
- Compute-cursor-aware prefetch.
- Cancellation of no-longer-useful prefetch.
- Separate prefill and decode scheduling.

### 3.4 Direct I/O and zero-copy exploration

Evaluate:
- io_uring and asynchronous file access.
- mmap/page-fault approaches.
- Pinned host memory.
- CUDA/ROCm/Metal-specific transfer paths.
- Registered buffers and GPU-direct options where supported.
- Buffer ownership and reference counting.

Do not claim end-to-end zero-copy unless each boundary is measured and verified. Maintain a correct portable path.

### Exit criteria

- Streaming policies are selected only where they beat native loading or expand feasible model capacity.
- No regression in correctness.
- Steady-state resident decode is not slowed by an inactive streaming subsystem.
- Transfer and compute overlap is demonstrated with traces, not inferred from configuration.

---

# Part II — Make the streaming system dependable and useful to all users

## Phase 4 — Operational asset network, catalog and lifecycle

**Goal:** Turn the demonstrator into a sustainable model-asset network.

### Deliverables

- Model catalog and search.
- Publisher identity and signed manifests.
- Model revision and provenance management.
- License metadata and policy enforcement.
- Quant, adapter, draft, expert-pack and delta relationships.
- Popularity and value-based replication tiers.
- Availability and redundancy dashboards.
- Garbage collection and demotion.
- Background repair and scrubbing.
- Seeding and contribution UX.
- Local storage budgets.
- LAN cache coordination.
- Version compatibility and migration tooling.

### Important model lifecycle

```text
Discover
  → verify publisher/provenance/license
  → ingest or register
  → identify reusable content
  → chunk and hash
  → encode/place fragments
  → publish manifest
  → serve/fetch
  → audit/repair
  → demote or retire
```

### Exit criteria

- The catalog can safely manage multiple revisions and variants.
- Model and object provenance is traceable.
- Replication and repair preserve configured availability.
- Users can understand what is stored locally and what they contribute.
- Licensing and provenance are not left as an afterthought.

**Milestone M3: Operational WeightSwarm Network.**

---

## Phase 5 — Local import, pure-local mode and unified asset graph

**Goal:** Make WeightSwarm valuable even when the user already owns every model and never uses WAN distribution.

### Implement

- Private local import without upload.
- Index existing files without unnecessary copying.
- Map local files and swarm objects into one content-addressed graph.
- Reuse exact chunks across imported models and swarm variants.
- Track local canonical packs and prebuilt quantized variants separately.
- Support optional local derivation.
- Connect local cache advisor to native runtime paths.
- Provide a networking-off mode.
- Support local-only model switching and adapter management.

### Quantization path decision

For every target representation, compare:
- Reuse existing local target variant.
- Fetch published target variant.
- Derive from local canonical source.
- Fetch canonical source then derive.
- Stream and derive incrementally where safe.

The decision uses actual bytes, source rate, conversion time, quality, hardware, cache state and runtime preparation. Do not assume local derivation is always cheaper or that WAN fetch is always faster.

### Exit criteria

- A user can import a local model without uploading it.
- Networking can be disabled without disabling local management and advice.
- Existing local files are not duplicated without reason.
- The advisor does not intercept or slow resident models unless an optimization is explicitly selected and validated.

---

# Part III — Establish performance truth and the control plane

## Phase 6 — Benchmark, observability and performance profiles

**Goal:** Make every future optimization measurable and attributable.

Instrumentation begins in Phase 0 and is expanded here into a system-wide benchmark and telemetry platform.

### 6.1 Metrics

**Distribution**
- Lookup latency.
- Source count.
- Peer RTT and sustained goodput.
- Effective aggregate goodput.
- Fetch completion time.
- Fragment reconstruction time.
- Retry and hedged-request waste.
- Integrity failures.
- Network and disk bytes.

**Memory and staging**
- VRAM/RAM/NVMe residency.
- Cache hit/miss and eviction rates.
- H2D/D2H transfer time.
- Pinned-memory pressure.
- Page faults.
- Expert miss stalls.
- Prefetch usefulness and waste.

**Inference**
- TTFT.
- Prefill tokens/s.
- TPOT/ITL.
- Decode tokens/s.
- Aggregate output tokens/s.
- p50/p95/p99 latency.
- Concurrency and queue time.
- GPU utilization and memory bandwidth.
- Kernel time and launch count.
- Energy per useful token where available.

**Quality and correctness**
- Exact correctness tests where applicable.
- Numerical error.
- Task quality and benchmark score.
- Output consistency under declared sampling conditions.
- Model-specific regression tests.

### 6.2 Benchmark rules

Every comparison records:
- Exact model/checkpoint hash.
- Tokenizer and configuration.
- Quantization and effective bits per weight.
- Hardware model and memory.
- Driver, compiler, runtime and backend versions.
- Prompt and output lengths.
- Batch/concurrency.
- Sampling settings.
- Warm/cold cache state.
- Power/thermal mode.
- Quality result.
- Confidence interval and repetitions.

Compare:
1. Strongest applicable upstream runtime.
2. Same runtime through WeightSwarm with optimization disabled.
3. WeightSwarm advisor enabled.
4. Specialized implementation where available.
5. Ablations for each optimization.

Do not compare a warm WeightSwarm cache against a cold baseline without labelling the condition.

### 6.3 Performance profile registry

Key profiles by:

`Family × ModelCore × Target × Capsule × Hardware × Runtime × Workload Cell`

Profiles include latency distributions, throughput, memory, stalls, cache behavior, quality, sample count and confidence.

Population data seeds recommendations. Local data supersedes population priors as observations accumulate.

### Exit criteria

- Every optimization can be enabled/disabled independently.
- Regressions can be attributed to a specific component.
- Results are reproducible by another machine/operator.
- Profiles distinguish workload regions instead of publishing one misleading median.

**Milestone M4: Performance Intelligence Foundation.**

---

## Phase 7 — WeightSwarm Execution Planner (WSEP)

**Goal:** Introduce the central decision system that chooses the best validated configuration for the user's actual objective and constraints.

### Planner inputs

- Model and family identity.
- Available checkpoint and quant variants.
- Hardware and topology.
- Memory budgets and current residency.
- Runtime/backend availability.
- Workload class and prompt estimate.
- Concurrency and SLO.
- Speculative companions.
- KV/context state.
- Expert popularity and local routing observations.
- Cache and source availability.
- User profile: interactive, throughput, quality-first, balanced, energy-aware or workflow.

### Planner outputs

- Artifact/quant selection.
- Backend and ModelCore selection.
- Target selection for prefill/decode or other execution stages.
- Kernel/graph configuration.
- Draft/speculative method.
- Memory and residency plan.
- Prefetch and source plan.
- Batch and scheduling policy.
- Fallback and recovery plan.

### Planner design

- Fast, deterministic runtime path.
- Cached recommendations for known cells.
- Constraint solver or search for configuration selection.
- Offline autotuning for expensive choices.
- Runtime feedback to adjust future decisions.
- Explicit uncertainty and fallback when profile evidence is weak.
- No expensive agent reasoning on each token.

### Exit criteria

- Planner can choose between existing backends and configurations.
- Planner decisions are explainable and logged.
- Planner can be disabled with negligible overhead.
- It never violates declared quality, memory, privacy or latency constraints silently.

---

# Part IV — Add acceleration engines in dependency order

## Phase 8 — Quantization Tournament and artifact co-design

**Goal:** Establish whether WeightSwarm can produce or select better prebuilt quantized artifacts, including direct prebuilt-Q4-versus-prebuilt-Q4 competitions.

### Workstreams

1. Artifact ingestion and provenance.
2. Quality evaluation and calibration datasets.
3. Effective bits-per-weight and metadata accounting.
4. Layer/tensor sensitivity analysis.
5. Mixed-precision assignment.
6. Architecture-aware quantization layouts.
7. Hardware-specific packing.
8. Kernel compatibility.
9. Conversion throughput and break-even analysis.
10. Prebuilt artifact tournament.
11. Derived artifact validation and signing.
12. Publication to the asset network.

### Tournament dimensions

- Same checkpoint.
- Same tokenizer.
- Same runtime/backend where possible.
- Same hardware.
- Same context and output workload.
- Same quality floor.
- Same memory limit.
- Same concurrency.
- Same warm/cold conditions.

Compare Q2/Q3/Q4/Q5/Q6/Q8, FP8/FP4 and supported formats where applicable, but do not compare nominal bit labels as if they imply equal effective size or quality.

### Exit criteria

- At least one model/hardware/workload cell has a reproducible quality-matched win over a strong prebuilt baseline, or a documented finding that no win exists.
- Winning artifacts include full provenance and validation.
- Planner chooses published versus derived variants based on measured break-even.

---

## Phase 9 — Speculative Decoding Portfolio

**Goal:** Accelerate fully resident models as well as streamed models.

### Workstreams

- Integrate compatible MTP, EAGLE-family, Medusa-style, DFlash/DSpark and tree-based methods where supported.
- Build draft/target compatibility registry.
- Benchmark draft model and target pairings.
- Measure acceptance length and distribution.
- Measure draft cost, verification cost, memory and end-to-end speed.
- Select methods per workload and hardware.
- Optimize tree width/depth and verification batch.
- Explore draft generation and specialized draft quantization.
- Coordinate speculative assets with model residency and streaming.

### Key rules

- A speculative pair is not automatically faster.
- Draft tokens do not reveal target MoE routing by themselves.
- Target-route prediction requires its own validated signal or target-side computation.
- Report end-to-end speed, not only acceptance length.
- Compare against the strongest compatible speculative baseline, not only vanilla decoding.

### Exit criteria

- At least one resident-model workload demonstrates an end-to-end win over the strongest matched baseline.
- Regressions are avoided through automatic method selection or fallback.
- Draft preparation does not create more memory pressure than the measured benefit justifies.

---

## Phase 10 — MoE Expert Execution Engine

**Goal:** Make expert residency, precision, prediction and delivery one coordinated system.

### Workstreams

1. Expert/tensor granularity in the provider.
2. Family-aware expert layout.
3. Shared, routed and cold expert classification.
4. VRAM/RAM/NVMe/LAN/WAN residency.
5. Direct I/O and staging.
6. Route-conditioned prefetch.
7. Batch and cross-request route aggregation.
8. Expert popularity priors.
9. Local predictor calibration.
10. Hot-expert replication.
11. Adaptive expert precision and refinement objects.
12. ExpertPack-compatible physical layouts.
13. MoE-specific scheduling and overlap.
14. Strong-baseline comparisons against leading expert-offload implementations.

### Critical constraints

- Router decisions are data-dependent; do not claim future routes are known before required hidden states exist.
- Prefetch should chase the actual compute cursor and use measured slack.
- Population popularity is a cold-start prior; local router observations dominate.
- WAN delivery is a cold tier, not a substitute for HBM.
- Quality impact of lower expert precision must be measured by expert and task.

### Exit criteria

- Demonstrate a complete oversubscribed MoE path.
- Report expert hit rates, stalls, bytes, precision and quality.
- Beat a strong matched baseline in at least one declared workload cell or document the limiting bottleneck and next experiment.

---

## Phase 11 — Memory, KV and context reuse

**Goal:** Coordinate weight memory with inference state without confusing the weights-only distribution protocol with the broader inference platform.

### Workstreams

- Weight/KV memory budgeting.
- KV cache format and quantization integration where supported.
- Prefix-cache lifecycle and eviction.
- Repeated-context detection and reuse.
- Multi-instance KV coordination where privacy and topology permit.
- Shared prefill for compatible models/task variants.
- Agent workflow context reuse.
- Cache residency and duplicate reclamation.
- KV compiler/runtime integration where useful.

### Privacy boundary

Prompts, activations and private KV state remain local by default. Do not send user context to the swarm to obtain weight-delivery benefits. Any cross-device KV feature requires explicit trust, encryption, access control and user opt-in.

### Exit criteria

- KV/context features are opt-in and architecture-compatible.
- Weight and KV memory policies coordinate without corrupting either.
- Reuse gains are measured against duplicate prefill and normal cache baselines.

---

## Phase 12 — Multi-model workflow and residency engine

**Goal:** Optimize completed workflows, not just individual model tokens.

### Workstreams

- Model-set residency planner.
- Router/planner/coder/verifier/draft/embedding model coordination.
- Adapter hot-swap.
- Family delta and fine-tune transitions.
- Predictive model preparation.
- Wake-on-workflow integrations, with user permission.
- Deadline-aware scheduling.
- Continuous batching and request prioritization.
- Keep current work productive while preparing the next model.
- Workflow-level quality and success metrics.

### Exit criteria

- Demonstrate lower end-to-end workflow completion time against a sequential cold-start baseline.
- Also compare against a well-configured warm sequential baseline.
- Report memory trade-offs and fairness under concurrent users.

---

# Part V — Specialized model-family engines

## Phase 13 — Model-family taxonomy and Model Execution Blueprint

**Goal:** Create a normalized architectural representation that lets the Foundry understand the model before generating a backend.

### Family taxonomy to support incrementally

- Dense decoder Transformer.
- GQA/MQA and other attention variants.
- MLA and latent-attention architectures.
- Dense and sparse MoE.
- Hybrid attention/MoE.
- Linear and recurrent attention/state-space architectures.
- Hybrid linear/recurrent + MoE.
- Long-context and sparse-attention variants.
- Vision-language/multimodal.
- Audio/speech.
- Embedding/reranking and encoder-style models.

Families are composable capabilities, not mutually exclusive labels.

### Model Execution Blueprint (MEB)

Capture:
- Computational graph and operator dependencies.
- Layer types and ordering.
- Tensor shapes and dtypes.
- Attention and positional encoding.
- Router/expert topology.
- State/KV semantics.
- Weight layouts and quantization.
- Parallelism opportunities.
- Supported speculative methods.
- Runtime constraints and numerical requirements.

### Exit criteria

- Blueprint correctly describes the first selected family and checkpoint.
- Unsupported operations are explicit.
- Blueprint can be compared across related checkpoints.
- Model parser output is validated against the reference runtime.

---

## Phase 14 — Model-Family Execution Foundry (WSEF)

**Goal:** Generate, assemble and optimize specialized execution implementations from the MEB and acceleration-lever inventory.

### 14.1 Architecture

```text
Acceleration-lever inventory
          │
          ▼
Lever applicability + interaction graph
          │
          ▼
Model Execution Blueprint
          │
          ▼
Family → ModelCore → Target → Ops
          │
          ▼
Candidate execution graphs and kernels
          │
          ▼
Compile / tune / validate
          │
          ▼
Benchmark tournament
          │
          ▼
Pareto-optimal execution capsules
          │
          ▼
Execution Planner
```

### 14.2 Foundry components

- Optimization coordinator.
- Family/model architecture analyzers.
- Kernel candidate generators.
- Graph and fusion optimizers.
- Memory and data-movement optimizers.
- Quantization co-design workers.
- Scheduling and parallelism optimizers.
- Verification agents.
- Benchmark controller.
- Optimization history and experiment database.

Agents produce candidates; they do not silently modify production engines. Every candidate passes reproducible correctness, quality, performance and security gates.

### 14.3 Search dimensions

- Kernel algorithm.
- Tile sizes and launch configuration.
- Warp/thread-block allocation.
- Register/shared-memory pressure.
- Memory layout and packing.
- Fusion and splitting.
- Synchronization boundaries.
- Async copy and overlap.
- Graph capture and replay.
- Parallelism and sharding.
- Prefill/decode specialization.
- Quantization and precision.
- Cache and staging.
- Speculative verification.
- Expert route and delivery integration.

The Foundry must allow an optimization to be rejected when fusion, larger tiles, or another apparently attractive change makes the complete execution slower.

### 14.4 Family → ModelCore → Target → Ops

- **Family:** architectural behavior and reusable family-level logic.
- **ModelCore:** checkpoint and weight-representation-specific implementation.
- **Target:** hardware, parallel layout and workload objective.
- **Ops:** concrete kernels, graph nodes, communication and memory operations.

One family may have multiple ModelCores; one ModelCore may have multiple Targets; a Target may contain multiple candidate Ops implementations.

### Exit criteria

- One family can be represented as an MEB.
- Foundry can assemble or generate at least two candidate implementations.
- Candidates pass correctness and quality validation.
- A benchmark tournament selects a winner or reports parity.
- The process is repeatable without manual undocumented steps.

---

## Phase 15 — Specialized family pilots

Do not attempt every family at once. Build pilots that test different kinds of computational structure.

### Pilot A — Dense Transformer

Purpose:
- Prove resident-model acceleration.
- Test quant/kernel/speculative co-design.
- Establish a high-usage baseline family.

### Pilot B — MoE / sparse MoE

Purpose:
- Prove family-aware expert execution.
- Combine expert layout, prediction, adaptive precision and tiered streaming.
- Test the strongest WeightSwarm-specific asset/runtime interaction.

### Pilot C — Hybrid attention + linear/recurrent model

Purpose:
- Test mixed operator families.
- Optimize transitions between attention and recurrent/state operations.
- Prove the taxonomy is not merely a dense-versus-MoE split.

### Later families

- MLA-specific.
- Long-context/sparse attention.
- VLM/multimodal.
- Audio/speech.
- Embedding/reranking.

### Exit criteria for each family

- MEB correctness.
- Reference-runtime parity.
- At least one validated ModelCore.
- At least two Targets where workload needs differ.
- Strong matched baseline.
- Capsule reproducibility.
- Maintenance and fallback plan.

---

## Phase 16 — Execution Capsules and distribution

**Goal:** Distribute validated ways to execute models, not only the weights.

### Capsule contents

- Exact model/checkpoint hashes.
- Family and MEB version.
- ModelCore and weight representation.
- Target and hardware compatibility.
- Compiled kernels and execution graph.
- Backend/runtime dependencies.
- Memory requirements.
- Speculative configuration.
- KV compatibility metadata.
- Benchmark conditions and results.
- Quality/correctness validation.
- Build provenance and source revision.
- Signature, version and revocation metadata.
- General-purpose fallback.

### Build and security policy

- Build in reproducible or attestable environments.
- Sign capsules and verify before loading.
- Never execute untrusted peer-provided native code merely because it is content-addressed.
- Treat kernel binaries and compiler outputs as executable supply-chain artifacts.
- Sandbox builds and validation.
- Maintain revocation and compatibility rules.
- Separate user-generated experimental capsules from trusted promoted releases.

### Exit criteria

- A capsule can be fetched, verified, loaded and executed on a compatible device.
- Incompatible capsules are rejected safely.
- A fallback backend remains available.
- Performance results can be reproduced from the capsule metadata.

---

# Part VI — Population intelligence and continuous optimization

## Phase 17 — Privacy-preserving performance intelligence

**Goal:** Turn the swarm into a measurement network without collecting private inference content.

### Collect only what is necessary

Potentially useful aggregate fields:
- Model and artifact hashes.
- Hardware/runtime class.
- Workload class and length buckets.
- Quant/backend/target identifiers.
- Latency and throughput distributions.
- Cache hit and stall statistics.
- Speculative acceptance aggregates.
- Expert popularity aggregates.
- Quality evaluation metadata where user-approved.

Do not collect prompts, completions, private KV, activations, local paths or unrelated application activity.

### Quality controls

- Minimum cohort sizes.
- Outlier and poisoning detection.
- Signed benchmark provenance.
- Confidence intervals.
- Recency decay.
- Hardware and runtime version stratification.
- Workload representativeness.
- Opt-in and clear retention policy.
- Local override of population priors.

### Exit criteria

- Aggregates demonstrably improve held-out cold-start choices.
- Poisoned or unrepresentative data does not silently dominate.
- Privacy boundaries are documented and tested.

---

## Phase 18 — Continuous optimization and engine lifecycle

**Goal:** Keep the system improving without making every user an involuntary experiment.

### Lifecycle

```text
Telemetry and regression signals
          │
          ▼
Identify high-value specialization gap
          │
          ▼
Create controlled optimization campaign
          │
          ▼
Generate candidate engine/quant/plan
          │
          ▼
Correctness + quality + security gates
          │
          ▼
Matched benchmark tournament
          │
          ▼
Promote, retain as experimental, or reject
          │
          ▼
Sign and publish capsule/profile
          │
          ▼
Planner rollout with monitoring
          │
          ▼
Rollback if regression appears
```

### Promotion policy

- No automatic promotion from a single benchmark run.
- Require matched baselines and repeated trials.
- Evaluate regressions across the target workload matrix.
- Keep a Pareto frontier: latency, throughput, quality, memory and energy.
- Promote by hardware/workload cell, not globally.
- Maintain rollback and revocation.
- Keep experimental engines opt-in until validated.

---

# Part VII — Cross-cutting engineering tracks

These tracks run throughout the phases; they are not optional final polish.

## A. Security, integrity and supply chain

- Cryptographic manifests and object hashes.
- Signed publisher and capsule identity.
- Peer authentication and abuse resistance.
- Corruption detection before use.
- Safe deserialization and parser hardening.
- Sandboxed compilation.
- Kernel binary provenance.
- Revocation and rollback.
- License/provenance enforcement.
- Resource exhaustion protection.
- Malicious peer and poisoned telemetry defenses.

## B. Reliability and operations

- Crash-safe cache metadata.
- Resume and retry.
- Peer churn handling.
- Background repair.
- Disk-full behavior.
- Cache corruption recovery.
- Runtime cancellation.
- Graceful fallback.
- Version migration.
- Observability and diagnostics.

## C. Hardware and runtime portability

Start with one well-supported hardware/runtime path, then expand deliberately:
- NVIDIA CUDA.
- AMD ROCm/HIP.
- Apple Silicon/Metal and unified memory.
- Intel and AMD CPU paths.
- Multi-GPU topologies.
- Other accelerators only when there is a supported backend and validation capacity.

Do not assume one memory strategy or kernel implementation transfers unchanged across hardware.

## D. Developer experience

- CLI for inspect/import/fetch/stream/verify/benchmark.
- Daemon/service lifecycle.
- Runtime adapter SDK.
- Manifest and capsule inspection.
- Clear logs and traces.
- Reproducible benchmark command.
- Local-only mode.
- Cache and contribution controls.
- Diagnostics for why a particular source/backend/quant was selected.

## E. Product and user experience

- Explain local versus swarm data.
- Show cache residency and model readiness.
- Expose profile choices and quality trade-offs.
- Make seeding/reciprocity understandable.
- Provide transparent bandwidth and storage budgets.
- Avoid implying that a streamed model is fully local when it is not.
- Explain when a model is slower because a required object is remote.
- Keep the default experience reliable rather than exposing every experimental lever.

---

# Part VIII — Milestones, gates and sequencing

## 1. Milestone map

| Milestone | Phases | Result |
|---|---|---|
| M0 — Contracts | 0 | Stable manifest, object, provider and benchmark contracts |
| M1 — Local streaming | 1 | Model streams through local WeightSwarm provider into one runtime |
| M2 — P2P streaming | 2–3 | Verified multi-peer streaming and compute overlap |
| M3 — Operational network | 4–5 | Catalog, lifecycle, local import, pure-local and hybrid modes |
| M4 — Performance truth | 6 | Reproducible benchmark and profile registry |
| M5 — Execution Planner | 7 | Profile-driven backend/artifact/runtime selection |
| M6 — First accelerators | 8–10 | Quant tournament, speculation and MoE engine |
| M7 — Context/workflows | 11–12 | KV/context and multi-model workflow optimization |
| M8 — Foundry prototype | 13–14 | MEB and automated specialized engine campaign |
| M9 — Family pilots | 15 | Dense, MoE and hybrid family implementations |
| M10 — Execution asset network | 16 | Signed and distributable execution capsules |
| M11 — Population intelligence | 17–18 | Cohort telemetry and continuous optimization |

## 2. Critical path

```text
Manifest + object contract
        │
        ▼
Local import + content addressing
        │
        ▼
Local cache + weight-provider API
        │
        ▼
One runtime adapter
        │
        ▼
Verified progressive/local streaming
        │
        ▼
P2P multi-source transport
        │
        ▼
Operational swarm + repair + reciprocity
        │
        ▼
Benchmark/profile foundation
        │
        ▼
Execution Planner
        │
        ├── Quantization Tournament
        ├── Speculative Portfolio
        ├── MoE Expert Engine
        ├── KV/context engine
        └── Workflow/residency engine
                    │
                    ▼
           Model Execution Blueprint
                    │
                    ▼
             Engine Foundry
                    │
                    ▼
           Specialized family pilots
                    │
                    ▼
           Signed execution capsules
                    │
                    ▼
        Population intelligence loop
```

## 3. Parallel work that is safe

Some work can proceed in parallel without reversing the critical path:

- Benchmark harness can be built alongside Phase 0/1.
- Security threat model and manifest signing can proceed alongside object-store work.
- Runtime adapter research can happen while the provider contract is stabilized.
- Model-family taxonomy and MEB design can be researched while streaming is implemented, but do not make the Foundry the first product milestone.
- Quantization and speculative research can maintain experiment notebooks and baseline data before their production engines are integrated.
- LAN discovery can be developed alongside WAN peer discovery after the transport contract is stable.

## 4. What must not be built first

Avoid these premature projects:

- A brand-new universal inference runtime before weight streaming works.
- Many family-specific backends before the MEB and shared contracts exist.
- A large agentic Foundry before benchmark automation and deterministic builds exist.
- Population telemetry before privacy, metric definitions and provenance are defined.
- A sophisticated optimizer before there are measured options to choose between.
- Every runtime adapter at once.
- Every hardware backend at once.
- Every one of the 120 levers as an independent production feature.
- WAN expert streaming before local expert streaming and cache behavior are validated.

---

# Part IX — First implementation backlog

The following is the recommended first engineering sequence. It is intentionally concrete and should be converted into issues only after repository structure and current implementation status are inspected.

## Sprint group A — Contracts and local object path

1. Define manifest schema and versioning.
2. Define logical tensor identity and physical object mapping.
3. Define chunk hashing and object store.
4. Implement local model scanner/import.
5. Implement manifest validation.
6. Implement local object cache.
7. Implement crash-safe cache index.
8. Add corruption and interrupted-transfer tests.
9. Define asynchronous weight-provider API.
10. Add trace events to every provider operation.

**Done when:** one model is represented as a manifest and fetched from local objects through the provider.

## Sprint group B — First runtime vertical slice

1. Select one runtime and supported model format.
2. Implement adapter metadata resolution.
3. Implement tensor requests through provider.
4. Add staging and buffer lifetime handling.
5. Add cancellation and retry.
6. Add resident and nonresident state.
7. Add native fallback.
8. Run correctness tests against native loading.
9. Benchmark cold, warm and resident paths.
10. Document unsupported progressive-loading cases.

**Done when:** inference succeeds through the provider and the resident fast path does not materially regress.

## Sprint group C — P2P data plane

1. Define peer identity/session.
2. Implement object availability protocol.
3. Implement one-to-one peer fetch.
4. Add parallel multi-peer fetch.
5. Add peer scoring and adaptive concurrency.
6. Add erasure-coded fragment reconstruction.
7. Add straggler hedging and cancellation.
8. Add peer churn/retry tests.
9. Add LAN discovery and local fast path.
10. Benchmark against single origin and local cache.

**Done when:** a cold model object can be reconstructed from multiple peers, verified and supplied to the same runtime adapter.

## Sprint group D — Operational readiness

1. Manifest publisher/provenance workflow.
2. Catalog and version management.
3. Replication and redundancy policy.
4. Repair/scrubbing.
5. Reciprocity/accounting.
6. Storage budget and eviction policy.
7. Local import and pure-local mode.
8. Diagnostics and CLI.
9. Failure recovery and upgrade tests.
10. Security review.

**Done when:** the network can operate continuously without compromising object integrity or local execution reliability.

## Sprint group E — Optimization control plane

1. Finalize benchmark metric definitions.
2. Add profile registry.
3. Add hardware/runtime fingerprint.
4. Add objective profiles.
5. Add configuration candidate schema.
6. Add planner scoring and constraints.
7. Add recommendation explanations.
8. Add local calibration.
9. Add rollback/fallback.
10. Prove planner overhead is negligible.

**Done when:** planner chooses between at least two measured configurations and improves a declared objective in a reproducible workload cell.

## Sprint group F — First acceleration engines

1. Quantization artifact tournament.
2. Speculative pair compatibility and benchmark registry.
3. MoE expert residency and prefetch baseline.
4. KV/context integration evaluation.
5. Multi-model workflow scheduler.
6. Joint configuration experiments.
7. Ablations and regression gates.
8. Promote only measured winners.

**Done when:** at least one engine provides a reproducible competitive improvement and the system knows when not to use it.

## Sprint group G — Foundry prototype

1. Define family taxonomy.
2. Implement MEB schema.
3. Build one family parser.
4. Map the acceleration-lever inventory to MEB capabilities.
5. Build lever applicability/interaction graph.
6. Generate or assemble two candidate execution graphs.
7. Compile and benchmark candidates.
8. Validate correctness and quality.
9. Store optimization history.
10. Package winning candidate as an execution capsule.

**Done when:** a family-specific engine campaign can be reproduced from model identity and hardware target without relying on undocumented manual changes.

---

# Part X — Performance goals and evidence gates

These are **research objectives**, not promised results.

| Area | Initial target to investigate | Stretch target | Required proof |
|---|---:|---:|---|
| Local model streaming | No correctness loss; lower cold-start or feasible capacity | Start useful execution before full materialization | Native-load matched test |
| Multi-peer materialization | 1.5–5× over single origin where origin is bottlenecked | Higher when source aggregate and receiver capacity permit | Same receiver/link, source and object |
| Resident dense inference | 5–10% over strong baseline in selected cells | 1.5× in unusually favorable specialized cells | Same quality/hardware/workload |
| Quant artifact competition | 3–15% over same-quality prebuilt alternative | Larger where upstream artifact is poorly matched | Quality-matched tournament |
| Speculative decode | Positive end-to-end gain in selected cells | 1.5–1.7× in favorable cases | Strong speculative baseline |
| MoE expert execution | 10–30% over strong matched baseline in selected cells | 1.5–2× in high-stall regimes | Matched expert-offload baseline |
| Multi-model workflow | 10–30% shorter completion time | 2× where cold switching dominates | Warm and cold workflow baselines |
| Family specialization | 5–20% over general backend in selected cells | Higher where general path has major structural overhead | Same runtime/hardware constraints |
| Aggregate throughput | 10–30% over strong baseline in selected cells | 2–4× in workloads with large coordination waste | Same per-user SLO and quality |

These ranges must not be multiplied together. They may overlap, compete for memory or bandwidth, or fail to compose. A combined end-to-end measurement is authoritative.

### Performance gates

A candidate must pass:
1. Correctness.
2. Quality/fidelity.
3. Memory and stability.
4. Latency/throughput objective.
5. Regression matrix.
6. Reproducibility.
7. Security and provenance.
8. Rollback readiness.

---

# Part XI — Risks and mitigation

| Risk | Why it matters | Mitigation |
|---|---|---|
| Streaming overhead exceeds benefit | Native local loading may be faster | Keep native fast path; select streaming only when useful |
| Network source variability | WAN may be slower than local NVMe | Source selection and fallback |
| Provider/runtime mismatch | Not every runtime supports granular loading | Adapter capability negotiation and fallback |
| Excessive backend count | Family/model/hardware/workload combinations explode | Prioritize by measured headroom and demand |
| Numerical regressions | Fused and low-precision paths can change outputs | Quality gates and reference comparisons |
| Foundry-generated unsafe code | Native kernels are executable artifacts | Sandboxed build, signing, provenance, review |
| Optimization overfit | One benchmark may not represent real usage | Workload matrix and held-out evaluation |
| Telemetry poisoning | Bad priors can hurt execution | Cohort controls, robust aggregation, local override |
| Cache pollution | Prefetch can evict useful objects | Admission policy, utility tracking, cancellation |
| Memory contention | More resident assets reduce KV/working memory | Joint memory planner |
| Complexity outruns value | Many features create integration burden | Vertical slices and exit criteria |
| Licensing/provenance failure | Model artifacts have differing terms | Manifest provenance and policy checks |
| False speed claims | Different baselines produce misleading multipliers | Exact comparison scope and independent reproduction |

---

# Part XII — Final implementation philosophy

## 1. Streaming is the foundation, not a temporary phase

WeightSwarm's first defining capability is that a local inference runtime can consume verified weights whose source is a distributed network, without requiring a conventional full-model download first.

That capability must be real, reliable and demonstrable before the project shifts its primary engineering effort to specialized backends.

## 2. The runtime remains local

The swarm supplies assets. The user's hardware performs inference. This keeps the architecture distinct from distributed inference systems that split token generation across remote machines.

## 3. Local users are first-class

A user with a full local model must still benefit from runtime selection, speculation, kernel optimization, quantization, memory planning and specialized backends. Weight streaming is not the only value proposition; it is the foundation that connects the network to the execution layer.

## 4. The 120 acceleration levers remain upstream

The levers were identified before the specialized backend architecture for a reason. Preserve that research order:

**Acceleration space → applicability and interaction model → family blueprint → specialized engine → validation → capsule → planner selection.**

Do not let the structure of an existing backend define which optimizations WeightSwarm is allowed to investigate.

## 5. Specialization is earned

A family-specific engine exists because it wins or enables a capability, not because every family must have a custom backend. The general runtime is a valid fallback and may remain the winner.

## 6. The planner selects; the Foundry discovers

The Foundry performs expensive offline search and produces validated candidates. The Execution Planner selects among those candidates quickly at runtime. Do not put agentic code generation or expensive search in the token-generation hot path.

## 7. Every claimed advantage has a declared domain

WeightSwarm may lead in:
- Model availability and streaming.
- Cold-start and transition time.
- Quant artifact quality-speed trade-offs.
- MoE expert execution.
- Speculative decoding selection.
- Multi-model workflows.
- Specialized family execution.

It need not win every category with the same mechanism. It must publish exact workload and baseline conditions.

---

# Final roadmap decision

**Build the weight-streaming foundation first.**

The first proof is not a specialized DeepSeek or Qwen backend. It is a model represented by a verified manifest, with content-addressed chunks, fetched through the WeightSwarm provider and consumed by a local inference runtime. First prove it from local storage; then prove it from multiple peers. Once the data plane is dependable, extend it into the operational swarm and local-import modes.

Then establish performance truth and build the Execution Planner. Only after there are stable contracts, measured baselines and a working asset fabric should the project promote the quantization, speculative, MoE, KV and workflow engines into integrated systems.

Finally, use the full acceleration-lever inventory to drive the Model Execution Blueprint and Specialized Engine Foundry. The Foundry should create family-specific ModelCores and workload/hardware Targets, validate them against strong competitors, and distribute the winners as signed execution capsules.

**The intended progression is therefore:**

`Verified Weight Objects → Local Streaming → P2P Streaming → Operational Swarm → Runtime Integration → Performance Intelligence → Execution Planner → Acceleration Engines → Model-Family Foundry → Specialized Backends → Execution Capsules → Population-Driven Continuous Optimization`

This preserves the original reason WeightSwarm exists while giving the later inference research a solid foundation to build on.
