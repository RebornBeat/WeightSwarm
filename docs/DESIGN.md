# WeightSwarm — Full Technical Documentation

**Live, decentralized P2P network for high-value open model weights, streamed directly into local inference engines**

**Formerly: Open Model Swarm (OMS) — renamed in v2.0 (see [Section 14](#14-naming-review-and-final-decision))**

| | |
|---|---|
| **Version** | 2.2 — Finalized Design |
| **Date** | December 2026 |
| **Status** | Private conceptual design; architecture complete and finalized |
| **Implementation language** | Rust, with an optional Rattle experimental track (see [Section 13](#13-implementation-language-decision-rust-vs-rattle)) |
| **Companion document** | *WeightSwarm Inference Layer — Technical Design v1.1* — lives at `inference/DESIGN.md` in the repository; specifies the runtime-side component that converts swarm assets into speed on every user tier — including users who import locally-held models without adopting swarm distribution (see [Section 6.9](#6-ultra-fast-feeding-for-high-performance-local-inference), [Section 15.6](#15-performance-and-operational-characteristics)) |
| **Deliverable of this document** | The complete, self-contained technical record of the entire system: everything from v1.0, the final review, the two absorption layers, the language decision, the naming decision, the v2.1 speedup analysis across user tiers, and the v2.2 final full-possibility review (local-model import, prefill-chasing prefetch, derived quantization, E3 research grounding) — nothing omitted |

---

**Current state, in one page: [STATUS.md](STATUS.md).**

## 0. Document Status and Change Log

This document is the single source of truth for the project. It supersedes the v1.0 draft ("Open Model Swarm — Live, decentralized P2P network for high-value open models") in full. Every requirement, principle, section, and open item from all prior iterations in this design conversation is captured here; the completeness audit in [Section 17](#17-completeness-audit-final-review-matrix) maps each of them to the section that now carries it.

### 0.1 Version history

| Version | Date | Change |
|---|---|---|
| 1.0 | December 2026 | Original finalized design: vision, scope, compression stack, storage architecture, streaming + direct inference layer, reciprocity, bootstrap, client design, performance characteristics, security notes, summary |
| 1.0 addendum | December 2026 | Clarified scope: only the *weights* are decentralized; inference stays fully local. Added the ultra-fast feeding engineering layer. Added the related-work landscape ("what exists, what does not") and confirmation that no equivalent end-to-end system has shipped |
| 2.0 | December 2026 | Final review and consolidation. New in v2.0: (1) **Absorption Layer I** — analysis of local SSD/NVMe weight streaming and the techniques WeightSwarm absorbs from it ([Section 7](#7-absorption-layer-i-local-ssd-and-nvme-weight-streaming)); (2) **Absorption Layer II** — analysis of cluster/datacenter P2P weight transfer and the techniques absorbed ([Section 8](#8-absorption-layer-ii-cluster-and-datacenter-p2p-weight-transfer)); (3) the **interop doctrine** — what WeightSwarm replaces, what it feeds, what it absorbs ([Section 9](#9-interop-doctrine-replaces-feeds-absorbs)); (4) the **implementation language decision — Rust vs. Rattle**, including web-verified facts about Anthropic's Rattle release ([Section 13](#13-implementation-language-decision-rust-vs-rattle)); (5) the **naming review and final decision** — ModelSwarm is a real existing project, so the system is renamed WeightSwarm ([Section 14](#14-naming-review-and-final-decision)); (6) quantitative **feasibility arithmetic** and target metrics ([Section 15](#15-performance-and-operational-characteristics)); (7) an expanded **threat model** ([Section 16](#16-security-integrity-and-legal-notes)); (8) the **completeness audit matrix** answering "have we captured everything / have we taken all into account" ([Section 17](#17-completeness-audit-final-review-matrix)); (9) the **implementation roadmap** for the remaining engineering layer ([Section 18](#18-implementation-roadmap)); (10) gaps found during final review and closed in this document: NAT traversal and transport, curation governance, manifest signing, versioning and garbage collection, fragment repair and scrubbing, privacy of fetch patterns, and success metrics |
| 2.1 | December 2026 | Final follow-up on the speedup question: *can the design feed inference in a way that speeds up all user types, not just the catalog?* New: **Section 6.9** — the swarm as a measurement network (the speedup externality: anonymized expert-popularity, speculative-acceptance, and config-performance aggregates); **Section 15.6** — speedup analysis by user tier, mechanism-labeled and honest; refined hard-limits statement ([Section 15.4](#15-performance-and-operational-characteristics)); speculative-pair target added ([Section 15.5](#15-performance-and-operational-characteristics)); inference-layer component added to the client architecture ([Section 12.1](#12-client-design)); audit rows ([Section 17](#17-completeness-audit-final-review-matrix)); summary bullet ([Section 19](#19-summary-of-the-complete-system)); and the companion **WeightSwarm Inference Layer design** (`inference/DESIGN.md` in-repo), specifying the three speedup engines — E1 quant-ladder resident-config optimizer, E2 speculative-decoding auto-pairs, E3 MoE expert prefetch on swarm popularity priors — plus session orchestration, tier playbooks, telemetry/privacy, the C ABI, and the repo layout |
| **2.2 (this document)** | December 2026 | Final full-possibility review (*"capture everything unique; break down local models too; check for breakthroughs"*). New: (1) **Section 5.5 — local-model import for inference-only users**: locally-held models enter the same content-addressed machinery without uploading, gain advisor-driven supervised streaming and derived variants, take swarm complements (pairs, priors, sibling deltas) each opt-in, and earn **seeding credit** because imported chunks dedupe exactly against swarm fragments; pure-local mode retained; (2) **prefill-chasing prefetch** mechanics in [Section 6.3](#6-ultra-fast-feeding-for-high-performance-local-inference) — prefill is compute-heavy per token so the streaming tier keeps up better during prefill than decode, and the prefetcher chases the prefill cursor (generate-ahead batching hides residual decode misses); (3) **derived quantization** noted in [Section 3](#3-compression-and-data-reduction-stack) layer 4 and specified as E1b in the companion; (4) the **MoE offloading/prefetch research canon** (ProMoE — average 2.20× prefill / 2.07× decode vs existing offloading, Pre-gated MoE, AdapMoE, PowerInfer-2, mixtral-offloading, and the 2026 line APEX/DoMoE/Fate/MoE-Beyond) added to [Appendix D](#appendix-d-sources-and-references), grounding E3; (5) audit rows ([Section 17](#17-completeness-audit-final-review-matrix)), summary bullet ([Section 19](#19-summary-of-the-complete-system)), tier-table row ([Section 15.6](#15-performance-and-operational-characteristics)); companion inference design updated to v1.1 with the exhaustive **acceleration-lever matrix** (its Appendix A) and research grounding (its Appendix B) |

### 0.2 How to read this document

- [Sections 1–6](#1-vision-and-goals) are the finalized system design (carried from v1.0 with hardening).
- [Sections 7–9](#7-absorption-layer-i-local-ssd-and-nvme-weight-streaming) are the v2.0 absorption analysis: how WeightSwarm takes the best techniques from local NVMe streaming tools and datacenter-scale weight loaders directly into itself, and why it replaces those systems rather than interoperating with them.
- [Sections 10–12](#10-participation-reciprocity-and-access-control) cover economics, launch, and the client.
- [Sections 13–14](#13-implementation-language-decision-rust-vs-rattle) are the two decisions requested in the final review: Rust vs. Rattle, and the project name.
- [Sections 15–19](#15-performance-and-operational-characteristics) are performance, security, the completeness audit, the roadmap, and the summary.
- Appendices A–D: related-work landscape with verification status, glossary, open engineering questions, and sources.

### Table of contents

- [0. Document Status and Change Log](#0-document-status-and-change-log)
- [1. Vision and Goals](#1-vision-and-goals)
- [2. Scope Definition (Models Worth Having)](#2-scope-definition-models-worth-having)
- [3. Compression and Data Reduction Stack](#3-compression-and-data-reduction-stack)
- [4. Core Storage Architecture](#4-core-storage-architecture)
- [5. Live Streaming and Direct Inference Layer](#5-live-streaming-and-direct-inference-layer)
- [6. Ultra-Fast Feeding for High-Performance Local Inference](#6-ultra-fast-feeding-for-high-performance-local-inference)
- [7. Absorption Layer I (Local SSD and NVMe Weight Streaming)](#7-absorption-layer-i-local-ssd-and-nvme-weight-streaming)
- [8. Absorption Layer II (Cluster and Datacenter P2P Weight Transfer)](#8-absorption-layer-ii-cluster-and-datacenter-p2p-weight-transfer)
- [9. Interop Doctrine (Replaces, Feeds, Absorbs)](#9-interop-doctrine-replaces-feeds-absorbs)
- [10. Participation, Reciprocity, and Access Control](#10-participation-reciprocity-and-access-control)
- [11. Bootstrap and Launch](#11-bootstrap-and-launch)
- [12. Client Design](#12-client-design)
- [13. Implementation Language Decision (Rust vs Rattle)](#13-implementation-language-decision-rust-vs-rattle)
- [14. Naming Review and Final Decision](#14-naming-review-and-final-decision)
- [15. Performance and Operational Characteristics](#15-performance-and-operational-characteristics)
- [16. Security, Integrity, and Legal Notes](#16-security-integrity-and-legal-notes)
- [17. Completeness Audit (Final Review Matrix)](#17-completeness-audit-final-review-matrix)
- [18. Implementation Roadmap](#18-implementation-roadmap)
- [19. Summary of the Complete System](#19-summary-of-the-complete-system)
- [Appendix A. Related Work Landscape and Verification Status](#appendix-a-related-work-landscape-and-verification-status)
- [Appendix B. Glossary](#appendix-b-glossary)
- [Appendix C. Open Engineering Questions](#appendix-c-open-engineering-questions)
- [Appendix D. Sources and References](#appendix-d-sources-and-references)

---

## 1. Vision and Goals

WeightSwarm is a live, synchronized peer-to-peer network that makes high-value open models available for instant use **without requiring any peer to store a full model locally**.

### 1.1 Core principles

1. **No single peer holds any complete high-value model.** Every model exists only as erasure-coded fragments spread across the swarm.
2. **Access requires active contribution** (storage + upload bandwidth). The network is deliberately not free-for-all; reciprocity is the economic foundation.
3. **Models are streamed on demand for direct inference.** Weights flow from many peers in parallel, straight into the local inference engine.
4. **Model swapping is near-instant.** A model is identified by its content-addressed manifest; switching is a pointer change, not a download-and-install.
5. **Optimized exclusively for open models that are actually worth having**: high recent downloads, strong open bases, popular quantizations/GGUFs, widely used embeddings, speech, and generation models. The extreme long-tail of low-value fine-tunes is deliberately excluded or given minimal priority.

### 1.2 User experience target

> "Run any worthwhile open model instantly. Zero full-model local storage required. Swap models in one action. Your inference engine talks directly to the collective swarm."

### 1.3 Scope clarification (final)

WeightSwarm decentralizes **only the open model weights** — not the inference compute.

- Inference stays fully local on the user's own fast hardware (GPU, multi-GPU, Apple Silicon, etc.).
- The network's job is to stream the necessary weights/chunks ultra-fast so the local engine is never starved.
- WeightSwarm deliberately avoids adding inference-layer overhead: no remote token generation, no layer-splitting latency, no prompt routing across peers for the core use case.

### 1.4 Design goals, restated from the final review

- The streaming layer must be engineered so a well-connected peer on good consumer connectivity can feed high-end local inference at rates that keep modern GPUs saturated for popular models and quantized packs.
- Cold or very large dense models will still show some initial streaming cost; the design accepts that trade-off in exchange for zero full-model local storage and instant swapping.
- The system is judged on one primary user-visible metric: **time-to-first-token (TTFT)** for a newly selected model, and on sustained decode that is bounded by cache behavior rather than by the network.

---

## 2. Scope Definition (Models Worth Having)

### 2.1 Inclusion criteria (any of the following)

- High trailing-30-day download volume on Hugging Face.
- Strong recent open-weight base models and their most popular derivatives.
- Popular GGUF / quantized / optimized packs (Unsloth, community quants, etc.).
- High-utility small models (embeddings, rerankers, speech, time-series, classic transformers) that dominate real usage.
- Actively trending or high-like open generative / multimodal models.

### 2.2 Exclusion / low priority

- One-off fine-tunes with negligible downloads.
- Abandoned or duplicate low-quality uploads.
- Models with unclear or non-open licenses when the goal is pure open-weight distribution.

### 2.3 Resulting payload size

The effective unique payload after compression is orders of magnitude smaller than the full Hugging Face catalog: **multi-hundred PB → low single-digit PB range** for a practical high-coverage set (illustrative budget used throughout this document: ~2.5 PB unique post-compression bytes, ~4 PB stored after erasure-coding redundancy; see [Section 15.3](#15-performance-and-operational-characteristics) for the arithmetic).

### 2.4 Curation governance (added in v2.0 final review)

The v1.0 design referenced a "value score" but did not specify who computes it or how the inclusion list changes. The final review closed that gap:

- **Value score inputs** (computed on a rolling 30-day window): trailing-30-day download volume, derivative ecosystem size (fine-tunes, GGUF/GGUF-like packs, LoRAs), like/growth trends, presence in popular runtimes' leaderboards, and quantization popularity (share of downloads going through quantized packs).
- **Curation cadence**: the inclusion list is recomputed weekly; new high-momentum models are ingested within days; score decay demotes models toward Tier C and eventually out of the set.
- **Manifest signing**: every ingested model is published as a signed manifest (the ingestion operator at launch; a rotating multi-signer curation committee as the network grows). Peers verify manifest signatures before seeding or fetching; this is the root of trust for content addressing.
- **Community proposals**: an open mechanism for proposing additions/removals, with the value score acting as the tie-breaker, so the set tracks real usage rather than taste.
- **Publisher channels**: original publishers may publish their own signed manifests directly (self-curation), which take precedence for their models.

---

## 3. Compression and Data Reduction Stack

Applied in priority order:

1. **Family clustering + base/delta hierarchy.** Full foundation models stored once at higher redundancy. Fine-tunes, adapters, LoRAs, merges, and quantizations represented as compact deltas (XOR / BitX-style or parameter-difference encoding).
2. **Tensor-level and content-defined chunking.** Identical or near-identical tensors across the catalog are stored only once network-wide (Xet-style or equivalent content-defined chunking).
3. **Advanced lossless compression.** ZipNN-style or specialized weight compressors on remaining unique data.
4. **Selective quantization preference.** Popular GGUF / low-precision packs are treated as first-class objects. Full-precision versions exist as higher-cost variants when demanded. **Derived variants (v2.2)**: a client holding a canonical high-precision pack can derive other ladder points locally (quantization is cheap compute), so the catalog stores a family's canonical precision once and clients materialize exact-fit variants without per-variant network storage — the E1b engine in the companion inference design.

**Exotic encodings are rejected as primary storage methods.** QR codes, image steganography, and similar schemes add overhead and are inferior to binary/tensor-native formats.

### 3.1 Ingestion pipeline (order of operations, made explicit in v2.0)

1. Resolve the upstream artifact and verify it against the publisher's published hashes.
2. Classify the artifact into a family; if a base exists, compute the delta representation (base + delta instead of full copy).
3. Decompose into tensors; apply content-defined chunking (64 KB–1 MB boundaries, cut points chosen so tensors align to chunk boundaries where beneficial).
4. Deduplicate chunks against the global chunk store (content hash lookup).
5. Apply lossless weight compression to unique chunks.
6. Erasure-code the resulting unique chunks according to tier ([Section 4](#4-core-storage-architecture)).
7. Sign the manifest (model root hash → tensor table → chunk list) and publish it into the DHT.
8. Diffuse fragments into the swarm with priority based on the value score.

---

## 4. Core Storage Architecture

### 4.1 Data plane

- Every model is decomposed into **content-addressed chunks** (typically 64 KB–1 MB, content-defined where beneficial).
- Chunks are protected with **erasure coding** (Reed-Solomon or rateless/fountain codes). Any sufficiently large subset of fragments reconstructs the original data.
- **Hierarchical redundancy**:
  - High redundancy for foundation models and top popular packs (Tier A).
  - Medium/lower redundancy for secondary but still valuable models (Tier B; minimal-priority Tier C for the valuable-but-cold tail).
- **Consistent hashing or coordinated random assignment** distributes fragment responsibility evenly across peers.

**Redundancy parameters (v2.0, illustrative starting points to be tuned in simulation):**

| Tier | Objects | Erasure parameters (k of n) | Storage overhead | Fragment-loss tolerance |
|---|---|---|---|---|
| A | Foundation models, top popular packs, embeddings/speech staples | k=150 of n=300 | 2.0× | 50% of placements may vanish |
| B | Secondary popular models and quant packs | k=150 of n=225 | 1.5× | 33% |
| C | Valuable but cold tail | k=100 of n=120 | 1.2× | 17% |

### 4.2 Network layer

- **Hybrid DHT + lightweight coordination** for fragment location and peer discovery (DHT for lookup; gossip for manifest announcements, redundancy telemetry, and rebalance hints).
- **Continuous background rebalancing** on join/leave/storage-budget changes.
- **New model ingestion**: chunk → code → diffuse into the swarm with priority based on value score.
- **Transport (closed in v2.0 — this was a v1.0 gap)**: QUIC as the primary transport (stream multiplexing, per-stream congestion control, TLS 1.3 built in, NAT-friendly because it is UDP-based). A small set of relay/bootstrap nodes with stable addresses seeds DHT bootstrapping and relays manifest announcements; fragment data never flows through a central point. NAT traversal uses QUIC hole-punching (both peers send simultaneous UDP datagrams to open pinholes); peers behind symmetric NAT fall back to limited relay for *coordination only* (never for bulk data), and mark themselves as low-reachability so fragment placement prefers reachable peers.

### 4.3 Integrity

- **Cryptographic content addressing** (hashes) for every chunk and model manifest.
- **End-to-end verification** on reconstruction and streaming: every fetched fragment is hashed before use; a manifest signature is verified once per session.
- **Fragment repair and scrubbing (closed in v2.0 — this was a v1.0 gap)**: peers periodically sample-audit the fragments they hold; redundancy monitors track the live k-of-n margin per object. When an object's margin decays below threshold, reconstruction jobs regenerate missing fragments from any k survivors and re-place them (the "repair" traffic competes only in the background priority lane, [Section 6](#6-ultra-fast-feeding-for-high-performance-local-inference)).

### 4.4 Manifests, versioning, and garbage collection (closed in v2.0 — v1.0 gaps)

- **Manifest format**: a signed document that maps the model root hash → architecture metadata → tensor table (name, shape, dtype, quantization) → ordered chunk list (content hashes) → delta/base references → license reference. This is the only object an inference runtime needs to resolve.
- **Versioning**: a new model version is a new manifest; if tensors are unchanged (common for metadata-only or LoRA-additive updates), the new manifest reuses existing chunk hashes — dedup happens naturally through content addressing.
- **Garbage collection**: fragments of demoted/removed models decay to Tier C and are evicted for higher-value placements once redundancy is reclaimed; manifests retain tombstone entries so old content hashes never silently alias to new data.

### 4.5 System picture

```mermaid
flowchart TD
    subgraph SW["WeightSwarm network (no peer holds a full model)"]
        P1["Peer 1<br/>fragments of many models"]
        P2["Peer 2<br/>fragments of many models"]
        P3["Peer 3<br/>fragments of many models"]
        P4["Peer N<br/>fragments of many models"]
        DHT["DHT + lightweight coordination<br/>manifest + fragment location"]
    end
    ING["New model ingestion<br/>chunk - code - diffuse"]
    ING --> SW
    C["WeightSwarm client<br/>cache + streaming weight provider"]
    C <-->|"parallel fragment fetch QUIC"| SW
    C <-->|"manifest lookup"| DHT
    RT["Local inference runtime<br/>llama.cpp / vLLM / exllama / transformers"]
    C -->|"tensors by content hash"| RT
    HW["Local GPU / multi-GPU / Apple Silicon"]
    RT -->|"compute stays local"| HW
```

---
## 5. Live Streaming and Direct Inference Layer

This is the primary user-facing capability.

### 5.1 Core mechanics

- Inference runtimes request **tensors, layers, experts, or weight blocks by content hash**.
- The local WeightSwarm client fetches the required fragments **in parallel from the best available peers** (latency, bandwidth, and locality aware).
- **Progressive / on-demand loading**: generation or loading can begin before the entire model is present. MoE models benefit naturally (only active experts need to be hot). Dense models rely more on caching and prefetch.
- **Optional but strongly recommended small local cache** (configurable, e.g., 2–50 GB LRU or predictive). Pure zero-local-storage mode is supported for low-disk devices but performs worse on typical consumer links.

### 5.2 Direct integration

- Thin library / plugin / virtual-filesystem interface for major runtimes (llama.cpp, vLLM, exllama, transformers, etc.).
- The runtime treats the swarm as a **weight provider**. Model loading becomes "resolve manifest → stream required blocks."
- Two integration depths (v2.0, explicit):
  - **File-compatibility mode** (transition): the client exposes a sparse-file/VFS view that mmap-style loaders can read; runtimes work unmodified.
  - **Native mode** (target): the runtime's tensor loader calls the weight-provider API directly, enabling prefetch hints, priority, and zero-copy handoff ([Section 6](#6-ultra-fast-feeding-for-high-performance-local-inference)).
- The full native-mode design — session orchestration, the three speedup engines (quant-ladder resident-config optimizer, speculative-decoding auto-pairs, MoE expert prefetch on swarm popularity priors), per-tier playbooks, and the C ABI/PyO3/VFS surfaces — is specified in the companion inference-layer design (`inference/DESIGN.md` in-repo; see [Section 6.9](#6-ultra-fast-feeding-for-high-performance-local-inference) and [Section 15.6](#15-performance-and-operational-characteristics)).

### 5.3 Instant model swapping

- Models are identified by **content-addressed root / manifest hash**.
- Switching models is a **pointer change**. The runtime begins requesting the new model's chunks. Previous model data can remain in cache or be evicted according to policy.
- No full local model files to manage, install, or uninstall.

### 5.4 Streaming sequence

```mermaid
sequenceDiagram
    participant RT as Inference runtime (local)
    participant CL as WeightSwarm client
    participant SW as Swarm peers (N parallel)
    RT->>CL: resolve model manifest hash
    CL->>SW: DHT lookup - fragment placements
    CL->>CL: verify manifest signature
    RT->>CL: request layer 0 tensors (content hashes)
    CL->>SW: parallel fragment fetch (priority lane)
    SW-->>CL: fragments (pipelined, pre-verified)
    CL-->>RT: tensors ready - begin compute
    RT->>RT: layer N computes while N+1 streams
    Note over CL,SW: prefetch ahead of compute - cache L2/L3 tiers
```

### 5.5 Local-model import for inference-only users (v2.2)

The final full-possibility review asked: *what about users who already hold models locally and never adopt swarm distribution — can the system still accelerate them?* Yes. The client imports a locally-held model by running the ingestion pipeline's local half — tensor decomposition, content-defined chunking, hash registration ([Section 3.1](#31-ingestion-pipeline-order-of-operations-made-explicit-in-v20)) — into its own cache graph, **without uploading anything**. The imported model gains the full machinery: advisor-driven prefetch off local disk (supervised streaming replacing blind mmap readahead), the resident-config solver, the swap pipeline, and derived variants quantized locally from the imported pack.

Two network effects remain available, each opt-in: swarm complements (speculative pairs, expert-popularity priors, sibling fine-tune deltas for the imported model) and **seeding credit** — because content addressing is exact, an imported popular pack's chunks dedupe against the swarm's fragments, so the importer can seed what they already hold and earn contribution standing from day one; *an existing local library becomes the initial contribution*. Reciprocally, pure-local mode (networking off) degrades gracefully to a very good local cache manager. Full specification: companion inference design, §6.3 Mode C.

---

## 6. Ultra-Fast Feeding for High-Performance Local Inference

To keep up with fast local hardware the streaming layer must be engineered for high throughput and low latency. This section is the complete engineering layer (carried from the final design review, with the mechanics now explicit).

### 6.1 The pipeline WeightSwarm owns

WeightSwarm owns the entire weight-delivery pipeline and optimizes it end-to-end. The local memory hierarchy is extended by one tier — the swarm becomes the coldest storage tier:

```mermaid
flowchart LR
    SW["L4 Swarm<br/>erasure-coded fragments<br/>across peers"] -->|"parallel QUIC fetch<br/>multi-peer, priority lane"| NV["L3 Local NVMe/SSD cache<br/>2-50 GB, LRU + pinning"]
    NV -->|"mmap / io_uring<br/>prefetch"| RAM["L2 RAM hot cache<br/>pinned + LRU"]
    RAM -->|"async H2D copy"| VR["L1 VRAM / unified memory<br/>resident tensors"]
    VR -->|"compute"| GPU["Local GPU / Apple Silicon<br/>inference stays local"]
```

### 6.2 Fetch engine

- **Aggressive parallel fragment fetching** from many peers simultaneously (tens of concurrent peer connections per active fetch), with intelligent peer selection (measured RTT, sustained-bandwidth estimate, reliability history, contribution standing, and network locality / same-AS preference).
- **Scheduling policy**: priority-first (inference-critical → prefetch → background seeding/rebalancing), not rarest-first as in BitTorrent — WeightSwarm inverts BitTorrent's scheduling because the consumer's urgency, not global rarity, is the ordering signal. Rarest-first is retained only for background replication of at-risk objects.
- **Multi-source fragment fetch**: one logical fetch streams fragments concurrently from multiple holders; erasure coding means any k of n fragments complete the object, so the effective completion rate is the aggregate of all contributing peers, and stragglers simply become redundant work that is cancelled.
- **Congestion control**: per-connection control with global watermarks so many parallel connections share the downlink fairly; bandwidth estimation feeds peer scoring.

### 6.3 Prefetch engine

- **Predictive prefetching of upcoming layers/experts based on the model architecture and generation progress**: for dense models, layers arrive strictly ahead of the compute cursor (double-buffered: layer N computes while N+1..N+k stream); for MoE models, expert-activation prediction from recent routing statistics (local and, optionally, anonymized swarm aggregates) keeps the next-likely experts hot.
- **Prompt-shape prefetch**: at load time, the manifest's architecture metadata tells the client exactly which weights the first forward pass needs (all layers for dense; shared parts + routed experts for MoE), so TTFT-irrelevant weights are fetched last.
- **Prefill-chasing prefetch (v2.2)**: prefill is compute-heavy per token while decode is fast per token, so the streaming tier has more slack to keep up during prefill than during decode — as each layer's routing is decided token-by-token, the prefetcher *chases the prefill cursor*, staging the next-likely experts with lookahead instead of racing the decode loop; on oversubscribed MoE, generate-ahead batching hides residual decode misses where the runtime allows. Research grounding: ProMoE reports average 2.20× prefill / 2.07× decode speedups over existing offloading from hidden-state-driven prefetch, attributing larger prefill gains to longer per-token computation ([Appendix D](#appendix-d-sources-and-references)); the full mechanism stack (cross-layer routing prediction, adaptive expert caching, priors) is specified in the companion inference design, §3.3.

### 6.4 Cache hierarchy

| Tier | Location | Typical size | Policy |
|---|---|---|---|
| L1 | VRAM / unified memory | hardware-bound | fully resident hot tensors |
| L2 | RAM (pinned where beneficial) | GB-scale | LRU + pin active model's hot set |
| L3 | NVMe/SSD disk cache | 2–50 GB configurable | LRU + predictive admission + pinning |
| L4 | Swarm | network | erasure-coded, all peers |

- Repeated or sequential access hits locally at full speed; only cold misses touch the network.
- **Smart local cache hierarchy** (small hot cache in RAM/GPU-adjacent memory + larger disk cache) so repeated or sequential access hits locally at full speed.
- Cache admission is prefetch-aware: predicted-next tensors are fetched to L3 even if not yet requested; L2 admission occurs on first use per session.

### 6.5 Zero-copy and minimal-copy paths

- **Zero-copy or minimal-copy paths from network buffer into the inference engine's weight tensors where possible**: reference-counted buffers flow QUIC receive → (optional L3 write) → L2 → runtime tensor handoff without intermediate copies; on the critical path, no memcpy where possible.
- Linux specifics: io_uring for async disk I/O; pinned host-memory staging buffers for async H2D copies; GPUDirect-style NIC→GPU paths noted as future work where consumer hardware ever exposes them.
- **Content-addressed, pre-verified chunks so the engine can trust and immediately use data without extra validation stalls**: hash verification is computed in-stream (overlapped with transfer, on receipt), never as a blocking step before the next fetch.

### 6.6 Priority lanes

- **Priority lanes for active inference sessions so background seeding/rebalancing does not interfere**: weighted fair queuing across (1) active inference fetches, (2) prefetch, (3) background replication/repair/rebalancing, (4) ordinary seeding.
- Egress shaping on the client's own uplink: while an inference feed is active, seeding bandwidth is capped to a configurable fraction; the requirement to keep contributing is not suspended — it is scheduled around the user's active session.

### 6.7 Progressive loading and TTFT

- Support for **progressive / partial loading so generation can start as soon as the first required blocks arrive**, while the rest streams in the background.
- **Time-to-first-token is the north-star metric.** For dense models, the first generated token requires a full forward pass, so TTFT is effectively the full-model streaming time (prefill compute overlaps the tail of the fetch). For MoE models, the first pass needs only shared parts plus the experts the prompt actually routes to — a small fraction of total bytes — so MoE TTFT is structurally better (see the arithmetic in [Section 15.2](#15-performance-and-operational-characteristics)).

### 6.8 With these measures

A well-connected peer on a good network can feed high-end local inference at rates that keep modern GPUs saturated for popular models and quantized packs. Cold or very large dense models still show initial streaming cost; the design accepts that trade-off in exchange for zero full-model local storage and instant swapping.

### 6.9 The swarm as a measurement network (v2.1 — the speedup externality)

The v2.1 final question — *can this feed inference in a way that speeds up all user types, low and high end?* — is answered by an asset the v1.0/v2.0 sections did not name explicitly: **the swarm is not only a storage layer; it is a measurement network.** Three aggregate telemetry streams, collected k-anonymized and opt-out (privacy contract in [Section 16.1](#16-security-integrity-and-legal-notes); mechanism in the companion inference design, §10):

- **Expert-popularity histograms** per (model, task-class, quant) — MoE routing is measurably concentrated ([Section 6.3](#6-ultra-fast-feeding-for-high-performance-local-inference)); the aggregate gives every new peer the Zipf head on day one, before its first token, instead of a cold session of learning it alone. This is the warm-start prior for the E3 prefetch engine.
- **Speculative-decoding acceptance rates** per (target, draft/head, quant, task-class) — keeps the pair picker current; draft models and draft heads are ordinary catalog objects (high-utility small models, [Section 2.1](#2-scope-definition-models-worth-having); quantization packs as first-class objects, [Section 3](#3-compression-and-data-reduction-stack)).
- **Config performance profiles** (TTFT, tok/s, stall rate per variant × hardware class × link class) — turns the E1 resident-config optimizer's recommendations into population-measured advice instead of rules of thumb.

No isolated local-only setup can have any of these — they are network externalities that compound with cohort size (the waitlist launch seeds them; [Section 11](#11-bootstrap-and-launch)). Local measurement always overrides the prior once a session produces its own data: a swarm prior is a cold-start gift, not a controller. The engines that consume these assets — E1/E2/E3 (plus E1b derived variants, prefill-chasing prefetch, and the local-model import mode added in v2.2) and the wall-clock engines (parallel materialization, delta swaps, predictive orchestration) — are specified in the companion **WeightSwarm Inference Layer** design (`inference/DESIGN.md`), with the per-tier speedup analysis in [Section 15.6](#15-performance-and-operational-characteristics) and the exhaustive lever matrix in its Appendix A.

---

## 7. Absorption Layer I (Local SSD and NVMe Weight Streaming)

**Context added in the final review.** A family of existing tools streams model weights from local SSD/NVMe into RAM/VRAM on demand — mainly for MoE models, to reduce RAM/VRAM pressure: llama.cpp's expert-aware SSD streaming and RAM+disk MoE cache (verified: llama.cpp discussion "Expert-Aware SSD Streaming for MoE Models", which streams only active expert weights per token from NVMe instead of loading the whole model into RAM, and the mmap pattern in `src/llama-mmap.cpp`), ktransformers-style CPU+GPU MoE offload, TensorRT-LLM weight streaming, vLLM CPU-offload modes, and similar (project names beyond the verified ones are as-reported from the landscape research; see [Appendix A](#appendix-a-related-work-landscape-and-verification-status)).

### 7.1 Does this add pressure? The direct answer: no — it validates and feeds us

These tools are **not a competitor to counter; they are a technique source to absorb and a validation of the demand pattern**. The pressure framing is wrong for one structural reason:

- **NVMe streaming solves VRAM/RAM scarcity. Its precondition is that the full model already sits on local disk.**
- **WeightSwarm solves storage scarcity: no full model is ever stored locally at all.**

The two address different tiers of the same pipeline, and WeightSwarm simply owns the tier below: the local cache WeightSwarm maintains *is* the NVMe tier those tools stream from. Once WeightSwarm materializes blocks into its L3 cache, the "NVMe streaming" problem and the "swarm streaming" problem are the same problem — tiered, prefetchable, demand-paged weight delivery — and WeightSwarm's prefetch/cache engine serves both identically.

### 7.2 Techniques absorbed directly into WeightSwarm

| From local NVMe streaming tools | Absorbed into WeightSwarm as |
|---|---|
| Demand-paging semantics (mmap page faults pull only touched weights) | L3/L2 cache admission on first touch; never fetch what compute does not read |
| Per-expert granularity (stream only active experts per token) | Tensor/expert-level fetch units in the weight-provider API ([Section 5.1](#5-live-streaming-and-direct-inference-layer)); MoE prompt-shape prefetch ([Section 6.3](#6-ultra-fast-feeding-for-high-performance-local-inference)) |
| Two-tier RAM+disk expert caches with LRU/heat tracking | The L1–L4 hierarchy with pinning and heat tracking ([Section 6.4](#6-ultra-fast-feeding-for-high-performance-local-inference)) |
| Runtime tolerance for weight-arrival latency (compute proceeds while weights arrive) | Progressive/partial loading, double-buffered layer pipelining ([Section 6.7](#6-ultra-fast-feeding-for-high-performance-local-inference)) |
| Lookahead reads ahead of the compute cursor | Predictive prefetch engine ([Section 6.3](#6-ultra-fast-feeding-for-high-performance-local-inference)) |

### 7.3 Positioning

- Every expert-aware streaming runtime is a ready-made consumer of incremental weights — exactly what the swarm delivers. The consumer runtimes already learned to consume weights lazily; WeightSwarm removes the precondition (full model on disk) that those runtimes silently assume.
- For runtimes that only know how to load files, the file-compatibility mode ([Section 5.2](#5-live-streaming-and-direct-inference-layer)) presents the sparse-file view: their mmap reads page-fault through WeightSwarm's cache and out to the swarm. In the limit, **the network is a slower NVMe** — and the entire local-streaming ecosystem works over the swarm without modification.
- The combination (WeightSwarm cache + NVMe streaming runtimes) also enables running models larger than the disk the user is willing to dedicate: only the hot set is local; the rest stays in the swarm.

---

## 8. Absorption Layer II (Cluster and Datacenter P2P Weight Transfer)

**Context added in the final review.** Inside clusters and datacenters, systems exist so GPU nodes load model shards from peers at fabric speed instead of from slow central storage: NVIDIA Dynamo's **Model Express** (verified: `ai-dynamo/modelexpress`, model distribution/caching for Kubernetes GPU clusters, vLLM integration) and **Dragonfly** (verified: CNCF P2P distribution system with native `hf://` and `modelscope://` protocols in v2.5.0, reported to cut model-hub origin traffic by 99.5% in large fleets), plus RDMA-based peer-to-peer weight loading systems (CacheFS, NCCLBack, R-Fork and similar — names as-reported from the landscape research, see [Appendix A](#appendix-a-related-work-landscape-and-verification-status)). These systems exist to make "model load time" a first-class optimized quantity inside trusted, homogeneous, fast fabrics.

### 8.1 The position: borrow the load-time engineering; do not inherit its assumptions

These systems optimize the same quantity WeightSwarm does — time from "model selected" to "compute running" — but under assumptions WeightSwarm must reject:

| Datacenter assumption | WeightSwarm reality (WAN, consumer) |
|---|---|
| Trusted fabric and peers | Trustless peers; every byte verified by content hash |
| Homogeneous fast links (RDMA/NVLink) | Heterogeneous consumer uplinks; QUIC over WAN |
| Central orchestration | Decentralized DHT + gossip coordination |
| Dozens of nodes | Thousands to tens of thousands of peers |
| GPUs at both ends | Consumer GPU at one end; fragment store at the other |

### 8.2 Techniques absorbed directly into WeightSwarm

| From cluster/datacenter loaders | Absorbed into WeightSwarm as |
|---|---|
| Parallel fetch from many sources simultaneously | Multi-peer parallel fragment fetch ([Section 6.2](#6-ultra-fast-feeding-for-high-performance-local-inference)) |
| Topology/fabric-aware source selection | Locality-aware peer scoring (RTT, same-AS, bandwidth history) |
| Zero-copy / registered-memory transfer paths | Reference-counted zero-copy buffer chain ([Section 6.5](#6-ultra-fast-feeding-for-high-performance-local-inference)); io_uring + pinned staging |
| Overlap transfer with compute; begin serving before load completes | Progressive loading + double-buffered pipelining ([Section 6.7](#6-ultra-fast-feeding-for-high-performance-local-inference)) |
| Staging buffers / double buffering at the destination | L2/L3 staging between tiers |
| Load time as a first-class SLO metric | TTFT as north-star metric ([Section 6.7](#6-ultra-fast-feeding-for-high-performance-local-inference)); target table in [Section 15.5](#15-performance-and-operational-characteristics) |
| Credit-based flow control on fabric channels | Per-connection congestion control + global watermarks ([Section 6.2](#6-ultra-fast-feeding-for-high-performance-local-inference)) |
| Cache-sharing between nodes (Dragonfly-style origin offload) | Swarm-wide dedup + hierarchical redundancy ([Sections 3](#3-compression-and-data-reduction-stack), [4](#4-core-storage-architecture)) |

### 8.3 Optional LAN fast path (the one place "work with" is genuinely optimal)

Where two or more WeightSwarm peers sit on the same LAN (home lab, small office, edge box), the client may establish a **LAN fast path**: direct peer-to-peer transfer at wire speed between co-located peers, bypassing general-internet routing entirely. This is not interop with an external system — it is WeightSwarm recognizing topology the way datacenter loaders do, applied between consenting peers. For fleets (GPU clusters running local inference), this makes WeightSwarm a drop-in replacement for cluster model loaders: same role, no central server, and it still contributes to and draws from the global swarm.

---

## 9. Interop Doctrine (Replaces, Feeds, Absorbs)

The final review's core question: *"Why do we need to work with neighbors when this replaces them? … If there is anything we need to make work for better results, take it into account."* The answer is a three-way doctrine, stated once and applied consistently:

| Doctrine | Systems | Relationship |
|---|---|---|
| **Replaces** | Full-model downloads from model hubs as the acquisition path; full-model local storage and its management (install/uninstall/organize); standalone NVMe-streaming tools; standalone cluster model loaders (for consumer/SMB fleets) | WeightSwarm absorbs their function into its own pipeline ([Sections 7](#7-absorption-layer-i-local-ssd-and-nvme-weight-streaming), [8](#8-absorption-layer-ii-cluster-and-datacenter-p2p-weight-transfer)); no integration is built toward them, because they are superseded tiers of the same delivery stack |
| **Feeds** | Inference runtimes: llama.cpp, vLLM, exllama(v2), transformers, SGLang, MLX, TensorRT-LLM | The one category WeightSwarm works *with* — as a weight provider beneath the engine, never as a replacement for it. Thin library/plugin/VFS interface ([Section 5.2](#5-live-streaming-and-direct-inference-layer)); this is where integration is required and where it optimizes results. The import mode ([Section 5.5](#5-live-streaming-and-direct-inference-layer)) extends the feed relationship to locally-held models — the runtime is fed either way; the swarm is opt-in per object |
| **Absorbs** | BitTorrent (swarm transfer; priority-first replaces rarest-first), Xet-style CDC dedup, ZipNN-style lossless, erasure-coding tradition, NVMe-streaming runtimes (tiered paging), datacenter loaders (parallel multi-source fetch, zero-copy, overlap transfer/compute) | Techniques taken *into* the design; proven mechanics re-implemented natively so their benefits carry without their dependencies |

**The compatibility rule**: interop shims are built only where they measurably improve results during the transition — the file-compatibility mmap/VFS mode ([Section 5.2](#5-live-streaming-and-direct-inference-layer)) is the sole such shim, because it lets file-oriented runtimes benefit immediately. Everything else is native. Long-term, even that shim retires as runtimes adopt the native tensor-level provider API.

---
## 10. Participation, Reciprocity, and Access Control

- To use any streaming or inference feature, **the client must be running and contributing storage + upload bandwidth**.
- **Configurable local storage budget** (user sets the maximum disk the client may use for fragments).
- **Proof-of-storage challenges and share-ratio-style accounting** prevent free-riding and basic Sybil attacks.
- **Contribution level can influence priority** (higher contributors may receive better peer selection or faster access to rarer fragments).
- The system is deliberately not free-for-all; **reciprocity is the economic foundation**.

### 10.1 Mechanisms (made explicit in v2.0)

- **Proof-of-storage**: peers are challenged to return (hashes of) fragments they claim to hold, at randomized unpredictable times; challenges are lightweight (a random fragment-ID plus a freshness nonce) and verifiable by content hash. Persistent failure to answer for held placements lowers the peer's standing.
- **Share-ratio accounting**: served-versus-consumed bytes tracked per peer identity over rolling windows; the gating rule maps ratio into service classes (streaming priority, peer-selection preference, fetch ceiling for non-priority objects).
- **Sybil resistance**: identity is anchored in the launch waitlist (invite-tree lineage) plus resource attestations (measurable upload tests, storage spot-checks); a fresh identity cannot outrank an established contributor without having contributed. This is deliberately not a token/economic system — standing is earned by service, and it decays with disuse.
- **Evasion handling**: peers serving invalid fragments are detected instantly by hash verification; the failure is attributed, scored, and repeated offenders are deprioritized network-wide.

---

## 11. Bootstrap and Launch

- **Pre-registered, verified waitlist of committed participants.**
- At launch the cohort comes online together.
- **Initial high-redundancy seed set of the highest-value models and popular quant packs is pre-distributed** (Tier A placements).
- Rapid organic growth expected because access itself requires joining and contributing.
- Continuous rebalancing and priority diffusion handle subsequent growth and new model arrivals.

### 11.1 Phased launch (explicit exit criteria — engineering layer, see [Section 18](#18-implementation-roadmap))

| Phase | Cohort | Seed set | Exit criterion |
|---|---|---|---|
| 1. Closed beta | Waitlist cohort (hundreds) | Top-100 popular packs, Tier A | fragment availability ≥ target margin; TTFT within target on median link |
| 2. Open growth | Invited + vouched joiners | Full high-value set, tiered | churn-storm drill passes; repair loop sustains margins autonomously |
| 3. Steady state | Full reciprocity gating | Continuous ingestion by value score | new-model days-to-available ≤ target; no manual placement |

```mermaid
sequenceDiagram
    participant W as Waitlist cohort
    participant S as Seed set (high-value, Tier A)
    participant SW as Swarm
    Note over W,S: coordinated launch day
    W->>SW: cohort comes online together
    S->>SW: pre-distributed fragments diffuse to Tier A margin
    SW->>SW: rebalancing + priority diffusion
    Note over SW: new joiners contribute from day one - access requires contribution
```

---

## 12. Client Design

Lightweight background process with:

- **Storage contribution engine** (fragment assignment, seeding, proof responses).
- **Streaming weight provider** for inference engines ([Section 5](#5-live-streaming-and-direct-inference-layer)).
- **Configurable cache and storage budget.**
- **Model discovery and manifest resolution.**
- Optional **"priority seeder" mode** for waitlist members who commit higher resources.
- **Cross-platform** (desktop first; mobile/edge later with adjusted expectations).

### 12.1 Concrete architecture (v2.0 — see [Section 13](#13-implementation-language-decision-rust-vs-rattle) for the language decision)

| Component | Role | Implementation notes |
|---|---|---|
| Core daemon | DHT, coordination gossip, protocol, scheduling, reciprocity accounting | Rust; tokio async runtime; libp2p or custom QUIC protocol via quinn; rustls |
| Storage engine | fragment store, placement, scrubbing, repair | erasure coding (Reed-Solomon/fountain); content-addressed store on user budgeted disk |
| Streaming provider | fetch engine, prefetch, cache hierarchy, zero-copy paths | io_uring on Linux; pinned staging buffers; reference-counted buffers |
| FFI surface | runtime integration | C ABI for llama.cpp/exllama (C/C++); PyO3 for transformers/vLLM (Python); optional VFS/FUSE file-compatibility mode |
| Control surface | config, budgets, stats, priority seeder mode | local-only IPC/API; no cloud account |
| Inference layer (`inference/`) | session orchestration, E1 resident-config solver, E2 speculative-pair attach, E3 prefetch advisor, local-model import, VFS shim | Rust crate `ws-infer` + bindings (C ABI/PyO3); specified in the companion inference-layer design (`inference/DESIGN.md`) |

- **Single static binary** distribution for the daemon; plugins ship per-runtime.
- RAM footprint target: a few hundred MB worst case with large L2; tens of MB idle.

---

## 13. Implementation Language Decision (Rust vs Rattle)

The final review asked: *"Would Rust or Rattle be better? … Rattle, the new thing from Anthropic, super fast — it would be funny, but Rust or Rattle?"*

### 13.1 What Rattle actually is (web-verified, December 2026)

Rattle is real, but it is not what casual buzz suggests, and it is days old:

- **Released by Anthropic on December 17, 2026** (GitHub, Apache 2.0), described as a research preview that is **"not maintained and not accepting contributions"** and **"not security audited"**; a single "Initial release" commit. It drew roughly a thousand stars on day one and passed ten thousand within days (sources in [Appendix D](#appendix-d-sources-and-references)).
- **What it is**: a **Rust-like, dependently-typed programming language for formally verified code** — functions carry `requires`/`ensures` contracts, the compiler emits proof obligations, and programs are proved correct "all the way down to the bytes" of the executable (formal models of x86 and Linux processes are included; the AnTT proof assistant carries the proofs).
- **Speed claims**: debug builds ~10× faster than Rust, <100 ms incremental builds, and a fully verified self-hosted optimization backend stated as "competitive with LLVM O3"; demos include a **verified zlib ~1.5× faster than libdeflate** and Lean's Mathlib (230,000+ theorems) checked in it.
- **What it is not**: an Anthropic *product* or runtime — no async/networking ecosystem, no QUIC/P2P/async-runtime crate ecosystem, no FFI story into C/C++/Python inference stacks, no package distribution channel, no stability guarantees, no maintenance commitment, and no security audit. It is aimed at kernels, drivers, and distributed-systems *components* where proofs matter, and at a future where LLMs write most code.

### 13.2 Decision matrix

| Criterion | Rust | Rattle (Dec 2026) |
|---|---|---|
| Ecosystem (async runtime, QUIC, P2P/DHT, TLS, storage) | Mature (tokio, quinn, libp2p, rustls, io_uring) | None |
| FFI into llama.cpp (C/C++), Python runtimes | First-class C ABI; PyO3 | None defined |
| Memory safety without GC | Yes | Yes (plus proof-level correctness) |
| Formal verification of trust-critical code | Possible via tools, not native | **Native and its core purpose** |
| Build speed | Slow debug builds (its known weakness) | Claimed 10× faster debug builds |
| Binaries | Fast (LLVM O3-class) | Verified backend, claimed competitive |
| Maturity / maintenance | Production-proven for P2P daemons | Research preview, explicitly unmaintained, unaudited |
| Hiring / contributors | Deep pool | Effectively zero today |
| Security audit posture for network-facing code | Auditable, battle-tested libraries | Explicitly "not security audited" |

### 13.3 Decision

**Rust for the production implementation — decided.** A network-facing daemon on tens of thousands of consumer machines, handling untrusted data at gigabit rates, needs a mature security-audited ecosystem (quinn/rustls/libp2p), C-ABI/PyO3 integration into the inference runtimes it *feeds*, and a single static binary distribution. Rattle offers none of that today, and its own README warns it is unmaintained and unaudited.

**Rattle as a bounded experimental track — adopted.** Rattle's unique capability — machine-checked proofs down to machine code — maps precisely onto WeightSwarm's trust-critical paths: **fragment verification, manifest signature validation, and erasure-decode correctness**. These are small, pure, security-critical components where a proof of correctness has unique value (a bug = corrupted weights or a trust failure). Track: (1) prototype the chunk-verify and RS-decode hot paths in Rattle as a side experiment; (2) gate any production use on the language gaining maintenance, an audit, and a stable toolchain; (3) reassess at each roadmap phase. Its verified-zlib demo is also directly relevant to the decompression hot path, and worth tracking for the same reason.

**On the humor point**: building the trust layer of an open-model swarm with Anthropic's own formally verified language would indeed be a good joke — the language released to prove code correct "when LLMs write most code," used to prove the pipes that feed the open models. The engineering answer keeps the joke alive as a tracked experiment without betting the network on a days-old research preview.

---

## 14. Naming Review and Final Decision

The final review required a name that is appropriate, not taken, and fitting. Web verification (December 2026) found:

### 14.1 Conflicts found (the original name is not safe)

| Candidate | Status | Finding |
|---|---|---|
| **Open Model Swarm (OMS)** — original | **Conflict** | **ModelSwarm is a real, active project in the exact same domain**: `bitsocialnet/modelswarm` on GitHub and modelswarm.org — "A decentralized Hugging Face alternative: signed model releases on Bitsocial, weights over BitTorrent." Same space, nearly same name — guaranteed confusion. Additionally, "OMS" is a heavily overloaded acronym (order management system, et al.), useless for search |
| TensorSwarm | Conflict ×2 | An existing robot-swarm RL framework (`TensorSwarm/TensorSwarm`) **and** an existing P2P model-weight-sharing project ("decentralized peer-to-peer model-weight sharing, verified against the publisher's original hashes", seen recruiting in r/LocalLLaMA as "bittorrent but catering to open weights") |
| ModelHive | Conflict | modelhive.ai — "the control plane for all the AI running in your company," plus .com/.org/org handles |
| OpenFlock | Conflict | Multiple unrelated products (an ALPR app, a canvas project, a USENIX paper) |
| SwarmWeights | Unverified | No product found in searches (service returned no results) — status unknown, not adopted |

### 14.2 Verified-clean candidate

| Candidate | Status | Fit |
|---|---|---|
| **WeightSwarm** | **Clean per web searches (December 2026)** — only academic noise from old particle-swarm-optimization literature ("weight swarm" as optimization terminology); no software product, project, or company found | Descriptive of exactly what it is: a swarm of peers holding weight fragments; short, pronounceable, unambiguous in the AI/LLM context; acronym-free; distinct from ModelSwarm/Planula/etc. |

### 14.3 Decision

**The system is named WeightSwarm.** The prior working name ("Open Model Swarm / OMS") is retired because ModelSwarm exists and operates in the same domain. Formal adoption checklist before any public use: trademark search in relevant classes, domain registration, and handle squats across GitHub/org registries — none of which a private design can finalize, so the checklist is recorded here as the pre-publication step.

---
## 15. Performance and Operational Characteristics

### 15.1 Expected behavior

| Scenario | Expected experience |
|---|---|
| Popular models and GGUF packs | Responsive, especially with a modest local cache |
| First-use large dense models | Noticeable streaming time on average home connections; improves with cache and peer density |
| Cold or lower-priority models | Higher latency; system may queue or notify when sufficient fragments are available |
| Model swapping | Pointer change; seconds when target model is already cached, otherwise bounded by first-use streaming |
| Background | Continuous low-priority traffic for rebalancing, repair, and new-model diffusion |

### 15.2 Feasibility arithmetic (illustrative, assumptions stated — computed, not measured)

Assumptions: decimal GB/MB; effective multi-peer aggregate fetch rates of **8 MB/s (~100 Mbps)**, **45 MB/s (~500 Mbps)**, **90 MB/s (~1 Gbps)** after protocol overhead across tens of parallel peers; dense-model TTFT ≈ full materialization because a dense forward pass touches every layer (prefill compute overlaps the fetch tail); MoE first pass = shared parts (30 GB of 120 GB) + ~6% of the expert pool activated by the prompt.

**Full materialization time (streaming a whole model into cache):**

| Model (illustrative class) | 8 MB/s | 45 MB/s | 90 MB/s |
|---|---|---|---|
| 8B dense Q4 (~4.5 GB) | 9.4 min | 1.7 min | 50 s |
| 70B dense Q4 (~40 GB) | 83 min | 14.8 min | 7.4 min |
| 236B-class MoE Q4 (~120 GB) | 4.2 h | 44 min | 22 min |
| 405B-class MoE Q4 (~210 GB) | 7.3 h | 78 min | 39 min |

**TTFT, dense (≈ materialization + prefill tail):** 8B Q4: 9.5 min / 1.8 min / 0.9 min; 70B Q4: 83 min / 14.9 min / 7.5 min (at 8 / 45 / 90 MB/s respectively).

**TTFT, MoE (236B-class, 35.4 GB first-pass bytes):** 73.8 min / 13.1 min / 6.6 min — structurally better than dense because the prompt activates only a fraction of the expert pool.

**Sustained decode bound for models exceeding local cache capacity.** Steady-state decode is bounded by the feed rate into the hottest cache tier and the cache hit rate: `decode ≈ R / (B_active × (1 − h))`, where B_active is the per-token routed-expert bytes and h is the expert-cache hit rate. Illustrative for a large MoE (B_active = 8 GB per token):

| Cache hit rate h | Miss per token | 45 MB/s swarm | 90 MB/s swarm | 3.5 GB/s local NVMe (for comparison) |
|---|---|---|---|---|
| 0.90 | 800 MB | 0.06 tok/s | 0.11 tok/s | 4.4 tok/s |
| 0.95 | 400 MB | 0.11 tok/s | 0.22 tok/s | 8.8 tok/s |
| 0.99 | 80 MB | 0.56 tok/s | 1.12 tok/s | 43.8 tok/s |

Honest reading (consistent with the v1.0 "hard limits" honesty): for models that do not fit in VRAM/RAM, pure network-fed steady-state decode is bounded far below native speed, exactly as it is below NVMe speed even locally — the network tier is the coldest tier, not a magic one. This is why the design (a) sizes and pins the local hot set, (b) treats the swarm as the materialization/swap tier, and (c) lets the prefetcher hide miss latency with lookahead rather than pretend the bound away. Dense models once resident decode at native speed (misses ≈ 0).

### 15.3 Swarm-level storage arithmetic (illustrative)

- Unique post-compression high-value set U ≈ 2.5 PB; blended redundancy (40% Tier A ×2.0, 35% Tier B ×1.5, 25% Tier C ×1.2) = 1.625× → total stored S ≈ **4.06 PB**.
- Feasible placements: 10,000 peers × 500 GB, or 20,000 peers × 250 GB (≈203 GB average actual placement per peer), or 50,000 peers × 100 GB — all yield 5 PB capacity ≥ S with margin for churn and repair.
- The waitlist launch cohort ([Section 11](#11-bootstrap-and-launch)) must be sized so Tier A placements alone (≈2.5 PB stored for Tier A) close at the cohort's aggregate budget before open growth.

### 15.4 Hard limits that remain (unchanged honesty)

- Total unique post-compression bytes × redundancy factor still governs scale.
- Consumer upload bandwidth and ISP policies constrain sustained contribution.
- Extreme simultaneous peer churn can temporarily reduce availability of rarer objects (mitigated by erasure margins and repair, never eliminated).
- Pure zero-local-storage mode trades convenience for higher latency and bandwidth use.
- Per-token network-fed decode of cache-exceeding MoE models is mathematically bounded ([Section 15.2](#15-performance-and-operational-characteristics)).
- Fully resident dense-model decode is hardware-bound; the feed never touches the hot loop. For resident workloads, tok/s speedup comes from the inference layer's speculative-decoding pairs (E2), not from the feed; acquisition (materialization, swaps) and oversubscribed-model stalls (E1/E3) are where the feed itself accelerates — quantified by tier in [Section 15.6](#15-performance-and-operational-characteristics).

### 15.5 Target metrics (success criteria, engineering layer)

| Metric | Target (median well-connected peer) |
|---|---|
| TTFT, popular 7–8B Q4 pack | ≤ 60 s on ≥ 500 Mbps link |
| TTFT, popular 70B Q4 pack | ≤ 10 min on ≥ 1 Gbps link |
| MoE TTFT (236B-class) | ≤ 7 min on 1 Gbps |
| Model swap (cached target) | ≤ 5 s |
| Sustained popular-pack decode | native (local tier serves ≥ 99% of reads) |
| Fragment availability margin | ≥ k+20% placements live per object (rolling) |
| Time-to-repair after churn storm | ≤ 24 h for Tier A/B |
| Client idle overhead | ≤ tens of MB RAM, ≤ 1% CPU |
| Speculative-pair tok/s uplift (where pairs exist) | 2× median target over plain decode (literature: 2–3× typical, up to 6.5× reported) |

### 15.6 Speedup analysis by user tier (v2.1)

The v2.1 final question: *can the design feed inference in a way that speeds up all user types, low and high end — beyond the catalog?* The honest answer has two halves: **what the feed itself accelerates** (acquisition/materialization, oversubscribed-model stalls, swaps) and **what the inference layer's engines accelerate** (resident-model tok/s via speculative pairs, resident-config optimality, prefetch priors) — with the swarm's measurement-network aggregates ([Section 6.9](#6-ultra-fast-feeding-for-high-performance-local-inference)) supplying what no local-only setup can have. Full mechanism detail, tier playbooks, and the measurement plan live in the companion inference-layer design; the summary matrix:

| Tier | What speeds up | Engine | Effect (label) |
|---|---|---|---|
| Low-end (4–16 GB RAM, iGPU / ≤8 GB VRAM) | Run 30–70B-class models **at all**; MoE oversubscribed stall reduction; zero-latency multi-model workflows | E1 quant ladder + E3 expert streaming; E3 priors; W3 pinned set | new capability [T]; 1.2–3× fewer stalls vs naive offload [E] |
| Mid-tier (8–16 GB VRAM, 500 Mbps–1 Gbps) | Resident-optimal quant guaranteed; **tok/s on resident models**; acquisition; fine-tune iteration | E1; **E2 speculative pairs**; W1; W2 | E2: 2–3× typical, up to 6.5× reported [L]; W1: 5–10× vs single source [E] |
| High-end (multi-GPU, 1–10 Gbps) | Speculative speedups on already-fast models; giant-MoE oversubscribed decode; swap idle-window; pipelined multi-GPU load | E2; E3 + E2 routing lookahead; companion §7.2; W1 | 2–3× [L]; minutes → seconds swap [E] |
| Import-only (locally-held models, [Section 5.5](#5-live-streaming-and-direct-inference-layer)) | Supervised local streaming (advisor prefetch vs blind readahead); derived variants; optional pairs/priors/deltas; seeding credit | E1b, E3 live stats; optional E2/E3 priors, W2 | advisor beats blind offload [E]; complements as rows above |

Labels: [L] literature-range (EAGLE-class 2–3× typical, up to 6.5× reported; Medusa-class ~2–2.8× — deployment-reported, not our field data), [E] engineering estimate (Phase 2 measures), [T] design target. What does **not** speed up: fully resident dense models without an available speculative pair decode at hardware rate; network-fed per-token decode stays bounded ([Section 15.2](#15-performance-and-operational-characteristics)); KV cache is untouched (out of scope).

---

## 16. Security, Integrity, and Legal Notes

- **All data is content-addressed and cryptographically verifiable.**
- **Peers only serve and request fragments; they do not need to understand model semantics.**
- **License compliance remains the responsibility of the user and the original model publishers.** WeightSwarm distributes only models that meet the open-weight inclusion criteria ([Section 2](#2-scope-definition-models-worth-having)).
- **No central authority holds complete models; the network is decentralized by design.**
- Standard P2P risks (churn, free-riding attempts, malicious peers serving bad data) are mitigated by erasure coding, verification, and contribution proofs.

### 16.1 Threat model (expanded in v2.0)

| Threat | Vector | Mitigation |
|---|---|---|
| Corrupted/poisoned fragments | malicious peer serves bad bytes | per-fragment hash verification on receipt ([Section 4.3](#4-core-storage-architecture)); attribution + scoring; erasure margins absorb bad sources |
| Eclipse / DHT poisoning | adversary isolates a peer's view of placements | DHT redundancy across disjoint routing paths; manifest signatures pin ground truth; bootstrap relays are coordination-only |
| Free-riding | consume without contributing | mandatory contribution gating, proof-of-storage, share-ratio accounting ([Section 10](#10-participation-reciprocity-and-access-control)) |
| Sybil identities | many fake identities to game placement or standing | waitlist invite-tree lineage + resource attestations; standing is earned by verifiable service |
| Churn storms | mass simultaneous leave reduces k-of-n margins | redundancy margins, repair loop, Tier A reserves ([Section 4.3](#4-core-storage-architecture)) |
| Metadata exposure | what a peer fetches reveals what it runs | fetches are content-hash fragments, not model names; DHT lookups can be proxied through one hop; a strict-privacy mode routes manifest lookups via relays; documented residual risk accepted |
| Traffic shaping / ISP | sustained upload throttling | protocol is QUIC (indistinguishable-class UDP traffic); egress shaping keeps seeding within polite bounds ([Section 6.6](#6-ultra-fast-feeding-for-high-performance-local-inference)) |
| Takedown pressure | publisher/rights-holder requests removal of an open model | curation governance removes items from the inclusion list and stops new placement; existing fragments decay through GC ([Section 4.4](#4-core-storage-architecture)) — documented honestly: a permissionless network cannot forcibly erase peers' local disks, same as any BitTorrent swarm |

### 16.2 Legal posture (honest)

- Only clearly-open-licensed models are ingested ([Section 2](#2-scope-definition-models-worth-having)); the ingestion gate checks license terms for redistribution.
- WeightSwarm stores and serves *weights*; it never executes model code server-side.
- Users remain responsible for license compliance in their jurisdiction; the client surfaces license references from manifests.
- The right-to-remove path is governance + decay, and its limits are stated, not hidden.

---

## 17. Completeness Audit (Final Review Matrix)

The final review question: *"Have we captured everything? Have we taken all into account?"* The audit below maps every concern raised across the entire design conversation — including the two "missing pieces" the final review named — to where it is now addressed, with status.

### 17.1 Design-conversation concerns → resolution

| Concern (from the full design history) | Where addressed | Status |
|---|---|---|
| Vision, principles, UX target | [Section 1](#1-vision-and-goals) | Design-complete (v1.0, preserved) |
| Scope: high-value-only inclusion/exclusion | [Section 2](#2-scope-definition-models-worth-having) | Design-complete; governance closed in v2.0 |
| Payload size estimate (PB-scale) | [Sections 2.3](#2-scope-definition-models-worth-having), [15.3](#15-performance-and-operational-characteristics) | Design-complete, arithmetic stated |
| Compression stack (bases+deltas, CDC dedup, lossless, quantization-first; exotic encodings rejected) | [Section 3](#3-compression-and-data-reduction-stack) | Design-complete (v1.0, preserved + pipeline) |
| Chunking, erasure coding, hierarchical redundancy, placement, DHT, rebalancing, ingestion | [Section 4](#4-core-storage-architecture) | Design-complete; parameters illustrative pending simulation |
| Integrity/content addressing | [Sections 4.3](#4-core-storage-architecture), [16](#16-security-integrity-and-legal-notes) | Design-complete |
| Live streaming, progressive loading, cache, zero-local mode, MoE vs dense | [Section 5](#5-live-streaming-and-direct-inference-layer) | Design-complete |
| Runtime integration (llama.cpp, vLLM, exllama, transformers) | [Section 5.2](#5-live-streaming-and-direct-inference-layer), [12](#12-client-design) | Design-complete; plugin engineering TBD ([Section 18](#18-implementation-roadmap)) |
| Instant swapping | [Section 5.3](#5-live-streaming-and-direct-inference-layer) | Design-complete |
| **Missing piece 1: local SSD/NVMe weight streaming — pressure? counter?** | [Section 7](#7-absorption-layer-i-local-ssd-and-nvme-weight-streaming) | **Closed in v2.0: not pressure — validation + technique source; absorbed** |
| **Missing piece 2: cluster/datacenter P2P weight transfer (RDMA etc.)** | [Section 8](#8-absorption-layer-ii-cluster-and-datacenter-p2p-weight-transfer) | **Closed in v2.0: techniques absorbed; assumptions rejected; LAN fast path added** |
| "Why work with neighbors when this replaces them" | [Section 9](#9-interop-doctrine-replaces-feeds-absorbs) | Closed in v2.0: doctrine stated |
| Reciprocity, proof-of-storage, anti-Sybil | [Section 10](#10-participation-reciprocity-and-access-control) | Design-complete; detail level = mechanism sketch (roadmap item) |
| Bootstrap via waitlist | [Section 11](#11-bootstrap-and-launch) | Design-complete; phased exit criteria added |
| Client design | [Section 12](#12-client-design) | Design-complete; concrete architecture added |
| **Rust vs Rattle (Rattle verified via web)** | [Section 13](#13-implementation-language-decision-rust-vs-rattle) | **Decided in v2.0: Rust + Rattle experimental track** |
| **Name appropriate/not taken (verified via web)** | [Section 14](#14-naming-review-and-final-decision) | **Decided in v2.0: WeightSwarm (ModelSwarm conflict found)** |
| Performance expectations and hard limits | [Section 15](#15-performance-and-operational-characteristics) | Design-complete; arithmetic added in v2.0 |
| Security/legal | [Section 16](#16-security-integrity-and-legal-notes) | Design-complete; threat model expanded |
| Related-work landscape ("nothing equivalent exists") | [Appendix A](#appendix-a-related-work-landscape-and-verification-status) | Preserved + web-verified annotations |
| **Speedup on all user types (v2.1 final question)** | [Section 15.6](#15-performance-and-operational-characteristics); [Section 6.9](#6-ultra-fast-feeding-for-high-performance-local-inference); companion inference design §3–§4 | **Closed in v2.1: three engines + wall-clock engines, mechanism-labeled** |
| Inference-layer component, API, repo layout | [Section 12.1](#12-client-design); [Section 5.2](#5-live-streaming-and-direct-inference-layer); companion `inference/DESIGN.md` | Closed in v2.1 (companion design) |
| Swarm telemetry + privacy contract (expert popularity, acceptance rates, perf profiles) | [Section 6.9](#6-ultra-fast-feeding-for-high-performance-local-inference); [Section 16.1](#16-security-integrity-and-legal-notes); companion §10 | Closed in v2.1 |
| **Inference-only users — locally-held models, no swarm distribution (v2.2 final review)** | [Section 5.5](#5-live-streaming-and-direct-inference-layer); companion §6.3 Mode C | **Closed in v2.2: local-model import + seeding credit + pure-local mode** |
| **Prefill asymmetry — prefetch chases the prefill cursor; generate-ahead hides decode misses (v2.2)** | [Section 6.3](#6-ultra-fast-feeding-for-high-performance-local-inference); companion §3.3 | Closed in v2.2 (research-grounded) |
| **Derived quantization — canonical packs, client-side variants (v2.2)** | [Section 3](#3-compression-and-data-reduction-stack) layer 4; companion §3.1 E1b | Closed in v2.2 |
| **MoE offloading/prefetch research canon — E3 grounding (v2.2)** | [Appendix D](#appendix-d-sources-and-references); companion Appendix B | Closed in v2.2 (cited) |
| **Exhaustive lever matrix — "is everything captured" (v2.2)** | Companion Appendix A | Closed in v2.2 |

### 17.2 Gaps found by the final review (not in v1.0) and closed in this document

| Gap | Closed by |
|---|---|
| NAT traversal / transport choice | [Section 4.2](#4-core-storage-architecture) |
| Curation governance (who computes the value score) | [Section 2.4](#2-scope-definition-models-worth-having) |
| Manifest format and signing | [Section 4.4](#4-core-storage-architecture) |
| Versioning and garbage collection | [Section 4.4](#4-core-storage-architecture) |
| Fragment repair and scrubbing | [Section 4.3](#4-core-storage-architecture) |
| Privacy of fetch patterns | [Section 16.1](#16-security-integrity-and-legal-notes) |
| Takedown/right-to-remove honesty | [Section 16.2](#16-security-integrity-and-legal-notes) |
| Quantitative targets and feasibility arithmetic | [Section 15](#15-performance-and-operational-characteristics) |
| Roadmap with exit criteria | [Section 18](#18-implementation-roadmap) |
| Speedup levers per user tier + measurement-network externality | [Section 6.9](#6-ultra-fast-feeding-for-high-performance-local-inference), [Section 15.6](#15-performance-and-operational-characteristics) (v2.1) |
| Inference layer as a separate repo component (`inference/`) | [Section 12.1](#12-client-design) + companion inference-layer design (v2.1) |

### 17.3 What remains (engineering, not conceptual — as concluded in the review)

- Exact peer-selection and congestion-control algorithms tuned for weight streaming.
- Precise cache policies and prefetch heuristics per model architecture (MoE vs dense).
- Concrete runtime plugins (llama.cpp, vLLM, etc.) with minimal overhead.
- Robust proof-of-storage + anti-Sybil details.
- Network-level prioritization so seeding never interferes with active inference feeds.
- Measurement and tuning under real consumer bandwidth variance.

**The design itself is complete and optimized for the stated goals. The remaining work is implementation, measurement, and iterative hardening — not missing conceptual pieces.** All of it is scheduled in [Section 18](#18-implementation-roadmap).

---

## 18. Implementation Roadmap

| Phase | Scope | Exit criteria |
|---|---|---|
| **0. Protocol spec + simulation** | Wire protocol, manifest format, erasure parameters, scheduling policy; discrete-event simulator with churn/link models from [Section 15.2](#15-performance-and-operational-characteristics) assumptions | simulated 20k-peer network sustains Tier margins through churn storms; TTFT targets met in simulation |
| **1. Core daemon (closed beta)** | Rust daemon: DHT, storage engine, QUIC fetch, reciprocity accounting; file-compatibility VFS mode; waitlist cohort launch with pre-seeded Tier A set | [Section 11.1](#11-bootstrap-and-launch) phase-1 criteria |
| **2. Native runtime plugins** | llama.cpp + vLLM native tensor-level provider; prefetch engine v1 (dense layer order + MoE routing stats); priority lanes end-to-end | TTFT/swap targets of [Section 15.5](#15-performance-and-operational-characteristics) on median links |
| **3. Open growth** | Public join with reciprocity gating; full tiered ingestion; repair/scrubbing autonomy; priority-seeder mode | phase-2/3 criteria of [Section 11.1](#11-bootstrap-and-launch) |
| **4. Hardening + scale** | Privacy strict-mode; LAN fast path; mobile/edge clients with adjusted expectations; Rattle experimental track evaluated for chunk-verify/RS-decode hot paths ([Section 13.3](#13-implementation-language-decision-rust-vs-rattle)) | sustained operation at 50k+ peers; measured, published metrics |

---
## 19. Summary of the Complete System

WeightSwarm (formerly Open Model Swarm / OMS) combines:

- **Aggressive but practical compression**: family clustering, base/delta hierarchy, tensor-level deduplication, specialized lossless ([Section 3](#3-compression-and-data-reduction-stack)).
- **Erasure-coded, content-addressed fragment swarm** with hierarchical redundancy, repair, and rebalancing ([Section 4](#4-core-storage-architecture)).
- **Mandatory reciprocity** enforced by proof-of-storage and access gating ([Section 10](#10-participation-reciprocity-and-access-control)).
- **Live on-demand streaming of weights directly into local inference engines** — inference itself stays local and high-performance; the network is optimized to keep up rather than become the bottleneck ([Sections 5](#5-live-streaming-and-direct-inference-layer), [6](#6-ultra-fast-feeding-for-high-performance-local-inference)).
- **Near-instant model swapping** via content-addressed manifests ([Section 5.3](#5-live-streaming-and-direct-inference-layer)).
- **Focus exclusively on high-value open models** rather than the entire hub long tail ([Section 2](#2-scope-definition-models-worth-having)).
- **Bootstrap via a coordinated waitlist of committed seeders** ([Section 11](#11-bootstrap-and-launch)).
- **Absorption, not interoperation, with the neighboring systems** ([Sections 7](#7-absorption-layer-i-local-ssd-and-nvme-weight-streaming)–[9](#9-interop-doctrine-replaces-feeds-absorbs)): the tiered-paging mechanics of local NVMe streaming runtimes and the load-time engineering of datacenter P2P loaders are built into the WeightSwarm client natively, while the systems themselves are replaced by the tier they used to serve.
- **Rust implementation**, with Rattle tracked as an experimental path for formally verifying the trust-critical hot paths ([Section 13](#13-implementation-language-decision-rust-vs-rattle)).
- **A verified-clear name**: WeightSwarm — the original name collided with the existing ModelSwarm project ([Section 14](#14-naming-review-and-final-decision)).
- **An inference layer that converts swarm assets into speed on every tier** (companion design, `inference/DESIGN.md`): the quant-ladder resident-config optimizer (E1, plus E1b derived variants), speculative-decoding auto-pairs (E2 — the one engine that speeds up fully resident models, 2–3× typical literature range), and MoE expert prefetch on swarm popularity priors (E3 — warm-start priors plus prefill-chasing, research-grounded mechanics), fed by the swarm's role as a measurement network ([Section 6.9](#6-ultra-fast-feeding-for-high-performance-local-inference); per-tier analysis in [Section 15.6](#15-performance-and-operational-characteristics)) — extended by v2.2 to **inference-only users** who import locally-held models into the same machinery and earn seeding credit for what they already hold ([Section 5.5](#5-live-streaming-and-direct-inference-layer)).

**The result**: a collective, live network in which no individual peer is required to store any full model of their choice; inference connects directly to the swarm; models are swapped on demand; the storage burden is distributed; participation is required for access; and every worthwhile open model is available to every contributor without anyone ever holding a complete copy.

This is the complete, finalized architecture. Nothing matching this end-to-end system exists today (verified December 2026; see [Appendix A](#appendix-a-related-work-landscape-and-verification-status)); the remaining work is implementation, measurement, and iterative hardening ([Section 18](#18-implementation-roadmap)) — not missing conceptual pieces ([Section 17](#17-completeness-audit-final-review-matrix)).

---

## Appendix A. Related Work Landscape and Verification Status

Nothing implements the full WeightSwarm design: filtered high-value open models only → aggressive compression + erasure-coded minimal-storage fragments → mandatory contribution/reciprocity → live on-demand weight streaming directly into local consumer inference engines → near-instant model swapping → explicit optimization to feed high-end local hardware at full speed with minimal overhead. What exists as of late December 2026, with verification status from the web checks performed for this final review:

**Verified in this review (December 2026 web search):**

| System | What it is | Relation to WeightSwarm |
|---|---|---|
| ModelSwarm (bitsocialnet; modelswarm.org) | Decentralized HF alternative; signed model releases on Bitsocial; weights over BitTorrent (idea stage) | Download-the-whole-model torrent distribution; name conflict forced our rename; not streaming-into-inference |
| Planula (planula.dev) | "Open-weight AI models, distributed by swarm. Signed manifests, BitTorrent v2, zero-copy landing into the tools you already run" | Closest in spirit among existing projects; still BitTorrent-style acquisition (download then run), not erasure-coded minimal-storage live streaming with reciprocity |
| NVIDIA Model Express (ai-dynamo/modelexpress; Dynamo docs) | Model distribution/caching for Kubernetes GPU clusters; vLLM integration | Datacenter weight distribution, trusted fabric; absorbed techniques ([Section 8](#8-absorption-layer-ii-cluster-and-datacenter-p2p-weight-transfer)) |
| Dragonfly (CNCF; v2.5.0) | P2P file distribution with native `hf://` / `modelscope://` protocols; reported ~99.5% model-hub origin-traffic reduction | Efficient distribution of full artifacts between trusted nodes; cluster-scale, not consumer streaming-inference |
| llama.cpp MoE SSD streaming (discussion #27149; RAM+disk MoE cache; mmap in src/llama-mmap.cpp) | Streams only active expert weights from NVMe per token; runs MoE models larger than RAM | Local tier of the same pipeline; requires the full model on disk; absorbed ([Section 7](#7-absorption-layer-i-local-ssd-and-nvme-weight-streaming)) |
| Anthropic Rattle (GitHub, Dec 17 2026) | Rust-like dependently-typed language for formally verified code; research preview, unmaintained, unaudited | Language-choice input ([Section 13](#13-implementation-language-decision-rust-vs-rattle)) |
| dcherrera's TensorSwarm + r/LocalLLaMA "bittorrent for open weights" initiative | P2P model-weight sharing verified against publisher hashes; community momentum for open-weights-over-P2P | Confirms the ecosystem trend toward swarm weight distribution; none is streaming-into-inference with reciprocity; also the naming-collision data point |

**Known-real from established record (not re-verified this session):** BitTorrent/WebTorrent magnet distribution patterns; Petals-style layer-split distributed inference; Xet-style content-defined chunk deduplication; ZipNN-style lossless weight compression; ktransformers-style CPU+GPU MoE offload; vLLM CPU-offload modes; exllamav2; GGUF ecosystem and Unsloth/community quants.

**As-reported from the prior landscape research (names not independently verified in this review — re-verify before external publication):** PirateFace, OpenFace, NostrFace, Bit Face, drforbin.ai indexes, Local Code, neurostream, TensorRT weight streaming mode details, mesh-llm, Diffuse, LocalAI P2P modes, HyperCluster, CacheFS, NCCLBack, R-Fork, RDMA-based peer-GPU weight loading systems. These describe real *categories* (torrent-based model distribution; distributed-inference compute splitting; cluster-scale weight transfer), but the specific project names should be treated as unconfirmed labels pending re-verification.

**Category map (what exists vs what WeightSwarm adds):**

| Category | Exists today | WeightSwarm's delta |
|---|---|---|
| Full-model torrent/magnet distribution | Yes (multiple projects, verified and as-reported) | erasure-coded fragments so no peer holds a full model; live streaming instead of download-then-run; reciprocity required |
| Local NVMe→VRAM weight streaming | Yes (verified llama.cpp MoE streaming) | network becomes the tier below NVMe; no full model on disk required |
| Cluster P2P weight loading (RDMA, trusted fabrics) | Yes (verified Model Express, Dragonfly) | same techniques on trustless WAN for consumers, with verification and contribution economics |
| Distributed inference compute (layer-split, mesh) | Yes | deliberately out of scope; inference stays local ([Section 1.3](#1-vision-and-goals)) |
| **Weights-only swarm streaming into local inference with mandatory reciprocity and instant swap** | **No — nothing ships this end-to-end** | **this design** |

---

## Appendix B. Glossary

| Term | Definition |
|---|---|
| Manifest | Signed document mapping a model's root hash → architecture metadata → tensor table → ordered chunk list → base/delta references → license reference |
| Chunk | Content-addressed block of weight bytes (64 KB–1 MB, content-defined boundaries) |
| Fragment | Erasure-coded piece of a chunk; any k of n fragments reconstruct the chunk |
| Tier A/B/C | Redundancy classes: foundation/top models (2.0×), secondary popular (1.5×), valuable-cold tail (1.2×) |
| Value score | Rolling 30-day popularity metric gating inclusion and ingestion priority ([Section 2.4](#2-scope-definition-models-worth-having)) |
| Weight provider | The client API through which a runtime requests tensors/layers/experts by content hash |
| L1–L4 | Cache tiers: VRAM / RAM / NVMe cache / swarm |
| TTFT | Time-to-first-token; north-star metric ([Section 6.7](#6-ultra-fast-feeding-for-high-performance-local-inference)) |
| Materialization | Streaming a model fully into local cache (contrast with progressive/partial use) |
| Priority lanes | Weighted fair-queue classes: inference fetch → prefetch → background replication/repair → seeding |
| Proof-of-storage | Randomized challenges proving a peer actually holds the fragments it claims |
| Share ratio | Served-vs-consumed bytes over a rolling window; gates service class |
| Zero-copy path | Network buffer → cache → runtime tensor handoff without intermediate copies |
| CDC | Content-defined chunking (cut points derived from data content, enabling cross-model dedup) |
| Reciprocity | The economic foundation: no contribution, no access |
| Priority seeder | Optional client mode for waitlist members committing higher resources |

---

## Appendix C. Open Engineering Questions

1. Final peer-scoring formula (RTT vs sustained bandwidth vs reliability weighting) — Phase 0 simulation output.
2. Prefetch heuristics per architecture family (dense layer-order lookahead depth; MoE routing-statistics window) — Phase 2.
3. Proof-of-storage challenge frequency vs overhead trade-off — Phase 1.
4. Erasure parameters per tier under measured churn distributions (illustrative k/n in [Section 4.1](#4-core-storage-architecture) are starting points) — Phase 0.
5. Manifest-announcement gossip vs DHT publish cadence for new-model ingestion latency — Phase 1.
6. Cache admission policy details (pinning thresholds, predictive admission window) — Phase 2.
7. Anonymized swarm-level expert-popularity aggregates: privacy mechanism and usefulness for MoE prefetch — Phase 2/4.
8. Rattle experimental track: port chunk-verify + RS-decode when the toolchain stabilizes; measure against Rust baseline — Phase 4.
9. Mobile/edge client: contribution expectations and adjusted service classes — Phase 4.
10. GC/repair traffic budget under worst-case churn — Phase 3 drill.

---

## Appendix D. Sources and References

Web-verified sources used in this final review (accessed December 2026):

**Rattle (Anthropic):**
- The Next Web — "Anthropic releases Rattle, a language for proving code down to the bytes" — https://thenextweb.com/news/anthropic-rattle-programming-language-formal-verification
- MLQ.ai — "Anthropic's Rattle passes 10,000 stars as a developer finds parser gaps" (Dec 18, 2026) — https://mlq.ai/news/anthropic-open-sources-rattle-a-rust-like-language-for-verified-code
- MindStudio blog — "What Is Rattle? Anthropic's Formally Verified Programming Language" — https://www.mindstudio.ai/blog/anthropic-rattle-verified-programming-language
- Medium (JIN) — "Anthropic's Rattle: When AI Can Write the Code, Who Proves It's Correct?" — https://jinlow.medium.com/anthropics-rattle-when-ai-can-write-the-code-who-proves-it-s-correct-31180a1186be

**ModelSwarm (naming conflict):**
- GitHub — bitsocialnet/modelswarm — "A decentralized Hugging Face alternative: signed model releases on Bitsocial, weights over BitTorrent (idea stage)" — https://github.com/bitsocialnet/modelswarm
- ModelSwarm — https://modelswarm.org

**Planula:**
- Planula — "Open-weight AI models, distributed by swarm. Signed manifests, BitTorrent v2, zero-copy landing into the tools you already run." — https://planula.dev/docs/reference/02-trust-and-manifests

**Cluster/datacenter weight transfer:**
- CNCF blog (Apr 6, 2026) — "Peer-to-Peer acceleration for AI model distribution with Dragonfly" — https://www.cncf.io/blog/2026/04/06/peer-to-peer-acceleration-for-ai-model-distribution-with-dragonfly
- ASCII — "Dragonfly Adds Native Hugging Face and ModelScope Protocol" (v2.5.0, hf:// protocol, 99.5% origin-traffic reduction) — https://ascii.co.uk/news/article/news-20260408-0cf7ab39/dragonfly-adds-native-hugging-face-and-modelscope-protocol-s
- GitHub — ai-dynamo/modelexpress — https://github.com/ai-dynamo/modelexpress
- NVIDIA Dynamo docs — Model Express / model caching — https://docs.nvidia.com/dynamo/v1.4.2/kubernetes/model-deployment/model-loading/model-caching

**Local NVMe streaming:**
- llama.cpp discussion — "Expert-Aware SSD Streaming for MoE Models on Memory-constrained devices" (#27149) — https://github.com/ggml-org/llama.cpp/discussions/27149
- llama.cpp MoE cache (RAM + disk) and mmap patterns (src/llama-mmap.cpp) — as surfaced in llama.cpp discussions

**Naming checks:**
- TensorSwarm (robot-swarm RL framework) — https://github.com/TensorSwarm/TensorSwarm
- dcherrera TensorSwarm ("decentralized peer-to-peer model-weight sharing, verified against the publisher's original hashes") via r/LocalLLaMA — "Looking for people to join me in an open source initiative. Basically bittorrent but catering to open weights"
- ModelHive — https://modelhive.ai
- OpenFlock — openflock.net and unrelated app/store listings
- WeightSwarm — no software product found in December 2026 searches (only unrelated academic "weight swarm" optimization-literature noise)

**Speculative decoding and MoE routing (v2.1 speedup grounding):**
- AWS ML blog (Mar 2026) — "P-EAGLE: Faster LLM Inference with Parallel Speculative Decoding in vLLM" — states "EAGLE achieves 2–3× speedups over standard autoregressive decoding" — https://aws.amazon.com/blogs/machine-learning/p-eagle-faster-llm-inference-with-parallel-speculative-decoding-in-vllm
- EAGLE-3 paper (arXiv 2503.01840) — "EAGLE-3 achieves a speedup ratio up to 6.5x" — https://arxiv.org/html/2503.01840v1
- Red Hat Developers (Jul 2025) — "Fly Eagle(3) fly: Faster inference with vLLM & speculative decoding" — up to 2.5× — https://developers.redhat.com/articles/2025/07/01/fly-eagle3-fly-faster-inference-vllm-speculative-decoding
- AWS ML blog — "Achieve ~2x speed-up in LLM inference with Medusa-1 on Amazon SageMaker AI" (Medusa-2 reported 2.8×) — https://aws.amazon.com/blogs/machine-learning/achieve-2x-speed-up-in-llm-inference-with-medusa-1-on-amazon-sagemaker-ai
- FasterDecoding/Medusa (GitHub) — "approximately a 2x speed increase" — https://github.com/FasterDecoding/Medusa
- MoE routing imbalance (hot experts): "Load Balancing An Imbalanced Mixture-of-Experts" (OpenReview) and "From Score Distributions to Balance: Plug-and-Play Mixture-of-Experts Routing" (arXiv 2510.03293) — https://openreview.net/pdf/df3572b2350d8ecc1bd0af62d2120617234b8408.pdf — https://arxiv.org/html/2510.03293v1

**MoE expert offloading and prefetch research (v2.2 — E3 grounding):**
- ProMoE — "ProMoE: Fast MoE-based LLM Serving using Proactive Caching" (arXiv 2410.22134; Song et al., 2024) — hidden-state-driven proactive expert prefetch; average 2.20× (up to 3.21×) prefill and 2.07× (up to 5.02×) decode speedups over existing offloading solutions — https://arxiv.org/abs/2410.22134
- Pre-gated MoE — "Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference" (arXiv 2308.12066; Hwang et al., 2023) — cross-layer routing prediction overlapped with compute — https://arxiv.org/abs/2308.12066
- AdapMoE — "AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE Inference" (arXiv 2408.10284; Zhong et al., 2024; ACM MM 2024) — cross-layer prefetching plus adaptive cache allocation on edge devices — https://arxiv.org/abs/2408.10284
- PowerInfer-2 — "PowerInfer-2: Fast Large Language Model Inference on a Smartphone" (arXiv 2406.06282; Xue et al., 2024) — 47B-class MoE served on a smartphone at a reported 11.68 tokens/s via sparsity and SSD weight pipelines; the mobile extreme of tiered-weights streaming ([Section 7](#7-absorption-layer-i-local-ssd-and-nvme-weight-streaming) absorption kin) — https://arxiv.org/abs/2406.06282
- Mixtral-offloading — dvmazur/mixtral-offloading (GitHub) and Eliseev & Mazur, "Fast Inference of Mixture-of-Experts Language Models with Offloading" (arXiv 2312.17238) — per-expert LRU offload with HQQ mixed quantization; the passive-offloading baseline class — https://github.com/dvmazur/mixtral-offloading — https://arxiv.org/abs/2312.17238
- 2026 continuation — APEX, "Adaptive Expert Prefetching for Memory-Efficient Edge MoE Inference" (arXiv 2608.11688); DoMoE, "Domain-Aware Semantic Expert Prediction for Efficient MoE Inference Under Expert Offloading" (IJCAI 2026); Fate, cross-layer gate prediction (arXiv 2502.12224); MoE-Beyond, learned expert-activation prediction (arXiv 2508.17137) — an active line converging on exactly the E3 mechanism stack

**Ecosystem trend:**
- toknow.ai — "BitTorrent for AI: Model Weights Are Now Moving as Torrents" — https://toknow.ai/posts/bittorrent-for-ai-p2p-model-weights
- r/LocalLLaMA — open-weights-over-BitTorrent community initiatives

Verification caveat: project names marked "as-reported" in [Appendix A](#appendix-a-related-work-landscape-and-verification-status) were part of the earlier landscape research and were not independently re-verified in this review; treat them as unconfirmed labels until checked. All quantitative values in [Section 15](#15-performance-and-operational-characteristics) are illustrative, assumption-stated estimates computed for this document, not measurements.

---

*WeightSwarm v2.0 — finalized design, December 2026. Private conceptual design; all trademarks belong to their respective owners; naming adoption requires the pre-publication checklist in [Section 14.3](#14-naming-review-and-final-decision).*
