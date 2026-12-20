# WeightSwarm — Full Technical Documentation

**Live, decentralized P2P network for high-value open model weights, streamed directly into local inference engines**

**Formerly: Open Model Swarm (OMS) — renamed in v2.0 (see [Section 14](#14-naming-review-and-final-decision))**

| | |
|---|---|
| **Version** | 2.0 — Finalized Design |
| **Date** | December 2026 |
| **Status** | Private conceptual design; architecture complete and finalized |
| **Implementation language** | Rust, with an optional Rattle experimental track (see [Section 13](#13-implementation-language-decision-rust-vs-rattle)) |
| **Deliverable of this document** | The complete, self-contained technical record of the entire system: everything from v1.0, the final review, the two absorption layers, the language decision, and the naming decision — nothing omitted |

---

## 0. Document Status and Change Log

This document is the single source of truth for the project. It supersedes the v1.0 draft ("Open Model Swarm — Live, decentralized P2P network for high-value open models") in full. Every requirement, principle, section, and open item from all prior iterations in this design conversation is captured here; the completeness audit in [Section 17](#17-completeness-audit-final-review-matrix) maps each of them to the section that now carries it.

### 0.1 Version history

| Version | Date | Change |
|---|---|---|
| 1.0 | December 2026 | Original finalized design: vision, scope, compression stack, storage architecture, streaming + direct inference layer, reciprocity, bootstrap, client design, performance characteristics, security notes, summary |
| 1.0 addendum | December 2026 | Clarified scope: only the *weights* are decentralized; inference stays fully local. Added the ultra-fast feeding engineering layer. Added the related-work landscape ("what exists, what does not") and confirmation that no equivalent end-to-end system has shipped |
| **2.0 (this document)** | December 2026 | Final review and consolidation. New in v2.0: (1) **Absorption Layer I** — analysis of local SSD/NVMe weight streaming and the techniques WeightSwarm absorbs from it ([Section 7](#7-absorption-layer-i-local-ssd-and-nvme-weight-streaming)); (2) **Absorption Layer II** — analysis of cluster/datacenter P2P weight transfer and the techniques absorbed ([Section 8](#8-absorption-layer-ii-cluster-and-datacenter-p2p-weight-transfer)); (3) the **interop doctrine** — what WeightSwarm replaces, what it feeds, what it absorbs ([Section 9](#9-interop-doctrine-replaces-feeds-absorbs)); (4) the **implementation language decision — Rust vs. Rattle**, including web-verified facts about Anthropic's Rattle release ([Section 13](#13-implementation-language-decision-rust-vs-rattle)); (5) the **naming review and final decision** — ModelSwarm is a real existing project, so the system is renamed WeightSwarm ([Section 14](#14-naming-review-and-final-decision)); (6) quantitative **feasibility arithmetic** and target metrics ([Section 15](#15-performance-and-operational-characteristics)); (7) an expanded **threat model** ([Section 16](#16-security-integrity-and-legal-notes)); (8) the **completeness audit matrix** answering "have we captured everything / have we taken all into account" ([Section 17](#17-completeness-audit-final-review-matrix)); (9) the **implementation roadmap** for the remaining engineering layer ([Section 18](#18-implementation-roadmap)); (10) gaps found during final review and closed in this document: NAT traversal and transport, curation governance, manifest signing, versioning and garbage collection, fragment repair and scrubbing, privacy of fetch patterns, and success metrics |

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

The effective unique payload after compression is orders of magnitude smaller than the full Hugging Face catalog: **multi-hundred PB → low single-digit PB range** for a practical high-coverage set (illustrative budget used throughout this document: ~2.5 PB unique post-compression bytes, ~4 PB stored after erasure-coding redundancy; see [Section 15.4](#15-performance-and-operational-characteristics) for the arithmetic).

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
4. **Selective quantization preference.** Popular GGUF / low-precision packs are treated as first-class objects. Full-precision versions exist as higher-cost variants when demanded.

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
