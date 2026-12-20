# WeightSwarm Inference Layer — Technical Design

**The runtime-side half of WeightSwarm: converts swarm-fed weights and swarm knowledge into measured inference speed on every user tier — low-end and high-end.**

| | |
|---|---|
| **Version** | 1.1 — Finalized Design |
| **Date** | December 2026 |
| **In-repo location** | This document lives at `inference/DESIGN.md` in the WeightSwarm repository |
| **Companion document** | *WeightSwarm — Full Technical Documentation v2.2* (the "main doc"): network, storage, compression, reciprocity. This document covers the `inference/` component only |
| **Status** | Private conceptual design; specifies the component that turns the main doc's weight-provider into an acceleration layer |

**Version history:** **1.0** (December 2026) — initial finalized design: engines E1–E3 and W1–W3, tier analysis, integration modes, C ABI, telemetry/privacy, playbooks, measurement plan. **1.1** (December 2026) — final full-possibility review: **local-model import mode** for inference-only users (§6.3 Mode C); **prefill-chasing prefetch and generate-ahead decode** mechanics in E3, research-grounded (§3.3); **derived-quantization variants** in E1 (E1b, §3.1); LoRA/adapter hot-swap clarification in W2 (§3.5); sharpened LAN shared-L3 cache (§3.6); import tier row (§4); honest limits 7–8 and OQ-7/OQ-8 (§12, §14); the exhaustive **acceleration-lever matrix** (Appendix A) and **research grounding** for E3 (Appendix B).

---

## Table of contents

- [1. Role and Thesis](#1-role-and-thesis)
- [2. Non-Goals](#2-non-goals)
- [3. The Speedup Engines](#3-the-speedup-engines)
- [4. Speedup Analysis by User Tier](#4-speedup-analysis-by-user-tier)
- [5. Architecture and Repo Layout](#5-architecture-and-repo-layout)
- [6. Integration Modes and API](#6-integration-modes-and-api)
- [7. Session Orchestration](#7-session-orchestration)
- [8. Low-End Playbook](#8-low-end-playbook)
- [9. High-End Playbook](#9-high-end-playbook)
- [10. Swarm Telemetry and Privacy](#10-swarm-telemetry-and-privacy)
- [11. Performance Targets and Measurement Plan](#11-performance-targets-and-measurement-plan)
- [12. Honest Limits](#12-honest-limits)
- [13. Roadmap Tie-In](#13-roadmap-tie-in)
- [14. Open Questions](#14-open-questions)
- [Appendix A. The Complete Acceleration Lever Matrix](#appendix-a-the-complete-acceleration-lever-matrix)
- [Appendix B. Research Grounding](#appendix-b-research-grounding)

---

## 1. Role and Thesis

The main doc (§5–§6) defines WeightSwarm's network as a **weight provider**: runtimes request tensors by content hash and the client streams them, multi-peer, zero-copy, prefetching ahead of the compute cursor. This document specifies the other half — the component in `inference/` that sits between the swarm and the runtime and **converts swarm assets into measured speed**.

### 1.1 The question this document answers

From the final design review: *"Can we now have it feed into a way where it can speed up on all user types, low and high end — not just the catalog?"*

The honest answer, established in the main doc and refined here:

1. **The feed itself cannot accelerate a fully resident dense model's decode loop.** Once weights are in VRAM/RAM, tokens/second is hardware-bound and the network never touches the hot loop. No honest design claims otherwise.
2. **But speedup for every tier comes from what the swarm uniquely *knows* and uniquely *enables* — and those levers work even on resident models:**

- **E1 — every quantization variant is instantly available** (catalog object, pointer swap) → the resident-config optimizer guarantees the model always runs *fully resident* at the best fidelity that fits (a fully resident Q4 beats a thrashing Q6 every time);
- **E2 — every speculative-decoding pair is instantly available** (draft models and draft heads are just weights, published as catalog artifacts) → auto-attached speculative decoding delivers 2–3× typical literature-range tok/s speedups *even on fully resident models*;
- **E3 — population-scale routing statistics** (anonymized, aggregated expert-popularity and pair-acceptance telemetry) → prefetch priors no isolated local user can have, warming the MoE expert head before the first token, amortizing everyone's cold start.

Plus three wall-clock engines that compound at the human level: **W1** parallel multi-peer materialization, **W2** family-delta swaps, **W3** predictive orchestration (negative load time).

And the whole stack applies **even to users who never adopt swarm distribution**: locally-held models import into the same content-addressed machinery (§6.3 Mode C), gaining the advisor, the solver, and — each opt-in — the swarm complements, while the importer's existing library earns seeding credit.

### 1.2 The one-sentence thesis

> The swarm is not only a storage layer; it is a **measurement network**. The inference layer uses the catalog (E1, E2, W1–W3) and the population telemetry (E3) to make every user's inference faster than the same hardware running alone — low-end users gain workloads they could not run at all, mid-tier users gain resident-optimal configs and speculative pairs, and high-end users gain full-rate load, instant swaps, and speculative speedups on models that were already fast.

---

## 2. Non-Goals

Unchanged scope discipline from the main doc:

- **No remote inference compute.** No layer-splitting, no prompt routing across peers, no remote token generation. Inference stays local (main doc §1.3).
- **KV cache is out of scope.** WeightSwarm ships weights; KV cache generation, sizing, and quantization remain the runtime's job (noted as a future integration surface only).
- **Not a new inference engine (v1).** Phase 1–2 integrates into existing runtimes (llama.cpp first, then vLLM/transformers/exllama). A swarm-native runtime fork is a Phase 4 option, not a prerequisite.
- **No mid-session fidelity swapping as a promised feature.** Upgrading a model's quantization mid-generation risks output incoherence at the boundary; the v1 fidelity-upgrade path is a session restart (open question OQ-2 tracks continuous variants).
- **No speedup claims without labels.** Every figure in this document is marked *literature-range*, *estimate*, or *target* until Phase 2 measures it.
- **Local-model import never uploads user files.** Import decomposes a locally-held model inside the client's own cache graph (§6.3); nothing leaves the machine unless the user opts into seeding chunks that already exist in the swarm.

---

## 3. The Speedup Engines

### 3.1 E1 — Quant-ladder resident-config optimizer

**Rule: the best quant is the one that doesn't page.** A model that fits entirely in (VRAM + budgeted RAM) at Q4 runs faster than the same model at Q6 oversubscribed onto disk/swap — always, on every tier, because stall-free beats higher precision per weight.

The optimizer computes, **without downloading anything** (manifests are tiny — main doc §4.4 carries tensor tables for every variant):

- resident budget = VRAM + RAM budget − activations − KV headroom − OS reserve;
- for each available variant (Q2…Q8 GGUF-class packs, per-tensor mixed-precision layouts, FP8/BF16 where exposed): does it fit resident?
- pick max fidelity that fits; if nothing fits (dense) → recommend the largest model class that fits, or MoE expert-streaming mode (§8);
- mixed precision: per-tensor quant mixes (attention/embeddings higher, MLP lower) sized to the budget boundary.
- **derived variants (v1.1, E1b)**: where the family's canonical object is high-precision (FP16/BF16/Q8), the client can *derive* the target pack locally — quantization is cheap compute (dtype conversion plus per-block scale search), so one canonical artifact yields any point on the ladder at minutes of CPU/GPU time instead of a per-variant download. The solver weighs *fetch-published-pack* vs *derive-from-cached-canonical* vs *already-resident* per session; derivation wins when the exact bit-width needed is not published or when the canonical pack is already pinned (e.g., after a fidelity-escalation session). Derived packs stay cache-local by default (not re-published), preserving the catalog's storage economy.

**Why the swarm is required for this:** a local-only user has the variants their disk happens to hold — usually one. The swarm holds the full ladder as first-class objects (main doc §3, layer 4), and switching variant is a manifest pointer change (main doc §5.3), not a re-download. The optimizer can also *escalate fidelity* per session when the cache already holds the bigger pack.

### 3.2 E2 — Speculative-decoding auto-pairs

Draft models and draft heads (EAGLE-class, Medusa-class, P-EAGLE parallel drafters) are **published as separate weight artifacts** — exactly the kind of object the swarm catalogs. The inference layer auto-attaches the best available pair for the user's target model:

- pair selection from swarm telemetry: measured acceptance rates per (target, draft/head, quant, task-class) aggregate (§10);
- the draft and head stream like any weights — small (0.1–2 GB class), so they materialize in seconds and pin permanently;
- drafts are Tier-A-adjacent small objects: high utility, tiny bytes — ideal swarm citizens (main doc §2.1: "high-utility small models").

**Grounded speedup ranges (literature, acceptance-dependent; Phase 2 measures our field rates):**

- EAGLE-class: **2–3× typical over standard autoregressive decoding** (AWS/SageMaker and Red Hat/vLLM deployments); EAGLE-3 reports **up to 6.5×** in the paper's benchmarks; Medusa-class: **~2× (Medusa-1 ~2.2×), Medusa-2 2.8×** reported by the projects.
- These speedups apply to *resident* models — this is the engine that answers "speed up a fully resident model" honestly.

**Synergy with E3 (the novel part):** the draft model predicts the next K tokens → those tokens imply which **experts the target's router will select** → the prefetcher stages those experts before the target verifies the speculative branch. Speculative decoding doubles as **routing lookahead** for oversubscribed MoE (§9.3).

### 3.3 E3 — MoE expert prefetch on swarm popularity priors

MoE routing is measurably imbalanced (hot-expert concentration is established literature). Two facts make the swarm uniquely powerful here:

1. **The Zipf head is shared across users.** For a given (model, task-class), most tokens route through a small hot set of experts. The swarm aggregates anonymized expert-popularity histograms (§10) — every new user gets the prior **on day one, before their first token**, instead of learning it over a cold session.
2. **Local routing stats take over mid-session.** The prior warms L2/L3 with the head; the live router's actual choices refine the prefetch set as the session runs.
3. **Prediction chases the cursor — the prefill asymmetry (v1.1).** Router decisions depend on hidden states, so future routing cannot be known before preceding tokens compute; it does not need to be. Three mechanics make chasing the cursor sufficient:
   - **Prefill is compute-heavy per token** (batched matmuls across the whole prompt), so per-token wall time is milliseconds-to-tens-of-milliseconds and the streaming tier has *more slack to keep up during prefill than during decode*. As each layer's routing is decided token-by-token, the advisor stages that layer's next-likely experts while prefill still crunches earlier positions — the prefetch pipeline chases the prefill cursor instead of racing it. ProMoE reports exactly this effect: hidden-state-driven prefetch averages **2.20× prefill / 2.07× decode** (up to 3.21× / 5.02×) over existing offloading solutions, and attributes the larger prefill gains to longer per-token computation giving the prefetcher more time (Appendix B).
   - **Cross-layer lookahead**: layer L's hidden states predict layer L+1's expert choices (Pre-gated MoE; Fate; AdapMoE adds adaptive cache allocation) — a runtime-side signal that combines with the swarm prior, each covering the other's blind spot.
   - **Decode hides latency by batching**: decode is fast per token, so on oversubscribed MoE the advisor requests *generate-ahead* (draft/verify batches of N tokens, or serving the next request while misses resolve) where the runtime allows — per-token misses become amortized ones. Not a repeal of the main doc §15.2 bound; a latency-hiding schedule on top of it.

Effect: for oversubscribed MoE (weights bigger than VRAM+RAM — the low-end jackpot and the high-end giant-MoE case), stall rate drops vs naive offload. *Estimate: 1.2–3× fewer stalls vs blind mmap offload (design estimate; Phase 2 benchmark).* Never presented as a network-fed decode replacement — the bound math of main doc §15.2 stands; this engine *reduces how often that bound is hit*.

### 3.4 W1 — Parallel materialization (wall-clock)

Multi-peer aggregate bandwidth routinely beats a single throttled HTTPS origin (and erasure coding means stragglers are cancelled, not waited on). *Estimate: 5–10× vs single-source download on well-connected peers (Phase 2 measures).* This is load-time and first-materialization speedup, not tok/s.

### 3.5 W2 — Family-delta swaps (wall-clock)

Sibling fine-tunes differ by deltas (main doc §3, layer 1). Swapping fine-tune→fine-tune within a family fetches only differing chunks — seconds, vs re-acquiring tens of GB. **LoRA/adapter swaps are the fast path**: adapters are additive by construction and tiny (MB-scale), so mid-session attach/detach is semantically clean — a workflow can hold one base resident and hot-swap task adapters per request. This is deliberately unlike mid-session *fidelity* swaps (OQ-2): adapters change the model's task, not its numerical identity, so boundary incoherence is not the risk it is for quant swaps.

### 3.6 W3 — Predictive orchestration / negative load time (wall-clock)

The orchestrator (§7) learns the user's workflow rhythm (locally; never exported) and pre-materializes the *next* model before the user asks. Multi-model sessions (router → coder → verifier; target + draft) become a pinned resident *set* with priority lanes. LAN peers share cache via the LAN fast path (main doc §8.3): two machines in one household present a **shared L3** — a miss on machine A is served from B's disk at LAN wire speed before it ever touches the WAN swarm, effectively enlarging both caches by the other's hot sets. Net effect: load time paid while you are still typing — "negative load time" is the honest upper bound of this engine.

---

## 4. Speedup Analysis by User Tier

The direct answer to the design review's question, mechanism by mechanism. Status labels: **[L]** literature-range (cited), **[E]** engineering estimate (Phase 2 to measure), **[T]** design target.

| Tier | Hardware (typical) | What speeds up | Engine | Effect | Label |
|---|---|---|---|---|---|
| **Low-end** | 4–16 GB RAM, iGPU or ≤8 GB VRAM, 100–500 Mbps | Run 30–70B-class models **at all** (previously impossible) | E1 quant ladder + E3 expert streaming | new capability | [T] |
| | | MoE oversubscribed stall reduction | E3 priors | 1.2–3× fewer stalls vs naive offload | [E] |
| | | First-token arrival on big models | E1 prompt-shape prefetch (main doc §6.3) | minutes vs impossible | [E] |
| | | Small-model workflows (router+small coder) | W3 pinned set | zero switch latency | [T] |
| **Mid-tier** | 16–32 GB RAM, 8–16 GB VRAM, 500 Mbps–1 Gbps | Resident-optimal quant guaranteed | E1 | avoids silent thrash of mis-sized quants | [T] |
| | | **tok/s on resident models** | E2 speculative pairs | 2–3× typical (up to 6.5× reported) | [L] |
| | | Model acquisition / first materialization | W1 | 5–10× vs single source | [E] |
| | | Fine-tune → fine-tune iteration | W2 delta swaps | seconds vs ~40 GB re-acquisition | [E] |
| | | Big-MoE (120–210 GB class) usable with expert streaming | E3 + E1 | new capability, bounded stalls | [T] |
| **High-end** | 64+ GB RAM, multi-GPU, 1–10 Gbps | Speculative speedups on already-fast models | E2 | 2–3× typical | [L] |
| | | Giant MoE (400B+ class) oversubscribed decode | E3 + E2 routing lookahead | stall-bound → partial-bound | [E] |
| | | Swap idle-window (GPU idle during model change) | §7 swap pipeline | minutes → seconds | [E] |
| | | Multi-GPU pipelined load | W1 + §9.2 | both cards fed concurrently, ordered by placement | [E] |
| | | Catalog breadth on bounded disk | all | every worthwhile model, no 40–200 GB files | [T] |
| **Import-only** (locally-held model, §6.3) | any of the above, model already on disk | Supervised local streaming (advisor prefetch vs blind readahead); derived variants; optional complements — pairs, priors, sibling deltas | E1b + E3 live stats; optional E2, E3 priors, W2 | advisor beats blind offload [E]; complements as rows above | [E] |

**What does NOT speed up (same honesty as the main doc):** a fully resident dense model without any available speculative pair decodes at hardware rate — no network, cache, or prefetch changes that. Cold first-materialization on slow links is bounded by link math (main doc §15.2). KV cache pressure is untouched (out of scope). Estimates above are unlabeled nowhere: every row carries its label.

---
## 5. Architecture and Repo Layout

### 5.1 Components

```mermaid
flowchart TD
    subgraph INF["inference/  (this design)"]
        ORC["ws-infer<br/>session orchestrator<br/>priority lanes, swap pipeline"]
        CFG["config optimizer<br/>resident-config solver<br/>(quant ladder, pair picker)"]
        PFH["prefetch advisor<br/>E3 priors + routing lookahead"]
        VFS["VFS shim<br/>file-compat mode"]
        BND["bindings/ (FFI)<br/>C ABI - PyO3 - plugin adapters"]
    end
    subgraph CORE["ws-core / ws-stream / ws-provider (main doc §12.1)"]
        STREAM["streaming provider<br/>fetch - cache L1-L4 - zero-copy"]
        STORE["DHT - fragments - reciprocity"]
    end
    SW["WeightSwarm network"]
    RT["runtime: llama.cpp / vLLM / exllama / transformers"]
    RT <-->|"native weight-provider API / mmap"| BND
    BND <--> ORC
    ORC <--> CFG
    ORC <--> PFH
    BND <--> VFS
    ORC <--> STREAM
    PFH <--> STREAM
    STREAM <--> STORE
    STORE <--> SW
    ORC <-.->|"telemetry aggregates (k-anonymized)"| SW
```

| Component | Role |
|---|---|
| `ws-infer` (orchestrator) | sessions, priority lanes, swap pipeline, predictive next-model, pinned resident sets |
| config optimizer | E1 solver (variant + mixed-precision + pair selection from manifests and telemetry) |
| prefetch advisor | E3: consumes swarm popularity priors, live router stats, draft-token routing lookahead; emits prefetch hints to the stream layer |
| VFS shim | file-compatibility mode for mmap-style runtimes (transition only, main doc §5.2) |
| bindings | C ABI (llama.cpp/exllama), PyO3 (transformers/vLLM), plugin adapters |

### 5.2 Repo layout

```
weightswarm/
├── Cargo.toml            # workspace
├── crates/
│   ├── ws-core/          # daemon: DHT, storage, reciprocity (main doc §12)
│   ├── ws-stream/        # fetch engine, prefetch, L1-L4 cache, zero-copy
│   └── ws-provider/      # weight-provider C ABI surface
├── inference/            # ← this document's component
│   ├── DESIGN.md         # this file
│   ├── ws-infer/         # orchestrator + config optimizer + prefetch advisor
│   ├── bindings/         # llama.cpp adapter, vLLM loader, Python (PyO3)
│   └── vfs/              # FUSE/sparse-file compatibility shim
└── sim/                  # Phase 0 discrete-event simulator
```

Hot-path data flow: runtime → bindings → orchestrator → stream layer → peers. The orchestrator is **in-process with the runtime** via FFI on the critical path (tensor handoff), while the storage daemon runs as a background service (main doc §12). Telemetry flows the other way at low cadence (§10).

---

## 6. Integration Modes and API

### 6.1 Mode A — file-compatibility VFS (Phase 1)

Sparse-file view over the cache; mmap reads page through L3 and out to the swarm. No runtime modification. Buys immediate coverage; costs an extra copy and blind (not advisor-driven) prefetch.

### 6.2 Mode B — native weight-provider API (Phase 2, the target)

C ABI sketch (illustrative, not final):

```c
/* session lifecycle */
ws_session ws_session_begin(const ws_manifest_ref* model,
                             const ws_config* recommended);   /* from optimizer */
void        ws_session_end(ws_session);

/* weight access (content-addressed) */
ws_tensor_view ws_tensor_acquire(ws_session, const ws_tensor_hash*);
void           ws_tensor_release(ws_session, ws_tensor_view); /* refcount, zero-copy */

/* orchestration */
ws_config    ws_recommend_config(const ws_hardware*, const ws_budget*,
                                 const ws_task_class*);          /* E1 */
int          ws_swap(ws_session, const ws_manifest_ref*);        /* pointer change */
int          ws_attach_speculator(ws_session, const ws_pair_ref*); /* E2 */
void         ws_prefetch_hint(ws_session, const ws_tensor_hash*, ws_priority);
void         ws_route_stats(ws_session, const ws_layer*, const ws_expert_id[],
                            size_t n);                          /* E3 live stats */
```

- `ws_tensor_acquire` never blocks the compute thread: the advisor guarantees arrival ahead of the cursor; on a miss it returns a wait handle (correctness never compromised — the runtime falls back to its own wait/poll).
- `ws_route_stats` is the E3 live-feedback channel: runtimes that expose router decisions (llama.cpp MoE backends can) feed the advisor; those that cannot rely on priors + prompt shape.

### 6.3 Mode C — local-model import (inference-only users, v1.1)

The final review's last gap: *users who already hold models locally and do not use WeightSwarm for distribution — can the inference layer break their local models down and speed them up too?* Yes — by importing them into the same machinery:

1. **Ingest without uploading**: the import path runs the ingestion pipeline's local half — tensor decomposition → content-defined chunking → hash registration (main doc §3.1) — producing a private manifest inside the client's cache graph. Nothing is uploaded; the file's bytes never leave the machine by default.
2. **Break-down yields the machinery**: once the model is a content-addressed graph, the advisor prefetches its expert groups by hash, the E1 solver reasons about its tensors, the swap pipeline pointer-swaps it like any swarm object, and E1b derived variants can be generated from it. The user's runtime gains *supervised streaming off its own disk* — advisor-driven, priority-laned, zero-copy — instead of the runtime's blind mmap readahead.
3. **Swarm complements, each opt-in**: (a) **E2 pairs** — draft heads for the imported model are small catalog downloads; (b) **E3 priors** — expert-popularity aggregates apply to any model they cover; (c) **W2 deltas** — sibling fine-tunes of the imported model arrive as deltas; (d) **fidelity escalation** — a higher-precision pack can be fetched later.
4. **Imported chunks earn seeding credit**: content addressing is exact, so an imported popular pack's chunks dedupe against the swarm's fragments — the importer already holds live fragments of a catalog object and can seed them, earning contribution standing from day one. *An existing local library becomes the initial contribution* — import is also the onboarding ramp.
5. **Pure-local mode stays supported**: with networking off, the client remains a cache manager and advisor over the local graph — E1b derivation, E3 live routing stats, the swap pipeline, and W3 orchestration all work; what is lost is exactly the network externalities (ladder breadth, pairs, priors, aggregate bandwidth). The design degrades to a very good local cache manager, not to nothing.

Honest limits: import dedup is artifact-exact (a locally re-quantized copy shares little with a published pack — §12.7); derived-variant generation costs minutes of compute; and the imported file remains the user's storage burden — import accelerates *use*, it does not reclaim disk (that is the catalog's job).

### 6.4 Runtime notes

- **llama.cpp / GGUF runtimes**: deepest fit — mmap backend replaced by provider calls (`llama-mmap.cpp` pattern is already the seam; main doc §7.2), per-tensor quant mixes already supported, MoE offload hooks exist (verified landscape, main doc Appendix A).
- **vLLM**: weight-loader plugin + speculative config wired through `ws_attach_speculator` (vLLM already speaks EAGLE-class speculation natively — the provider just delivers the pair weights).
- **transformers**: PyO3 provider + safetensors-shaped manifest views.
- **exllama/exllamav2**: loader hook, paged fetch of layer groups.

---

## 7. Session Orchestration

### 7.1 Priority lanes (from main doc §6.6, applied at session level)

Active-session tensor fetches > prefetch > materialization > background replication/repair > seeding. Session admission considers contribution standing (main doc §10) only for service class, never for correctness.

### 7.2 The swap pipeline — shrinking the GPU idle window

Naive swap (load new model, then serve): GPU sits idle for the full materialization. WeightSwarm swap:

```mermaid
sequenceDiagram
    participant U as User (selects model B)
    participant ORC as Orchestrator
    participant STR as Stream layer
    participant RT as Runtime (still running model A)
    U->>ORC: swap to B
    ORC->>ORC: resolve B manifest - pick E1 config - begin prefetch (background lane)
    Note over RT: model A keeps generating at full speed
    STR-->>ORC: B hot-set resident (prefetch done)
    ORC->>RT: pointer swap (B manifest)
    RT->>RT: first B token (seconds after selection)
```

The old model's cached blocks are not evicted until the new model's hot set is resident — the GPU never waits. *Target: swap idle-window ≤ 5 s for cached targets; bounded by first-pass bytes for uncached ones (main doc §15.2 math).*

### 7.3 Predictive orchestration (W3)

Local-only workflow model (task-switch rhythms, time-of-day priors); triggers background materialization of the predicted next model at low priority. Opt-out. Nothing exported (§10).

---

## 8. Low-End Playbook

What the layer does automatically on a 4–16 GB RAM machine:

1. **Budget probe** (VRAM/RAM/disk/link) → **E1 config**: e.g., 70B-class at Q2–Q3 mixed precision resident, or MoE at Q4 with expert streaming.
2. **MoE expert-streaming mode**: shared weights resident; expert pool staged L3→L2 by **E3 prior** (warmed at idle, before first token); live router stats refine during session; rare-expert misses are batched (generate-ahead) where the runtime allows.
3. **Dense-too-big fallback**: materialize-once into L3 (one-time link-bound cost, main doc §15.2), then run like local NVMe streaming — with the advisor's prefetch replacing blind OS readahead.
4. **Small-model multi-tool workflows** (router + coder + draft): pinned resident set, instant pointer swaps (W3).
5. **Fidelity escalation** per session when cache holds a better pack (session-restart upgrade, not mid-stream).
6. **Locally-held models** import into the same flow (§6.3): a 40 GB pack already on disk becomes the L3 tier on day one, advisor-prefetched instead of blind-readahead, with E3 priors and E2 pairs arriving as small swarm complements.

---

## 9. High-End Playbook

1. **Multi-GPU pipelined materialization**: W1 fetch ordered by device placement — both cards fed concurrently; layer groups land pinned and staged for async H2D (main doc §6.5 paths).
2. **Giant-MoE oversubscribed decode**: E3 priors + idle-time warming of the Zipf head into pinned L2; expert pool on local NVMe L3; swarm L4 for the cold tail.
3. **E2 everywhere pairs exist**: draft heads pin permanently (tiny, Tier-A-adjacent objects); acceptance telemetry (§10) keeps the pair picker current across quants and task classes.
4. **E2→E3 routing lookahead**: draft tokens predict target expert routing; speculative branch and expert prefetch share one lookahead pipeline (§3.2 synergy).
5. **Never-idle swaps** (§7.2) for multi-model agentic workflows; pinned resident sets sized by the E1 solver across the *set*, not per model.

---

## 10. Swarm Telemetry and Privacy

The measurement-network externality that makes E2/E3 possible — and its privacy contract.

### 10.1 What is collected (aggregates only, k-anonymized, opt-out)

| Aggregate | Feeds | Grain |
|---|---|---|
| Expert-popularity histograms | E3 prefetch priors | (model, task-class, quant) |
| Speculative acceptance rates | E2 pair picker | (target, draft/head, quant, task-class) |
| Config performance profiles (TTFT, tok/s, stall rate) | E1 solver recommendations | (variant, hardware-class, link-class) |
| Fragment availability/repair telemetry | main doc §4.3 (existing) | object-level |

No content, no prompts, no completions, no identities, no per-user vectors. Cohort minimum size before an aggregate publishes; drop-out merges to coarser grain. Fetch patterns are already hash-only (main doc §16.1); telemetry is opt-out at install time and the strict-privacy mode of main doc §16.1 disables aggregate contribution entirely (E2/E3 then run on local history only).

### 10.2 Consumption

The config optimizer and prefetch advisor query aggregates as *priors*, never as decisions: local measurement always overrides swarm prior once available. A swarm prior is a cold-start gift, not a controller. The concrete shape of the gift (illustrative): *"on your GPU class, variant Q4_K_M + EAGLE head X measured 34 tok/s median across the cohort"* — the config-profile aggregate in action: population-scale benchmark telemetry no isolated local user can produce.

---

## 11. Performance Targets and Measurement Plan

### 11.1 Targets

| Metric | Tier | Target | Label |
|---|---|---|---|
| Speculative tok/s uplift (where pairs exist) | all | 2× median over plain decode | [T] (literature supports 2–3× typical, [L]) |
| Stall-rate reduction, oversubscribed MoE | low, high | 1.5× fewer stalls vs blind offload | [T] |
| Swap idle-window (cached target) | all | ≤ 5 s | [T] |
| Swap idle-window (uncached, MoE first-pass bytes) | all | main doc §15.2 bound | [T] |
| Materialization vs single-source | mid, high | ≥ 5× | [T] |
| Resident-config hit (never paged during session) | all | 100% of E1-selected configs | [T] |

### 11.2 Measurement plan

- **Phase 0 (sim)**: stall-rate and TTFT under link/churn models with E3 priors vs blind offload; swap pipeline timing.
- **Phase 2 (field)**: fixed benchmark suite — model set × hardware class × link class — measures every [E] label above; acceptance rates per pair feed telemetry; results publish into the config profiles (the system's own aggregates become its benchmarks).
- Benchmark harness lives in `inference/ws-infer/benches/`; methodology pinned before first run (fixed seeds, fixed prompt sets, temperature 0 for acceptance measurement).

---

## 12. Honest Limits

1. **Fully resident dense models without speculative pairs: hardware-bound tok/s.** No engine changes that; E2 is the only resident-model tok/s lever, and it is acceptance-dependent and coverage-dependent (pairs do not exist for every model/quant).
2. **Network-fed per-token decode of cache-exceeding MoE remains mathematically bounded** (main doc §15.2). E3 reduces how often the bound bites; it does not repeal it.
3. **All [E] estimates are unmeasured until Phase 2.** Literature ranges ([L]) are deployment-reported, not our field data.
4. **KV cache pressure is untouched** — out of scope by design (weights only).
5. **Speculative pairs add draft-side compute** — on very slow hardware without a pair's speedup headroom, the optimizer will decline the pair (acceptance-vs-draft-cost model in the E1 solver).
6. **Telemetry quality bootstraps slowly**: aggregates are cold at launch; the waitlist cohort (main doc §11) seeds them, and they improve network-wide thereafter — the externality compounds with cohort size.
7. **Import-mode overlap is artifact-exact (v1.1)**: an imported file dedupes against the swarm only for the identical published artifact (same quantization provenance); a locally re-quantized copy shares little. Seeding credit from import is real but bounded — an onboarding ramp, not a universal rebate.
8. **Derived quantization costs compute (v1.1)**: deriving a pack locally is minutes of CPU/GPU per materialization and derived packs are cache-locals, not catalog objects; the published ladder stays the fast path where a fitting variant exists.

---

## 13. Roadmap Tie-In

Maps onto the main doc's phases (§18):

| Main doc phase | This component's work |
|---|---|
| 0 (spec + sim) | API freeze for §6.2 C ABI; simulator models E3 stall math and swap pipeline |
| 1 (core daemon, closed beta) | VFS shim (Mode A); basic E1 solver (variant pick from manifests); telemetry schema ships (aggregates begin accruing) |
| 2 (runtime plugins) | Mode B native API; E2 pair attach (llama.cpp + vLLM); E3 advisor with live route stats; benchmark suite first full run — converts every [E] to measured |
| 3 (open growth) | telemetry compounding (pair picker quality grows with cohort); W3 predictive orchestration |
| 4 (hardening + scale) | swarm-native runtime fork evaluation; continuous-fidelity upgrade (OQ-2); mobile/edge playbook with adjusted expectations |

---

## 14. Open Questions

1. **OQ-1** — Advisor authority: full prefetch-control handoff to `ws-infer` vs hint-only into the runtime's own scheduler (per runtime decision).
2. **OQ-2** — Continuous fidelity upgrade: layer-group hot-swap mid-session with output-coherency safeguards (v1 ships session-restart only).
3. **OQ-3** — Draft-model compute on iGPU-class hardware: when does draft cost exceed acceptance gain (solver model needs field data)?
4. **OQ-4** — Telemetry grain vs k: smallest safe cohort size for acceptance-rate aggregates.
5. **OQ-5** — KV-cache-shaped prefetch admission (acknowledged out of scope, but the runtime's KV growth informs L2/L3 pressure model).
6. **OQ-6** — Pair training pipeline as a swarm citizen: community draft-head deltas published through the standard ingestion path (§3.2 objects become a first-class growth surface).
7. **OQ-7** (v1.1) — Import economics: what fraction of typical local libraries dedupes against the catalog (per-quant provenance mix), and does import-seeding materially change waitlist sizing? (Phase 1 measurement.)
8. **OQ-8** (v1.1) — Derived-pack sharing: when two LAN peers derive the same pack from the same canonical object, is the derived pack LAN-shareable as a cache object (it is content-addressable), and does that need a local-signature scheme to keep the catalog clean?

---

## Appendix A. The Complete Acceleration Lever Matrix

The exhaustive answer to *"is everything captured?"* — every acceleration lever this architecture admits, its dependencies, and what exists outside WeightSwarm. A lever counts as captured only if it has an owner (engine, mode, or section) and a label. Column legend: **Loc** = works with a locally-held model and no swarm; **Cat** = needs the swarm catalog; **Tel** = needs swarm telemetry; **Bw** = needs swarm bandwidth; **Scope** = R (resident models), O (oversubscribed models), W (wall-clock/workflow), TTFT (time-to-first-token).

| # | Lever | Owner | Loc | Cat | Tel | Bw | Scope | Effect (label) | Unique to WeightSwarm |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Speculative-decoding auto-pairs | E2 (§3.2) | partial | yes | yes | yes | R | 2–3× typical, up to 6.5× [L] | pair catalog + population acceptance rates |
| 2 | Quant-ladder resident-config optimizer | E1 (§3.1) | partial | yes | yes | yes | R+O | stall-free resident config [T] | ladder as pointer swaps + measured profiles |
| 3 | Derived quantization from canonical packs | E1b (§3.1) | yes | yes | — | once | R+O | any bit-width, no per-variant storage [E] | canonical-once, derive-anywhere economy |
| 4 | Expert-popularity warm-start priors | E3 (§3.3) | — | — | yes | — | O | day-one Zipf head warm [E] | the aggregate itself |
| 5 | Live cross-layer routing prediction | E3 (§3.3) | yes | — | — | — | O | ProMoE-class gains vs passive offload [L] | not unique — absorbed research mechanism |
| 6 | Prefill-chasing prefetch (prefill asymmetry) | E3 (§3.3) | yes | — | yes | yes | O/TTFT | prefill avg 2.20× vs offloading [L] | WAN tier + priors chasing the cursor |
| 7 | Draft-token routing lookahead | E2+E3 (§3.2) | partial | yes | yes | yes | O | shared lookahead pipeline [E] | the synergy wiring |
| 8 | Generate-ahead / batched decode (miss hiding) | E3 + runtime (§3.3) | yes | — | — | — | O | amortized misses [E] | schedule only — not unique |
| 9 | MoE expert streaming (shared resident + staged pool) | Mode B (§6.2) | yes | yes | yes | yes | O | new capability class [T] | swarm as the tier below NVMe |
| 10 | Dense materialize-once + advisor streaming | Mode B (§6.2) | yes | yes | — | yes | O+W | local-NVMe-class after first pass [E] | catalog without the 200 GB file |
| 11 | Parallel multi-peer materialization | W1 (§3.4) | — | yes | — | yes | W | 5–10× vs single origin [E] | aggregate bandwidth |
| 12 | Family-delta swaps (fine-tunes) | W2 (§3.5) | — | yes | — | yes | W | seconds vs tens of GB [E] | the dedup graph |
| 13 | LoRA/adapter hot-swap | W2 (§3.5) | yes | yes | yes | yes | W | per-request task switches [T] | adapter catalog + task-class telemetry |
| 14 | Predictive orchestration (wake-on-workflow) | W3 (§3.6) | yes | yes | — | yes | W | negative load time [T] | standard mechanism, applied here |
| 15 | LAN shared-L3 cache | W3 (§3.6, main doc §8.3) | yes | — | — | LAN | W/O | bigger effective cache [E] | LAN fast path + exact content addressing |
| 16 | Pinned multi-model resident sets | §7 / W3 | yes | yes | yes | yes | W | zero switch latency [T] | set-level E1 solver |
| 17 | Never-idle swap pipeline | §7.2 | yes | yes | — | yes | W | minutes → seconds idle window [E] | pointer swap + prefetch choreography |
| 18 | Local-model import (break-down + seeding credit) | Mode C (§6.3) | yes | opt-in | opt-in | opt-in | R+O+W | supervised local streaming [E] | import-as-onboarding ramp |
| 19 | Config performance profiles (population telemetry) | §10 | — | — | yes | — | R+O | measured advice [T] | the measurement network |
| 20 | Benchmark compounding with cohort size | §10 / §11 | — | — | yes | — | all | aggregates improve with cohort [T] | network externality |

**Deliberately not levers** (scope and honesty, from §2 and §12): KV-cache reuse across prefixes and quantized KV (runtime's domain — non-goal); mid-session *fidelity* swapping (output-coherence risk; OQ-2 — session restart is the v1 path and LoRA is the safe hot-swap); remote token generation / layer-split inference (scope, main doc §1.3); network-fed steady-state decode above the main doc §15.2 bound (mathematically bounded — E3 only reduces how often it bites).

Reading rule: every lever enumerated in the final review maps to exactly one row here or to the not-lever list; a lever absent from this matrix is absent from the design.

---

## Appendix B. Research Grounding

Verified and cited in the v1.1 review (the MoE offloading/prefetch canon behind E3 — previously implicit):

- **ProMoE** — *ProMoE: Fast MoE-based LLM Serving using Proactive Caching* (arXiv 2410.22134; Song et al., 2024). Predicts expert usage from intermediate hidden states and prefetches proactively; reports average 2.20× (up to 3.21×) prefill and 2.07× (up to 5.02×) decode speedups over existing offloading solutions, attributing larger prefill gains to longer per-token computation — the prefill asymmetry §3.3 relies on. — https://arxiv.org/abs/2410.22134
- **Pre-gated MoE** — *Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference* (arXiv 2308.12066; Hwang et al., 2023). Pre-computes layer L+1 routing from layer L activations to overlap expert loading with compute. — https://arxiv.org/abs/2308.12066
- **AdapMoE** — *AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE Inference* (arXiv 2408.10284; Zhong et al., 2024; ACM MM 2024). Cross-layer expert prefetching plus adaptive cache allocation on edge devices. — https://arxiv.org/abs/2408.10284
- **PowerInfer-2** — *PowerInfer-2: Fast Large Language Model Inference on a Smartphone* (arXiv 2406.06282; Xue et al., 2024). Serves a 47B-class model on a smartphone at a reported 11.68 tokens/s using neuron-level sparsity and SSD-based weight pipelines — the mobile extreme of the tiered-weights principle (main doc §7 absorption kin). — https://arxiv.org/abs/2406.06282
- **Mixtral-offloading** — dvmazur/mixtral-offloading (GitHub) and Eliseev & Mazur, *Fast Inference of Mixture-of-Experts Language Models with Offloading* (arXiv 2312.17238). Per-expert LRU offload with HQQ mixed quantization — the passive-offloading baseline class E3 improves on. — https://github.com/dvmazur/mixtral-offloading — https://arxiv.org/abs/2312.17238
- **2026 continuation** — APEX: *Adaptive Expert Prefetching for Memory-Efficient Edge MoE Inference* (arXiv 2608.11688); DoMoE: *Domain-Aware Semantic Expert Prediction for Efficient MoE Inference Under Expert Offloading* (IJCAI 2026); Fate: cross-layer gate prediction (arXiv 2502.12224); MoE-Beyond: learned expert-activation prediction (arXiv 2508.17137). An active research line converging on exactly the E3 mechanism stack.

Speculative-decoding citations (E2) live in the main doc's Appendix D (EAGLE-3, P-EAGLE, Medusa). All speedup figures from these sources are paper/deployment-reported literature ranges **[L]**, not WeightSwarm field data.

---

*WeightSwarm Inference Layer v1.1 — December 2026. Companion to the WeightSwarm Full Technical Documentation v2.2 (network, storage, compression, reciprocity, performance bounds). Speedup figures are labeled: [L] literature-range (sources here in Appendix B and in Appendix D of the main doc, v2.2), [E] engineering estimate, [T] design target — no unlabeled claims.*
