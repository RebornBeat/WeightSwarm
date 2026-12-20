# WeightSwarm Inference Layer — Technical Design

**The runtime-side half of WeightSwarm: converts swarm-fed weights and swarm knowledge into measured inference speed on every user tier — low-end and high-end.**

| | |
|---|---|
| **Version** | 1.0 — Finalized Design |
| **Date** | December 2026 |
| **In-repo location** | This document lives at `inference/DESIGN.md` in the WeightSwarm repository |
| **Companion document** | *WeightSwarm — Full Technical Documentation v2.1* (the "main doc"): network, storage, compression, reciprocity. This document covers the `inference/` component only |
| **Status** | Private conceptual design; specifies the component that turns the main doc's weight-provider into an acceleration layer |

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

---

## 3. The Speedup Engines

### 3.1 E1 — Quant-ladder resident-config optimizer

**Rule: the best quant is the one that doesn't page.** A model that fits entirely in (VRAM + budgeted RAM) at Q4 runs faster than the same model at Q6 oversubscribed onto disk/swap — always, on every tier, because stall-free beats higher precision per weight.

The optimizer computes, **without downloading anything** (manifests are tiny — main doc §4.4 carries tensor tables for every variant):

- resident budget = VRAM + RAM budget − activations − KV headroom − OS reserve;
- for each available variant (Q2…Q8 GGUF-class packs, per-tensor mixed-precision layouts, FP8/BF16 where exposed): does it fit resident?
- pick max fidelity that fits; if nothing fits (dense) → recommend the largest model class that fits, or MoE expert-streaming mode (§8);
- mixed precision: per-tensor quant mixes (attention/embeddings higher, MLP lower) sized to the budget boundary.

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

Effect: for oversubscribed MoE (weights bigger than VRAM+RAM — the low-end jackpot and the high-end giant-MoE case), stall rate drops vs naive offload. *Estimate: 1.2–3× fewer stalls vs blind mmap offload (design estimate; Phase 2 benchmark).* Never presented as a network-fed decode replacement — the bound math of main doc §15.2 stands; this engine *reduces how often that bound is hit*.

### 3.4 W1 — Parallel materialization (wall-clock)

Multi-peer aggregate bandwidth routinely beats a single throttled HTTPS origin (and erasure coding means stragglers are cancelled, not waited on). *Estimate: 5–10× vs single-source download on well-connected peers (Phase 2 measures).* This is load-time and first-materialization speedup, not tok/s.

### 3.5 W2 — Family-delta swaps (wall-clock)

Sibling fine-tunes differ by deltas (main doc §3, layer 1). Swapping fine-tune→fine-tune within a family fetches only differing chunks — seconds, vs re-acquiring tens of GB.

### 3.6 W3 — Predictive orchestration / negative load time (wall-clock)

The orchestrator (§7) learns the user's workflow rhythm (locally; never exported) and pre-materializes the *next* model before the user asks. Multi-model sessions (router → coder → verifier; target + draft) become a pinned resident *set* with priority lanes. LAN peers share cache via the LAN fast path (main doc §8.3). Net effect: load time paid while you are still typing — "negative load time" is the honest upper bound of this engine.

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

### 6.3 Runtime notes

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

The config optimizer and prefetch advisor query aggregates as *priors*, never as decisions: local measurement always overrides swarm prior once available. A swarm prior is a cold-start gift, not a controller.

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

---

*WeightSwarm Inference Layer v1.0 — December 2026. Companion to the WeightSwarm Full Technical Documentation v2.1 (network, storage, compression, reciprocity, performance bounds). Speedup figures are labeled: [L] literature-range (sources in Appendix D of the main doc, v2.1), [E] engineering estimate, [T] design target — no unlabeled claims.*
