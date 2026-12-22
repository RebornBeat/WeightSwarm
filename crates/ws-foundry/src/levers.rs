//! The acceleration-lever registry.
//!
//! Every lever from the research (120 of them) is recorded as data: what it
//! needs to be applicable, how it was classified, and — separately and
//! honestly — whether WeightSwarm implements it today and where. The registry
//! also holds the interaction graph, because levers rarely add up: some
//! reinforce each other and some compete for the same memory or latency.

use std::collections::BTreeSet;

use serde::Serialize;

use crate::meb::{Attention, Capabilities, Ffn, Modality};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Layer {
    Speculation,
    Quantization,
    Kernel,
    Memory,
    Moe,
    Network,
    Workflow,
    Kv,
    Telemetry,
    Orchestration,
    Compression,
    Hardware,
}

/// How the research classified the lever.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Status {
    Core,
    Conditional,
    Research,
    /// A general technique; WeightSwarm's contribution is integration.
    External,
    NonGoal,
    /// Valuable because of the swarm's data or topology.
    Unique,
}

/// Whether WeightSwarm implements it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Impl {
    Implemented,
    /// Part of the mechanism exists (e.g. the policy, not the runtime hook).
    Partial,
    Planned,
    OutOfScope,
}

/// What must hold for a lever to be worth considering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Req {
    Moe,
    Resident,
    Oversubscribed,
    Gpu,
    CpuOnly,
    MultiGpu,
    Network,
    Concurrent,
    LongContext,
    LocalModel,
    Mtp,
    DraftAvailable,
    /// MLA, linear/state-space or sliding-window attention.
    SpecialAttention,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Lever {
    pub id: u16,
    pub name: &'static str,
    pub layer: Layer,
    pub status: Status,
    pub implementation: Impl,
    /// Where it lives, or what is missing.
    pub module: &'static str,
    pub needs: &'static [Req],
}

/// The situation a lever is evaluated in.
#[derive(Clone, Debug)]
pub struct Context<'a> {
    pub caps: &'a Capabilities,
    pub has_gpu: bool,
    pub multi_gpu: bool,
    /// All weights fit the fastest memory tier.
    pub resident: bool,
    pub concurrency: u32,
    pub context_len: u32,
    pub network: bool,
    pub local_model: bool,
    pub draft_available: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Verdict {
    Applies,
    /// The first unmet requirement.
    NotApplicable(Req),
}

impl Lever {
    pub fn evaluate(&self, c: &Context<'_>) -> Verdict {
        for r in self.needs {
            let ok = match r {
                Req::Moe => c.caps.ffn.contains(&Ffn::Moe),
                Req::Resident => c.resident,
                Req::Oversubscribed => !c.resident,
                Req::Gpu => c.has_gpu,
                Req::CpuOnly => !c.has_gpu,
                Req::MultiGpu => c.multi_gpu,
                Req::Network => c.network,
                Req::Concurrent => c.concurrency > 1,
                Req::LongContext => c.context_len >= 16_384,
                Req::LocalModel => c.local_model,
                Req::Mtp => c.caps.mtp,
                Req::DraftAvailable => c.draft_available,
                Req::SpecialAttention => {
                    c.caps.attention.contains(&Attention::Mla)
                        || c.caps.attention.contains(&Attention::Linear)
                        || c.caps.sliding_window
                }
            };
            if !ok {
                return Verdict::NotApplicable(*r);
            }
        }
        // modality-specific machinery never applies to text-only models, but
        // none of the 120 levers is modality-specific today
        let _ = Modality::Text;
        Verdict::Applies
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Edge {
    /// The levers reinforce each other.
    Synergy,
    /// They compete for memory, bandwidth or latency.
    Conflict,
    /// The benefit of one depends on a condition the other provides.
    Conditional,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Interaction {
    pub a: u16,
    pub b: u16,
    pub kind: Edge,
    pub note: &'static str,
}

use Impl::{Implemented as I, OutOfScope as O, Partial as P, Planned as L};
use Layer as Ly;
use Req::*;
use Status as S;

macro_rules! lever {
    ($id:expr, $name:expr, $layer:expr, $status:expr, $imp:expr, $module:expr, [$($need:expr),*]) => {
        Lever { id: $id, name: $name, layer: $layer, status: $status, implementation: $imp, module: $module, needs: &[$($need),*] }
    };
}

pub static LEVERS: [Lever; 120] = [
    lever!(
        1,
        "Speculative-decoding auto-pairs",
        Ly::Speculation,
        S::Core,
        P,
        "ws-spec::portfolio (selection); draft catalog distribution via the generic asset path",
        [Resident]
    ),
    lever!(
        2,
        "EAGLE/Medusa/P-EAGLE-family artifacts",
        Ly::Speculation,
        S::External,
        P,
        "ws-runtime::medusa: Medusa-style residual heads over the model's own output head, own file format, exact verification (`--medusa`); EAGLE-1 head loading (`--eagle`, tensor layout read from the real yuhuili/EAGLE-Vicuna-7B-v1.3 file; `scripts/convert_eagle.py`) is built and exactness-tested on tiny random heads, never run on a real EAGLE checkpoint; EAGLE-2/3, P-EAGLE and externally trained Medusa files are not loaded",
        [Resident]
    ),
    lever!(
        3,
        "Model/task-specific draft training",
        Ly::Speculation,
        S::Research,
        P,
        "`weightswarm train-heads`: self-distillation of Medusa-style heads with held-out epoch selection; measured only on tiny random models (held-out top-1 12%->18%, 504 passes vs 535 untrained vs 600 plain), no real-model result and no draft-model training",
        [Resident]
    ),
    lever!(
        4,
        "Self-speculative / early-exit decoding",
        Ly::Speculation,
        S::Conditional,
        P,
        "ws-runtime::engine ModelLm::early_exit (self-speculation from the model's own norm and head at an early layer, exactness tested); trained exit heads need training",
        [Resident]
    ),
    lever!(
        5,
        "N-gram / prompt-lookup speculation",
        Ly::Speculation,
        S::External,
        I,
        "ws-spec::draft::NgramDrafter",
        [Resident]
    ),
    lever!(
        6,
        "Quant-ladder resident solver",
        Ly::Quantization,
        S::Core,
        I,
        "ws-infer::planner + ws-quant::alloc",
        []
    ),
    lever!(
        7,
        "Derived quantization from canonical packs",
        Ly::Quantization,
        S::Conditional,
        I,
        "ws-cli quantize, ws-quant::formats",
        []
    ),
    lever!(
        8,
        "Quantize while streaming tensor groups",
        Ly::Quantization,
        S::Research,
        I,
        "ws-quant::pipeline (bounded, order-preserving fetch→quantize workers) + ws-quant::derive cost model",
        [Network]
    ),
    lever!(
        9,
        "Break-even fetch-vs-derive planner",
        Ly::Quantization,
        S::Core,
        I,
        "ws-quant::derive",
        []
    ),
    lever!(
        10,
        "Sensitivity-aware mixed precision",
        Ly::Quantization,
        S::Core,
        I,
        "ws-quant::alloc (exact DP) + quantize --budget",
        []
    ),
    lever!(
        11,
        "Runtime/kernel/backend auto-selection",
        Ly::Kernel,
        S::Core,
        P,
        "ws-infer::planner (priors); a wgpu backend now exists but real backend benchmarking needs real devices",
        [Gpu]
    ),
    lever!(
        12,
        "Kernel autotuning and graph capture",
        Ly::Kernel,
        S::External,
        P,
        "ws-foundry::search (CPU kernel autotuning); graph capture needs a GPU runtime",
        [Gpu]
    ),
    lever!(
        13,
        "Warm compiled runtime state",
        Ly::Kernel,
        S::Core,
        P,
        "ws-gpu::native::cache: compiled CUDA/ROCm kernel images persisted per vendor+device+arch+source, checksummed, damage-tolerant (unit-tested); wgpu pipeline cache and any hardware run still outstanding",
        [Gpu]
    ),
    lever!(
        14,
        "Continuous batching and chunked prefill",
        Ly::Orchestration,
        S::External,
        I,
        "ws-runtime::batch (continuous batching, bounded chunked prefill, one weight pass per step) serving ws-runtime::server",
        [Concurrent]
    ),
    lever!(
        15,
        "Workload-aware request scheduling",
        Ly::Orchestration,
        S::Core,
        P,
        "ws-workflow::sched (SLO-aware policy + simulator); the runtime applies the plan",
        [Concurrent]
    ),
    lever!(
        16,
        "Joint model+draft+adapter resident-set solver",
        Ly::Memory,
        S::Core,
        I,
        "ws-workflow::residency",
        []
    ),
    lever!(
        17,
        "Model/device topology mapping",
        Ly::Hardware,
        S::Core,
        I,
        "ws-infer::topology (nvidia-smi topo matrix, NUMA cpulists, best GPU group)",
        [Gpu]
    ),
    lever!(
        18,
        "GPU-direct storage/network transfer",
        Ly::Hardware,
        S::Conditional,
        P,
        "ws-gpu native: cuFile (GDS) storage-to-device reads for raw F32/F16/BF16 matrices via GpuMatrix::upload_file, WEIGHTSWARM_GDS=1, host fallback; struct layouts tested, driver path awaiting hardware validation; not used by the model loader, network-direct (GPUDirect RDMA) not built",
        [Gpu]
    ),
    lever!(
        19,
        "RAM/NVMe/VRAM deadline-aware cache",
        Ly::Memory,
        S::Core,
        I,
        "ws-store tiers + ws-provider scheduler + ws-moe::cache",
        [Oversubscribed]
    ),
    lever!(
        20,
        "Route-conditioned expert cache",
        Ly::Moe,
        S::Core,
        I,
        "ws-moe::cache (GDSF)",
        [Moe]
    ),
    lever!(
        21,
        "Population expert-popularity prior",
        Ly::Moe,
        S::Unique,
        I,
        "ws-telemetry::aggregate::ExpertHistogram + ws-moe::predict",
        [Moe, Network]
    ),
    lever!(
        22,
        "Live router-stat feedback",
        Ly::Moe,
        S::Core,
        I,
        "ws-moe::predict (Ensemble::observe)",
        [Moe]
    ),
    lever!(
        23,
        "Cross-layer expert prediction",
        Ly::Moe,
        S::External,
        I,
        "ws-moe::predict::TransitionModel",
        [Moe]
    ),
    lever!(
        24,
        "Hidden-state route predictor",
        Ly::Moe,
        S::Research,
        P,
        "ws-moe::hidden (online learner, tested on synthetic routers); needs hidden states from a runtime",
        [Moe]
    ),
    lever!(
        25,
        "Draft-to-target route predictor",
        Ly::Moe,
        S::Research,
        P,
        "ws-moe::token_route (token-conditioned expert odds with backoff, prefetch sets); needs draft tokens from a runtime",
        [Moe, Resident]
    ),
    lever!(
        26,
        "Batch prefill route census",
        Ly::Moe,
        S::Core,
        I,
        "ws-moe::census",
        [Moe]
    ),
    lever!(
        27,
        "Prefill-chasing expert prefetch",
        Ly::Moe,
        S::Conditional,
        P,
        "policy and simulation: ws-moe::prefetch/sim; no runtime hook",
        [Moe, Oversubscribed]
    ),
    lever!(
        28,
        "Decode lookahead / generate-ahead",
        Ly::Moe,
        S::Conditional,
        P,
        "ws-runtime::loader::StreamedExperts prefetches the next layer's likely experts from an online predictor after each routing decision; token-ahead generate-ahead is not built",
        [Oversubscribed]
    ),
    lever!(
        29,
        "Cross-request expert aggregation",
        Ly::Moe,
        S::Core,
        I,
        "ws-moe::census::merge",
        [Moe, Concurrent]
    ),
    lever!(
        30,
        "Hot-expert replication",
        Ly::Network,
        S::Core,
        I,
        "ws-swarm::Swarm::replicate_hot via Request::PutChunk, budgeted and hash-verified",
        [Moe, Network]
    ),
    lever!(
        31,
        "Confidence-aware prefetch admission",
        Ly::Moe,
        S::Core,
        I,
        "ws-moe::prefetch + calibrated predictors",
        [Moe, Oversubscribed]
    ),
    lever!(
        32,
        "Multi-peer materialization",
        Ly::Network,
        S::Core,
        I,
        "ws-swarm::source",
        [Network]
    ),
    lever!(
        33,
        "Deadline-aware hedged fetch",
        Ly::Network,
        S::Core,
        I,
        "ws-swarm::source (hedging)",
        [Network]
    ),
    lever!(
        34,
        "Adaptive erasure coding + replication",
        Ly::Network,
        S::Core,
        P,
        "ws-swarm::curation tiers (A/B/C) with hysteresis and budgeted inclusion; per-plan parameters still fixed at publish",
        [Network]
    ),
    lever!(
        35,
        "Request coalescing",
        Ly::Network,
        S::Core,
        I,
        "ws-provider (single-flight)",
        []
    ),
    lever!(
        36,
        "Tensor/expert-aware chunk grouping",
        Ly::Network,
        S::Core,
        I,
        "ws-core chunking at tensor boundaries + ws-moe::pack",
        []
    ),
    lever!(
        37,
        "Topology/locality-aware peer selection",
        Ly::Network,
        S::Core,
        I,
        "ws-net::peers::rank_near (shared-prefix locality blended with measured RTT/goodput)",
        [Network]
    ),
    lever!(
        38,
        "LAN shared cache",
        Ly::Network,
        S::Core,
        I,
        "ws-swarm::lan + LAN source",
        [Network]
    ),
    lever!(
        39,
        "Regional cache/manifest indexes",
        Ly::Network,
        S::Core,
        P,
        "ws-swarm::bloom availability summaries served via GetSummary and used to order fetches; no regional manifest indexes",
        [Network]
    ),
    lever!(
        40,
        "Multipath/connection-pool optimization",
        Ly::Network,
        S::Conditional,
        P,
        "application-level pool: up to N QUIC connections per peer, grown only while the others are busy (`--connections-per-peer`); true QUIC multipath (several paths per connection) is not in quinn, and the throughput gain on lossy paths is unmeasured",
        [Network]
    ),
    lever!(
        41,
        "Predictive next-model warming",
        Ly::Workflow,
        S::Core,
        P,
        "ws-workflow::predict (decision logic)",
        []
    ),
    lever!(
        42,
        "Staged old-model/new-model handover",
        Ly::Workflow,
        S::Core,
        I,
        "ws-workflow::handover",
        []
    ),
    lever!(
        43,
        "Model-family deltas",
        Ly::Compression,
        S::Conditional,
        I,
        "ws-compress::planes::delta_compress + `weightswarm delta`",
        [Network]
    ),
    lever!(
        44,
        "LoRA/adapter hot-swap",
        Ly::Workflow,
        S::Core,
        I,
        "ws-workflow::adapters (management and compatibility) + ws-runtime::lora (PEFT adapters applied alongside any base format, validated against the base)",
        []
    ),
    lever!(
        45,
        "Workflow graph planning",
        Ly::Workflow,
        S::Core,
        P,
        "ws-workflow::predict",
        []
    ),
    lever!(
        46,
        "Local model import and private manifest",
        Ly::Orchestration,
        S::Core,
        I,
        "ws-cli import",
        [LocalModel]
    ),
    lever!(
        47,
        "Lazy local file indexing",
        Ly::Orchestration,
        S::Core,
        I,
        "ws-store::link (zero-copy)",
        [LocalModel]
    ),
    lever!(
        48,
        "Local-model seeding credit",
        Ly::Network,
        S::Conditional,
        P,
        "served bytes earn standing in ws-swarm::ledger",
        [LocalModel, Network]
    ),
    lever!(
        49,
        "Performance profiles by hardware/runtime/task",
        Ly::Telemetry,
        S::Unique,
        I,
        "ws-telemetry::profile",
        []
    ),
    lever!(
        50,
        "Acceptance-rate telemetry",
        Ly::Telemetry,
        S::Unique,
        I,
        "ws-swarm SubmitReports/GetPrior with per-node votes, validation and rate limits",
        []
    ),
    lever!(
        51,
        "Benchmark confidence and cohort calibration",
        Ly::Telemetry,
        S::Core,
        I,
        "ws-telemetry::stats + aggregate",
        []
    ),
    lever!(
        52,
        "Local route telemetry override",
        Ly::Moe,
        S::Core,
        I,
        "ws-moe::predict decay + ws-telemetry::aggregate::blend",
        [Moe]
    ),
    lever!(
        53,
        "Adaptive model/quant selection by objective",
        Ly::Orchestration,
        S::Core,
        I,
        "ws-infer::planner",
        []
    ),
    lever!(
        54,
        "Structured sparsity/pruning variants",
        Ly::Compression,
        S::Research,
        P,
        "ws-quant::sparsity (2:4 prune, packed form, error metric); no model-level pruning workflow",
        []
    ),
    lever!(
        55,
        "Expert merging or pruning",
        Ly::Compression,
        S::Research,
        P,
        "ws-moe::prune (merge/remove plan with redirected-mass and error estimates); does not edit a model",
        [Moe]
    ),
    lever!(
        56,
        "Low-rank or compressed fine-tune deltas",
        Ly::Compression,
        S::Conditional,
        I,
        "ws-quant::lowrank (rank selection by residual tolerance, apply without materialising)",
        [Network]
    ),
    lever!(
        57,
        "Local RAM compression",
        Ly::Memory,
        S::Conditional,
        P,
        "ws-compress byte-plane rANS exists; not yet wired into the resident-weight tier",
        [Oversubscribed]
    ),
    lever!(
        58,
        "CXL or memory expansion tiers",
        Ly::Hardware,
        S::Conditional,
        P,
        "ws-core::memtier: sysfs NUMA/CXL topology detection (tested on fabricated trees), --mem-policy local|expansion|interleave via set_mempolicy, doctor line; effect needs a multi-node machine and is awaiting hardware validation; no per-tensor placement",
        [Oversubscribed]
    ),
    lever!(
        59,
        "GPU-side decompression/quant unpack",
        Ly::Kernel,
        S::Conditional,
        P,
        "ws-gpu WGSL kernels read Q8_0/Q4_0/16-bit weights in packed form on the device; nothing decompresses non-resident formats on the GPU; verified on a software device only",
        [Gpu]
    ),
    lever!(
        60,
        "Prefetch + transform + materialize pipeline",
        Ly::Quantization,
        S::Research,
        I,
        "ws-quant::pipeline overlaps fetch, transform and delivery; ws-runtime::loader::StreamedLayers fetches layers ahead of compute",
        [Network]
    ),
    lever!(
        61,
        "Model metadata and tokenizer warm-up",
        Ly::Kernel,
        S::Core,
        I,
        "tokenizer and metadata load in parallel with the weights (ws-runtime loader)",
        []
    ),
    lever!(
        62,
        "Draft-pair residency and warm-state planning",
        Ly::Memory,
        S::Core,
        P,
        "ws-workflow::residency handles drafts as assets",
        []
    ),
    lever!(
        63,
        "Per-task adapter routing",
        Ly::Workflow,
        S::Core,
        P,
        "ws-workflow::adapters",
        []
    ),
    lever!(
        64,
        "Local energy/thermal-aware optimization",
        Ly::Orchestration,
        S::Core,
        I,
        "ws-infer::energy (RAPL meter with wraparound handling, joules per token)",
        []
    ),
    lever!(
        65,
        "Automatic fallback to origin/local cache",
        Ly::Network,
        S::Core,
        I,
        "ws-provider source chain",
        [Network]
    ),
    lever!(
        66,
        "KV-cache reuse across identical prefixes",
        Ly::Kv,
        S::External,
        I,
        "ws-kv::cache",
        []
    ),
    lever!(
        67,
        "Quantized KV cache",
        Ly::Kv,
        S::External,
        I,
        "ws-runtime::kv (Q8_0 KV cache with rollback) + ws-kv::quant planning",
        [LongContext]
    ),
    lever!(
        68,
        "Remote token generation / layer splitting",
        Ly::Orchestration,
        S::NonGoal,
        O,
        "inference stays local by design",
        []
    ),
    lever!(
        69,
        "Mid-session precision replacement",
        Ly::Quantization,
        S::Research,
        I,
        "ws-runtime::precision: layers re-read in a better format and swapped atomically while serving (`--upgrade-precision`); embedding/output and MoE experts keep their load format; KV already cached keeps the old precision",
        []
    ),
    lever!(
        70,
        "Peer-side model execution",
        Ly::Orchestration,
        S::NonGoal,
        O,
        "inference stays local by design",
        []
    ),
    lever!(
        71,
        "Balanced multi-objective execution profiles",
        Ly::Orchestration,
        S::Core,
        I,
        "ws-infer::profiles",
        []
    ),
    lever!(
        72,
        "Joint model–quant–backend–kernel planner",
        Ly::Orchestration,
        S::Core,
        P,
        "ws-infer::planner (kernel dimension is a prior)",
        []
    ),
    lever!(
        73,
        "Prebuilt Q4-vs-Q4 tournament",
        Ly::Quantization,
        S::Core,
        I,
        "ws-quant::tournament",
        []
    ),
    lever!(
        74,
        "Effective-BPE and same-memory-budget quant search",
        Ly::Quantization,
        S::Core,
        I,
        "ws-quant::formats + alloc",
        []
    ),
    lever!(
        75,
        "Workload-calibrated quantization",
        Ly::Quantization,
        S::Conditional,
        P,
        "importance from activations: ws-quant::metrics",
        []
    ),
    lever!(
        76,
        "Quantization–kernel co-design",
        Ly::Quantization,
        S::Core,
        P,
        "fused CPU kernels in ws-quant; ws-gpu kernels read quantized blocks directly (Q8_0, Q4_0); verified on a software GPU only",
        []
    ),
    lever!(
        77,
        "Backend-specific prepacked quant artifacts",
        Ly::Quantization,
        S::Core,
        P,
        "ws-quant::prepack Q4x4 (lossless, reversible); other backend layouts not built",
        []
    ),
    lever!(
        78,
        "Hardware-native W4A8/W4A16/FP8/FP4 dispatch",
        Ly::Kernel,
        S::Core,
        P,
        "ws-quant::int8: CPU W8A8 (Q8_0) and W4A8 (Q4_0) AVX2 integer dot products behind --int8-act; FP8/FP4 and GPU-native dispatch are not built",
        [Gpu]
    ),
    lever!(
        79,
        "Per-layer/per-tensor/per-expert sensitivity allocation",
        Ly::Quantization,
        S::Core,
        I,
        "ws-quant::alloc",
        []
    ),
    lever!(
        80,
        "Nested base-plus-refinement weights",
        Ly::Moe,
        S::Research,
        I,
        "ws-moe::precision::NestedExpert",
        [Moe]
    ),
    lever!(
        81,
        "Residual/refinement bitplane artifacts",
        Ly::Moe,
        S::Research,
        P,
        "residual quantized blocks (not bitplanes)",
        [Moe]
    ),
    lever!(
        82,
        "Complete contiguous (layer, expert) ExecutionPack",
        Ly::Moe,
        S::Core,
        I,
        "ws-moe::pack",
        [Moe]
    ),
    lever!(
        83,
        "Aligned direct I/O into pinned host buffers",
        Ly::Moe,
        S::Core,
        I,
        "ws-moe::pack (O_DIRECT, aligned buffers); pinning needs a GPU runtime",
        [Moe]
    ),
    lever!(
        84,
        "Expert-pack H2D ring buffers and asynchronous staging",
        Ly::Moe,
        S::Core,
        P,
        "ws-gpu::native::ring: pinned staging ring with per-slot events; scheduling tested against a late-completion model, driver glue awaiting hardware validation; not yet wired to MoE expert packs",
        [Moe, Gpu]
    ),
    lever!(
        85,
        "Cross-layer/next-layer expert delivery overlap",
        Ly::Moe,
        S::Research,
        P,
        "ws-moe::sim demonstrates the policy",
        [Moe]
    ),
    lever!(
        86,
        "Confidence/cost-aware expert prefetch",
        Ly::Moe,
        S::Core,
        I,
        "ws-moe::prefetch",
        [Moe]
    ),
    lever!(
        87,
        "Domain-specific routing tables/prototypes",
        Ly::Moe,
        S::Research,
        I,
        "ws-moe::domain (unsupervised domain discovery + per-domain tables)",
        [Moe]
    ),
    lever!(
        88,
        "Cross-request expert demand union",
        Ly::Moe,
        S::Core,
        I,
        "ws-moe::census::merge",
        [Moe, Concurrent]
    ),
    lever!(
        89,
        "Demand-weighted hot expert replication",
        Ly::Network,
        S::Core,
        I,
        "ws-swarm::curation + DemandTracker feed Swarm::replicate_hot",
        [Moe, Network]
    ),
    lever!(
        90,
        "Per-expert adaptive precision",
        Ly::Moe,
        S::Research,
        P,
        "ws-moe::precision::choose_refinements (policy)",
        [Moe]
    ),
    lever!(
        91,
        "MTP-native speculative method",
        Ly::Speculation,
        S::External,
        P,
        "ws-runtime::mtp + Engine::generate_mtp + --mtp: drafts with the checkpoint's own MiMo-style head, greedy output identical to plain generation (tested on a random tiny head); never run on a real MiMo checkpoint, speed gain unmeasured, no serve/batching wiring",
        [Mtp]
    ),
    lever!(
        92,
        "DFlash/DFlash2 block-diffusion drafting",
        Ly::Speculation,
        S::External,
        P,
        "ws-runtime::dflash + Engine::generate_dflash + --dflash: DFlash drafter (z-lab layout, read from the published source) with persistent context K/V; draft logits match an independent PyTorch re-implementation to 1.4e-6 of the logit spread over 4 rounds (published reference code not executed), greedy output equal to plain generation; never run with a real DFlash checkpoint and its target, speed unmeasured; DFlash2 and other block-diffusion variants not loaded",
        [Resident]
    ),
    lever!(
        93,
        "DSpark-style confidence-adaptive verification",
        Ly::Speculation,
        S::External,
        P,
        "ws-spec::adaptive (draft-length control)",
        [Resident]
    ),
    lever!(
        94,
        "DSpine / newer speculative method portfolio",
        Ly::Speculation,
        S::External,
        P,
        "ws-spec::portfolio is method-agnostic",
        [Resident]
    ),
    lever!(
        95,
        "N-gram and suffix speculation",
        Ly::Speculation,
        S::External,
        I,
        "ws-spec::draft::NgramDrafter",
        [Resident]
    ),
    lever!(
        96,
        "Dynamic speculative method selection",
        Ly::Speculation,
        S::Core,
        I,
        "ws-spec::portfolio::select",
        [Resident]
    ),
    lever!(
        97,
        "Target hidden-state/KV feature interface for draft and route predictor",
        Ly::Speculation,
        S::Research,
        I,
        "ws-runtime::Model::forward_hidden",
        [Resident]
    ),
    lever!(
        98,
        "CUDA graph / piecewise graph warm-up cache",
        Ly::Kernel,
        S::External,
        P,
        "ws-gpu native: per-(matrix,batch) launch-graph capture behind WEIGHTSWARM_GPU_GRAPHS=1, off by default because unmeasured; compiled only, awaiting hardware validation; single-launch graphs, not whole-layer",
        [Gpu]
    ),
    lever!(
        99,
        "Runtime kernel auto-tuning and persisted dispatch",
        Ly::Kernel,
        S::Core,
        P,
        "ws-foundry::search (CPU) + capsules persist the result",
        [Gpu]
    ),
    lever!(
        100,
        "Prefill/decode-specific kernel and scheduling profiles",
        Ly::Kernel,
        S::Core,
        P,
        "ws-runtime::batch bounded chunked prefill (prefill_budget) interleaved with decode; per-phase kernel profiles are not built",
        []
    ),
    lever!(
        101,
        "Fused sampling/logits/grammar processing",
        Ly::Kernel,
        S::Conditional,
        P,
        "ws-runtime::sampler + ws-runtime::json (JSON-constrained decoding, token filtering); not fused with the logits kernel",
        []
    ),
    lever!(
        102,
        "Local KV/prefix-cache bridge",
        Ly::Kv,
        S::Core,
        I,
        "ws-kv",
        []
    ),
    lever!(
        103,
        "Hierarchical KV residency and adaptive prefix eviction",
        Ly::Kv,
        S::Core,
        I,
        "ws-kv::cache",
        []
    ),
    lever!(
        104,
        "Per-layer K/V mixed-precision quantization",
        Ly::Kv,
        S::Conditional,
        P,
        "ws-kv::quant::plan_layers (exact per-layer allocation); the runtime stores the cache",
        [LongContext]
    ),
    lever!(
        105,
        "CPU matrix-engine-aware KV layout (TileKV class)",
        Ly::Kv,
        S::Conditional,
        P,
        "ws-runtime::kv `--kv tiled`: keys in [head_dim][8] tiles scored 8 positions per AVX2 pass (kernel 1.3-3x faster in isolation); end to end on this 2-core AVX2 box only 1.15x at 1k context and 1.02x at 4k (head_dim 64), because decode is memory-bound; AMX/other matrix engines not available to test",
        [CpuOnly]
    ),
    lever!(
        106,
        "Multi-instance/local-workgroup KV residency",
        Ly::Kv,
        S::Research,
        P,
        "ws-kv::workgroup (scoped directory, longest-prefix lookup, fetch-vs-recompute); block transfer between machines is not wired",
        []
    ),
    lever!(
        107,
        "Model cascade / specialist router",
        Ly::Workflow,
        S::Research,
        I,
        "ws-infer::cascade (threshold calibration + online recalibration)",
        []
    ),
    lever!(
        108,
        "Context compaction and prompt reuse",
        Ly::Kv,
        S::Conditional,
        P,
        "ws-runtime::engine prefix reuse and the server's engine pool reuse cached context; no summarisation/compaction of prompts",
        []
    ),
    lever!(
        109,
        "CPU BitNet-specific execution",
        Ly::Kernel,
        S::Conditional,
        P,
        "ws-quant::ternary (2-bit packed, multiplication-free matvec); no BitNet model loader",
        [CpuOnly]
    ),
    lever!(
        110,
        "Architecture-specific attention/SSM/MLA/sparse dispatch",
        Ly::Kernel,
        S::Core,
        P,
        "ws-foundry::meb detects the architecture; dispatch needs runtimes",
        [SpecialAttention]
    ),
    lever!(
        111,
        "Topology-aware local multi-GPU placement",
        Ly::Hardware,
        S::Core,
        I,
        "ws-infer::multigpu (exact DP partition) + topology::best_group",
        [MultiGpu]
    ),
    lever!(
        112,
        "Execution Capsules",
        Ly::Orchestration,
        S::Core,
        I,
        "ws-foundry::capsule",
        []
    ),
    lever!(
        113,
        "Precision-refinement cache admission",
        Ly::Moe,
        S::Research,
        I,
        "ws-moe::precision::RefinementCache",
        [Moe]
    ),
    lever!(
        114,
        "Per-request speculative confidence calibration",
        Ly::Speculation,
        S::Core,
        I,
        "ws-spec::adaptive",
        [Resident]
    ),
    lever!(
        115,
        "Cache-aware batch admission and SLO scheduler",
        Ly::Orchestration,
        S::Core,
        P,
        "ws-workflow::sched (SLO-aware admission + simulator); the runtime applies the plan",
        [Concurrent]
    ),
    lever!(
        116,
        "Hardware-supported structured sparsity (N:M/2:4)",
        Ly::Compression,
        S::Research,
        P,
        "ws-quant::sparsity 2:4 packing; sparse tensor-core dispatch needs a GPU runtime",
        [Gpu]
    ),
    lever!(
        117,
        "Activation sparsity / conditional compute",
        Ly::Compression,
        S::Research,
        P,
        "ws-quant::activation (block skipping with energy-bounded threshold); FFN integration is the runtime's",
        []
    ),
    lever!(
        118,
        "Architecture-specific sparse/MLA/SSM attention dispatch",
        Ly::Kernel,
        S::Conditional,
        P,
        "detection only (ws-foundry::meb)",
        [SpecialAttention]
    ),
    lever!(
        119,
        "Quant source-lineage and no-double-quant guard",
        Ly::Quantization,
        S::Core,
        I,
        "ws-cli quantize refuses quantized sources and records a Variant relation",
        []
    ),
    lever!(
        120,
        "Quant artifact kernel-fit validator",
        Ly::Quantization,
        S::Core,
        P,
        "ws-quant::tournament measures kernel time per artifact",
        []
    ),
];

macro_rules! edge {
    ($a:expr, $b:expr, $k:ident, $n:expr) => {
        Interaction {
            a: $a,
            b: $b,
            kind: Edge::$k,
            note: $n,
        }
    };
}

pub static INTERACTIONS: &[Interaction] = &[
    edge!(
        76,
        77,
        Synergy,
        "a format only pays off when the kernel and the on-disk layout agree"
    ),
    edge!(
        77,
        78,
        Synergy,
        "prepacked layouts exist to feed hardware-native formats"
    ),
    edge!(
        82,
        83,
        Synergy,
        "a complete contiguous block is what makes one aligned direct read enough"
    ),
    edge!(
        83,
        84,
        Synergy,
        "direct reads into pinned buffers are what the async H2D ring stages"
    ),
    edge!(
        21,
        23,
        Synergy,
        "a population prior warms the cache that cross-layer prediction then refines"
    ),
    edge!(
        23,
        86,
        Synergy,
        "predictions are only valuable once priced by the prefetch controller"
    ),
    edge!(
        26,
        86,
        Synergy,
        "the census gives the controller exact per-layer demand during prefill"
    ),
    edge!(
        88,
        29,
        Synergy,
        "demand union and cross-request aggregation fetch each expert once"
    ),
    edge!(30, 89, Synergy, "replication follows demand telemetry"),
    edge!(
        80,
        90,
        Synergy,
        "nested weights are what make per-expert precision choices cheap"
    ),
    edge!(
        90,
        113,
        Synergy,
        "refinement admission needs a value-per-byte policy"
    ),
    edge!(
        91,
        96,
        Synergy,
        "MTP is one more method for the selector to price"
    ),
    edge!(
        92,
        93,
        Synergy,
        "block drafters benefit from confidence-adaptive verification"
    ),
    edge!(
        93,
        114,
        Synergy,
        "per-request calibration is what drives the verification budget"
    ),
    edge!(
        6,
        10,
        Synergy,
        "the ladder picks a format; sensitivity allocation refines it per tensor"
    ),
    edge!(
        10,
        79,
        Synergy,
        "same allocation machinery at tensor and expert granularity"
    ),
    edge!(
        7,
        9,
        Synergy,
        "deriving locally is only sensible when the planner says it is faster"
    ),
    edge!(
        9,
        8,
        Synergy,
        "streaming derivation is one of the paths the planner prices"
    ),
    edge!(19, 20, Synergy, "the tier hierarchy hosts the expert cache"),
    edge!(
        20,
        31,
        Synergy,
        "admission control keeps speculative fetches from polluting the cache"
    ),
    edge!(
        102,
        103,
        Synergy,
        "tiering and prefix-aware eviction make the bridge worth running"
    ),
    edge!(
        62,
        16,
        Synergy,
        "the solver needs drafts and adapters described as assets"
    ),
    edge!(
        41,
        42,
        Synergy,
        "pre-warming only hides a switch if the handover can use the prepared model"
    ),
    edge!(
        44,
        63,
        Synergy,
        "adapter switching is the cheap form of task routing"
    ),
    edge!(
        32,
        33,
        Synergy,
        "hedging is what turns many sources into low tail latency"
    ),
    edge!(
        33,
        34,
        Synergy,
        "erasure coding provides the independent sources hedging needs"
    ),
    edge!(
        35,
        36,
        Synergy,
        "grouping by tensor makes coalescing effective"
    ),
    edge!(
        1,
        16,
        Conflict,
        "drafts compete with the target and adapters for scarce VRAM"
    ),
    edge!(
        1,
        115,
        Conflict,
        "speculation raises verification load; at high concurrency it can lower goodput"
    ),
    edge!(
        98,
        16,
        Conflict,
        "captured graphs reserve memory the resident set could use"
    ),
    edge!(
        86,
        19,
        Conflict,
        "prefetching can evict useful resident data"
    ),
    edge!(
        14,
        100,
        Conflict,
        "large batches trade per-request latency for aggregate throughput"
    ),
    edge!(
        6,
        80,
        Conflict,
        "a nested base shrinks the ladder's fit but adds refinement traffic"
    ),
    edge!(
        27,
        28,
        Conflict,
        "both claim the same compute slack to hide misses"
    ),
    edge!(
        24,
        97,
        Conditional,
        "hidden-state prediction needs the runtime interface"
    ),
    edge!(
        25,
        97,
        Conditional,
        "draft-to-route prediction needs target features, not token identity"
    ),
    edge!(
        21,
        52,
        Conditional,
        "a prior helps only until local routing evidence overrides it"
    ),
    edge!(
        84,
        18,
        Conditional,
        "ring staging may be replaced by direct paths where hardware allows"
    ),
    edge!(
        8,
        60,
        Conditional,
        "streaming transforms need backpressure so conversion never starves inference"
    ),
    edge!(
        43,
        56,
        Conditional,
        "deltas only help where fine-tunes really change few weights"
    ),
    edge!(
        12,
        99,
        Conditional,
        "autotuned dispatch must be re-run when drivers or runtimes change"
    ),
];

pub fn lever(id: u16) -> Option<&'static Lever> {
    LEVERS.iter().find(|l| l.id == id)
}

pub fn interactions_of(id: u16) -> Vec<&'static Interaction> {
    INTERACTIONS
        .iter()
        .filter(|e| e.a == id || e.b == id)
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Coverage {
    pub implemented: usize,
    pub partial: usize,
    pub planned: usize,
    pub out_of_scope: usize,
}

pub fn coverage() -> Coverage {
    let n = |i: Impl| LEVERS.iter().filter(|l| l.implementation == i).count();
    Coverage {
        implemented: n(I),
        partial: n(P),
        planned: n(L),
        out_of_scope: n(O),
    }
}

/// The levers that apply in `ctx`, in id order, excluding explicit non-goals.
pub fn applicable(ctx: &Context<'_>) -> Vec<&'static Lever> {
    LEVERS
        .iter()
        .filter(|l| l.status != Status::NonGoal && l.evaluate(ctx) == Verdict::Applies)
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Finding {
    pub kind: Edge,
    pub a: u16,
    pub b: u16,
    pub note: &'static str,
}

/// Reviews a chosen set of levers: conflicts that need arbitration and
/// synergies whose partner is missing from the set.
pub fn review(selected: &BTreeSet<u16>) -> Vec<Finding> {
    let mut out = Vec::new();
    for e in INTERACTIONS {
        let (has_a, has_b) = (selected.contains(&e.a), selected.contains(&e.b));
        match e.kind {
            Edge::Conflict if has_a && has_b => out.push(Finding {
                kind: Edge::Conflict,
                a: e.a,
                b: e.b,
                note: e.note,
            }),
            Edge::Synergy if has_a != has_b => out.push(Finding {
                kind: Edge::Synergy,
                a: if has_a { e.a } else { e.b },
                b: if has_a { e.b } else { e.a },
                note: e.note,
            }),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meb::Capabilities;

    #[test]
    fn the_registry_is_complete_and_consistent() {
        assert_eq!(LEVERS.len(), 120);
        for (i, l) in LEVERS.iter().enumerate() {
            assert_eq!(l.id as usize, i + 1, "ids must be 1..=120 in order");
            assert!(!l.name.is_empty() && !l.module.is_empty());
            // honest bookkeeping: only non-goals are out of scope
            assert_eq!(
                l.implementation == Impl::OutOfScope,
                l.status == Status::NonGoal,
                "lever {}",
                l.id
            );
        }
        let names: BTreeSet<_> = LEVERS.iter().map(|l| l.name).collect();
        assert_eq!(names.len(), 120, "no duplicate lever names");
        let c = coverage();
        assert_eq!(c.implemented + c.partial + c.planned + c.out_of_scope, 120);
        assert_eq!(c.out_of_scope, 2);
        assert!(c.implemented >= 40, "{c:?}");
        assert!(lever(112).unwrap().name == "Execution Capsules" && lever(121).is_none());
    }

    #[test]
    fn interaction_graph_is_well_formed() {
        let mut seen = BTreeSet::new();
        for e in INTERACTIONS {
            assert!(
                lever(e.a).is_some() && lever(e.b).is_some(),
                "edge {}–{} references a missing lever",
                e.a,
                e.b
            );
            assert_ne!(e.a, e.b);
            assert!(
                seen.insert((e.a.min(e.b), e.a.max(e.b), e.kind as u8)),
                "duplicate edge {}–{}",
                e.a,
                e.b
            );
            assert!(!e.note.is_empty());
        }
        assert!(interactions_of(86).len() >= 3);
        assert!(
            INTERACTIONS
                .iter()
                .filter(|e| e.kind == Edge::Conflict)
                .count()
                >= 5
        );
    }

    fn ctx<'a>(caps: &'a Capabilities) -> Context<'a> {
        Context {
            caps,
            has_gpu: true,
            multi_gpu: false,
            resident: true,
            concurrency: 1,
            context_len: 4096,
            network: false,
            local_model: false,
            draft_available: false,
        }
    }

    #[test]
    fn applicability_follows_the_model_and_the_machine() {
        let dense = Capabilities {
            ffn: [Ffn::Dense].into(),
            attention: [Attention::Gqa].into(),
            ..Default::default()
        };
        let moe = Capabilities {
            ffn: [Ffn::Moe].into(),
            attention: [Attention::Gqa].into(),
            mtp: true,
            ..Default::default()
        };
        let moe_ids = [20u16, 23, 26, 82, 86];
        let a = applicable(&ctx(&dense));
        let b = applicable(&Context {
            resident: false,
            ..ctx(&moe)
        });
        assert!(
            moe_ids.iter().all(|id| !a.iter().any(|l| l.id == *id)),
            "MoE levers must not apply to a dense model"
        );
        assert!(
            moe_ids.iter().all(|id| b.iter().any(|l| l.id == *id)),
            "…and must apply to an oversubscribed MoE"
        );
        assert!(
            a.iter().any(|l| l.id == 5) && !b.iter().any(|l| l.id == 5),
            "speculation needs a resident model"
        );
        assert!(
            applicable(&ctx(&moe)).iter().any(|l| l.id == 91),
            "MTP applies when heads exist"
        );
        assert!(!a.iter().any(|l| l.id == 91));
        assert!(
            !a.iter().any(|l| l.id == 68 || l.id == 70),
            "non-goals are never offered"
        );
        // the same model on a CPU-only, networked, multi-request machine
        let cpu = Context {
            has_gpu: false,
            network: true,
            concurrency: 8,
            ..ctx(&dense)
        };
        let ids: BTreeSet<u16> = applicable(&cpu).iter().map(|l| l.id).collect();
        assert!(ids.contains(&105) && ids.contains(&109) && ids.contains(&32) && ids.contains(&15));
        assert!(
            !ids.contains(&12) && !ids.contains(&84),
            "GPU-only levers drop out"
        );
        assert_eq!(
            lever(110).unwrap().evaluate(&ctx(&dense)),
            Verdict::NotApplicable(Req::SpecialAttention)
        );
        let mla = Capabilities {
            attention: [Attention::Mla].into(),
            ..Default::default()
        };
        assert_eq!(lever(110).unwrap().evaluate(&ctx(&mla)), Verdict::Applies);
    }

    #[test]
    fn review_flags_conflicts_and_missing_partners() {
        let chosen: BTreeSet<u16> = [1, 16, 82, 86, 19].into();
        let f = review(&chosen);
        assert!(
            f.iter()
                .any(|x| x.kind == Edge::Conflict && (x.a, x.b) == (1, 16)),
            "{f:?}"
        );
        assert!(
            f.iter()
                .any(|x| x.kind == Edge::Conflict && (x.a, x.b) == (86, 19))
        );
        // 82 without its direct-I/O partner 83 is flagged as a missed synergy
        assert!(
            f.iter()
                .any(|x| x.kind == Edge::Synergy && x.a == 82 && x.b == 83)
        );
        assert!(review(&BTreeSet::new()).is_empty());
    }
}
