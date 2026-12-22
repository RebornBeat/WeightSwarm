//! `weightswarm`: import, inspect, verify, stream and export models through
//! the content-addressed store.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

mod delta_cmd;
mod expertpack;
mod foundry_cmd;
mod plan_cmd;
mod run_cmd;
mod web_cmd;

use clap::{Parser, Subcommand};
use serde::Serialize;
use ws_core::builder::{ImportOptions, NullSink, import_path};
use ws_core::signing::{Envelope, Keypair, PublicKey};
use ws_core::{Error, ObjectId, Result};
use ws_foundry::capsule::{Capsule, SignedCapsule};
use ws_provider::{Lane, ProviderConfig, ReadOptions, WeightProvider};
use ws_quant::formats::Format;
use ws_store::{LinkFile, LinkRecord, ObjectStore, StoreSink};

#[derive(Parser)]
#[command(
    name = "weightswarm",
    version,
    about = "Content-addressed model weight store and streaming provider"
)]
struct Cli {
    /// Store directory (default: $WEIGHTSWARM_HOME or the XDG data dir).
    #[arg(long, global = true, env = "WEIGHTSWARM_HOME")]
    home: Option<PathBuf>,
    /// Increase log verbosity (-v info, -vv debug).
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    verbose: u8,
    /// Context window to allocate for run/chat/serve/check (default: the model's, at most 8192).
    #[arg(long, global = true, env = "WEIGHTSWARM_CTX")]
    ctx: Option<usize>,
    /// With --stream-budget: memory for the expert cache of mixture-of-experts models (default: the stream budget).
    #[arg(long, global = true, value_parser = parse_size)]
    expert_budget: Option<u64>,
    /// Fold --adapter into the weights at load time instead of applying it on every token.
    #[arg(long, global = true)]
    merge_adapter: bool,
    /// Run matrix products on the GPU (CUDA, ROCm, or Vulkan/Metal/DX12 through wgpu): weights go to the device as the model loads.
    #[arg(long, global = true, env = "WEIGHTSWARM_GPU")]
    gpu: bool,
    /// With --gpu: accept a software-emulated device (slower than the CPU kernels; for testing).
    #[arg(long, global = true)]
    gpu_software: bool,
    /// With --gpu: which backend. `auto` tries CUDA, then ROCm, then wgpu (Vulkan/Metal/DX12) and uses the first that opens and passes its on-device self-test.
    #[arg(
        long,
        global = true,
        env = "WEIGHTSWARM_GPU_BACKEND",
        default_value = "auto"
    )]
    gpu_backend: ws_gpu::BackendChoice,
    /// Where new memory is allocated: `local` (kernel default), `expansion` (prefer CXL/persistent-memory nodes, the ones with memory and no CPUs), or `interleave` (spread pages over every node). Linux only; a machine without the tier stays local and says so.
    #[arg(long, global = true, env = "WEIGHTSWARM_MEM_POLICY")]
    mem_policy: Option<ws_core::memtier::Policy>,
    /// With --stream-budget: write the layer load/compute timeline (JSON) here after `run`.
    #[arg(long, global = true)]
    stream_trace: Option<PathBuf>,
    /// Log format: `text` (default) or `json` (one object per line, for log collectors).
    #[arg(long, global = true, value_enum, default_value_t = LogFormat::Text, env = "WEIGHTSWARM_LOG_FORMAT")]
    log_format: LogFormat,
    /// Append logs to this file instead of standard error (created with owner-only permissions where the platform has them).
    #[arg(long, global = true, env = "WEIGHTSWARM_LOG_FILE")]
    log_file: Option<PathBuf>,
    /// Multiply Q8_0 and Q4_0 weights with activations quantized to int8 (AVX2 integer dot products): faster, but
    /// the activations are rounded to 8 bits, so results differ slightly from the default float path.
    #[arg(long, global = true, env = "WEIGHTSWARM_INT8_ACT")]
    int8_act: bool,
    /// Keep float activations for Q8_0/Q4_0 weights. `run`, `chat` and `serve` otherwise quantize activations to int8
    /// (as llama.cpp does): the float path decodes every weight row to f32 first and measured about half the
    /// weight-streaming rate of the int8 path on the benchmark machine.
    #[arg(long, global = true, env = "WEIGHTSWARM_FLOAT_ACT")]
    float_act: bool,
    /// Connections kept per peer (default 1). More than one gives parallel transfers independent congestion
    /// windows on lossy or long paths; extra connections open only while the existing ones are busy.
    #[arg(
        long,
        global = true,
        default_value_t = 1,
        env = "WEIGHTSWARM_CONNECTIONS_PER_PEER"
    )]
    connections_per_peer: usize,
    /// Serve at the `--quantize` precision (say q4_0, which loads fast and fits in little memory), then replace each
    /// layer with a copy in this format (say q8_0) in the background while requests are being answered.
    /// Tokens generated before a layer is replaced used the old weights; the embedding stays as loaded.
    #[arg(long, global = true, env = "WEIGHTSWARM_UPGRADE_PRECISION")]
    upgrade_precision: Option<String>,
    /// Draft with Medusa heads from this file (see `train-heads`) during `run`: output is unchanged, passes are fewer
    /// when the heads guess well.
    #[arg(long, global = true, env = "WEIGHTSWARM_MEDUSA")]
    medusa: Option<PathBuf>,
    /// Tokens the Medusa heads draft per pass (at most the number of heads in the file).
    #[arg(long, global = true, default_value_t = 3)]
    medusa_gamma: usize,
    /// Draft with the checkpoint's own multi-token-prediction head (MiMo-style `model.mtp_layers`) during `run`. Output is
    /// unchanged; passes are fewer when the head guesses well. Fails if the checkpoint has no such head.
    #[arg(long, global = true, env = "WEIGHTSWARM_MTP")]
    mtp: bool,
    /// Draft with an EAGLE-1 head stored under this reference (convert with `scripts/convert_eagle.py`, then `import`).
    /// Output is unchanged; passes are fewer when the head guesses well. Uses --mtp-gamma.
    #[arg(long, global = true, env = "WEIGHTSWARM_EAGLE")]
    eagle: Option<String>,
    /// Draft with a DFlash block-diffusion drafter stored under this reference (a `z-lab/*-DFlash-*` checkpoint
    /// imported with `import`). Output is unchanged; passes are fewer when the drafter guesses well.
    #[arg(long, global = true, env = "WEIGHTSWARM_DFLASH")]
    dflash: Option<String>,
    /// Tokens the MTP head drafts per pass.
    #[arg(long, global = true, default_value_t = 3)]
    mtp_gamma: usize,
    /// With --gpu: smallest matrix (in weights) worth offloading.
    #[arg(long, global = true, default_value_t = 65536)]
    gpu_min: usize,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Index a model file or directory and register its manifest.
    Import {
        path: PathBuf,
        /// Model name (default: file or directory name).
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value = "local")]
        revision: String,
        #[arg(long)]
        license: Option<String>,
        /// Provenance note, e.g. the upstream URL.
        #[arg(long)]
        source: Option<String>,
        /// Copy chunks into the store instead of serving them from the original files.
        #[arg(long)]
        copy: bool,
        /// Sign the manifest with this secret-key file.
        #[arg(long)]
        sign: Option<PathBuf>,
        /// Do not pin (copy mode pins by default, making the model non-evictable).
        #[arg(long)]
        no_pin: bool,
    },
    /// List stored manifests.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Show one manifest.
    Show {
        reference: String,
        #[arg(long)]
        tensors: bool,
        #[arg(long)]
        json: bool,
    },
    /// Check signatures (with --trust) and that every chunk is obtainable and intact.
    Verify {
        reference: String,
        /// Trusted signer public key (hex); repeatable.
        #[arg(long = "trust")]
        trust: Vec<String>,
        /// Number of distinct trusted signatures required.
        #[arg(long, default_value_t = 1)]
        threshold: usize,
    },
    /// Reconstruct the model's files into a directory.
    Export { reference: String, dest: PathBuf },
    /// Read one tensor through the provider.
    Tensor {
        reference: String,
        name: String,
        /// Write the raw tensor bytes here.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Time cold and warm sequential reads of every tensor.
    Bench {
        reference: String,
        #[arg(long, default_value_t = 2)]
        passes: usize,
        /// RAM cache budget, e.g. 2GiB.
        #[arg(long, default_value = "1GiB", value_parser = parse_size)]
        ram: u64,
    },
    /// Generate an Ed25519 signing key.
    Keygen { out: PathBuf },
    /// Add a signature to a stored manifest.
    Sign {
        reference: String,
        #[arg(long)]
        key: PathBuf,
    },
    /// Protect a manifest's objects from eviction.
    Pin { reference: String },
    /// Allow a manifest's objects to be evicted.
    Unpin { reference: String },
    /// Remove a manifest (run `gc` to reclaim its objects).
    Rm { reference: String },
    /// Remove orphaned objects; with --budget also evict unpinned objects.
    Gc {
        #[arg(long, value_parser = parse_size)]
        budget: Option<u64>,
    },
    /// Store summary.
    Status,
    /// Register a model that lives behind HTTPS (a web seed): the file is streamed once to build its
    /// manifest; afterwards chunks are fetched from the origin on demand, verified like any other source.
    ImportUrl {
        /// `NAME=URL` or a bare URL (its last path segment names the file). Repeat for several files.
        #[arg(required = true)]
        files: Vec<String>,
        #[arg(long)]
        name: String,
        #[arg(long, default_value = "web")]
        revision: String,
        #[arg(long)]
        license: Option<String>,
        /// Environment variable holding a bearer token for the origin (the token itself is never stored).
        #[arg(long)]
        token_env: Option<String>,
        /// Keep the chunks on disk as they are read (default: store only the manifest, for disks too small for the model).
        #[arg(long)]
        copy: bool,
    },
    /// Register files of a Hugging Face repository as a web seed (see import-url).
    ImportHf {
        repo: String,
        /// Files to include: exact names or `*.suffix` patterns (default: all).
        #[arg(long = "include")]
        include: Vec<String>,
        #[arg(long, default_value = "main")]
        revision: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value = "HF_TOKEN")]
        token_env: String,
        #[arg(long)]
        copy: bool,
    },
    /// Generate text from a stored Llama-family model on the CPU.
    Run {
        reference: String,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_new: usize,
        /// 0 for greedy decoding.
        #[arg(long, default_value_t = 0.8)]
        temperature: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Attention heads, when the model has no config.json.
        #[arg(long)]
        heads: Option<usize>,
        /// Re-quantize on load: q8_0, q5_0, q4_0, ...
        #[arg(long)]
        quantize: Option<String>,
        /// KV cache format: f32 or q8_0.
        #[arg(long, default_value = "f32")]
        kv: String,
        /// tokenizer.json (defaults to the one stored with the model).
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// config.json (defaults to the one stored with the model).
        #[arg(long)]
        config: Option<PathBuf>,
        /// Speculative decoding with an n-gram drafter proposing this many tokens.
        #[arg(long)]
        speculative: Option<usize>,
        /// Lookahead (Jacobi) decoding, exact like plain decoding: `WINDOW,NGRAM,CANDIDATES` (any suffix may be omitted; default 0,4,2: n-gram continuations only).
        #[arg(long, value_name = "W,N,G", num_args = 0..=1, default_missing_value = "0,4,2")]
        lookahead: Option<String>,
        /// A stored LoRA adapter (a PEFT directory imported as its own model) to apply.
        #[arg(long)]
        adapter: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
        /// Stream layers on demand within this much memory (e.g. 2GiB) instead of loading the whole model.
        #[arg(long, value_parser = parse_size)]
        stream_budget: Option<u64>,
        /// Layers to prefetch ahead while streaming.
        #[arg(long, default_value_t = 2)]
        prefetch: usize,
    },
    /// Print the token ids the model's tokenizer produces for a text.
    Tokenize {
        reference: String,
        #[arg(long)]
        text: String,
        /// Prepend the BOS token when the model expects one.
        #[arg(long)]
        bos: bool,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
    },
    /// Train Medusa draft heads for a stored model (self-distillation: the model's own greedy text), write them to a file for `--medusa`.
    TrainHeads {
        reference: String,
        /// Where to write the heads file.
        #[arg(long)]
        out: PathBuf,
        /// How many heads (tokens drafted beyond the model's own next one).
        #[arg(long, default_value_t = 3)]
        num_heads: usize,
        /// Sequences to generate and train on.
        #[arg(long, default_value_t = 64)]
        samples: usize,
        /// Tokens per training sequence.
        #[arg(long, default_value_t = 64)]
        length: usize,
        #[arg(long, default_value_t = 10)]
        epochs: usize,
        #[arg(long, default_value_t = 0.01)]
        lr: f32,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// A text file whose passages seed the generated sequences (default: pseudo-random token prompts).
        #[arg(long)]
        corpus: Option<PathBuf>,
        #[arg(long)]
        heads: Option<usize>,
        #[arg(long)]
        quantize: Option<String>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Compare a model's logits on fixed token ids with another implementation's.
    Check {
        reference: String,
        /// Comma-separated token ids.
        #[arg(long, value_delimiter = ',', required = true)]
        tokens: Vec<u32>,
        /// JSON `{"top": [[token, logit], ...]}` from the reference implementation.
        #[arg(long)]
        expect: Option<PathBuf>,
        #[arg(long, default_value_t = 10)]
        top: usize,
        /// Largest accepted absolute logit difference.
        #[arg(long, default_value_t = 0.05)]
        tolerance: f32,
        #[arg(long)]
        heads: Option<usize>,
        #[arg(long)]
        quantize: Option<String>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
        /// A stored LoRA adapter (a PEFT directory imported as its own model) to apply.
        #[arg(long)]
        adapter: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Talk to a stored model interactively (reads lines from stdin).
    Chat {
        reference: String,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = 256)]
        max_new: usize,
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value = "f32")]
        kv: String,
        #[arg(long)]
        heads: Option<usize>,
        #[arg(long)]
        quantize: Option<String>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
        /// A stored LoRA adapter (a PEFT directory imported as its own model) to apply.
        #[arg(long)]
        adapter: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long, value_parser = parse_size)]
        stream_budget: Option<u64>,
        #[arg(long, default_value_t = 2)]
        prefetch: usize,
    },
    /// Serve a stored Llama-family model over an OpenAI-compatible HTTP API.
    Serve {
        reference: String,
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Require `Authorization: Bearer <key>` (also read from WEIGHTSWARM_API_KEY).
        #[arg(long, env = "WEIGHTSWARM_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        /// Model name reported by /v1/models.
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value_t = 4)]
        max_concurrent: usize,
        #[arg(long, default_value = "f32")]
        kv: String,
        #[arg(long)]
        speculative: Option<usize>,
        /// Lookahead (Jacobi) decoding, exact like plain decoding: `WINDOW,NGRAM,CANDIDATES`.
        #[arg(long, value_name = "W,N,G", num_args = 0..=1, default_missing_value = "0,4,2")]
        lookahead: Option<String>,
        #[arg(long)]
        heads: Option<usize>,
        #[arg(long)]
        quantize: Option<String>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
        /// A stored LoRA adapter (a PEFT directory imported as its own model) to apply.
        #[arg(long)]
        adapter: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
        /// Stream layers on demand within this much memory (e.g. 2GiB) instead of loading the whole model.
        #[arg(long, value_parser = parse_size)]
        stream_budget: Option<u64>,
        /// Layers to prefetch ahead while streaming.
        #[arg(long, default_value_t = 2)]
        prefetch: usize,
    },
    /// Compressed differences between a fine-tune and its base.
    Delta {
        #[command(subcommand)]
        cmd: DeltaCmd,
    },
    /// Check this machine and store: CPU kernels, memory, disk, stored models, what a model would need.
    Doctor,
    /// The acceleration-lever registry: what exists, what applies, what is built.
    Levers {
        /// all | implemented | partial | planned | out-of-scope
        #[arg(long)]
        filter: Option<String>,
        /// Show only levers that apply to this stored model on this machine.
        #[arg(long = "for")]
        for_model: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Analyse and tune models for this machine.
    Foundry {
        #[command(subcommand)]
        cmd: FoundryCmd,
    },
    /// Signed execution recipes.
    Capsule {
        #[command(subcommand)]
        cmd: CapsuleCmd,
    },
    /// Describe this machine's compute and memory.
    Probe {
        #[arg(long)]
        json: bool,
    },
    /// Choose the variant, backend and placement to run a model.
    Plan {
        reference: String,
        /// interactive | max-speed | throughput | quality | memory | balanced
        #[arg(long, default_value = "balanced")]
        profile: String,
        #[arg(long, default_value_t = 512)]
        prompt_tokens: u32,
        #[arg(long, default_value_t = 256)]
        output_tokens: u32,
        #[arg(long, default_value_t = 1)]
        concurrency: u32,
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Minimum acceptable quality relative to full precision (0..1).
        #[arg(long)]
        quality_floor: Option<f64>,
        /// Hardware description JSON (from `probe --json`) instead of probing.
        #[arg(long)]
        hardware: Option<PathBuf>,
        /// Per-variant quality, e.g. `--quality model-q4@q4_0=0.96`; replaces the estimate.
        #[arg(long = "quality")]
        quality: Vec<String>,
        #[arg(long)]
        layers: Option<u32>,
        #[arg(long)]
        kv_heads: Option<u32>,
        #[arg(long)]
        head_dim: Option<u32>,
        #[arg(long)]
        json: bool,
    },
    /// Build, verify and benchmark expert packs (aligned per-expert blocks).
    Expertpack {
        #[command(subcommand)]
        cmd: PackCmd,
    },
    /// Quantize a stored model into a GGUF artifact and register it as a
    /// variant of its source.
    Quantize {
        reference: String,
        /// Target format (q8_0, q5_1, q5_0, q4_1, q4_0, f16).
        #[arg(long, conflicts_with = "budget")]
        format: Option<String>,
        /// Mixed precision: pick the best format per tensor within this size.
        #[arg(long, value_parser = parse_size)]
        budget: Option<u64>,
        /// Output .gguf path.
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        revision: Option<String>,
    },
    /// Run a swarm node: serve what this store holds and help other peers.
    Node {
        /// UDP address to listen on.
        #[arg(long, default_value = "0.0.0.0:7447")]
        listen: std::net::SocketAddr,
        /// Seed peers as `<node-id>@<host:port>`; repeatable.
        #[arg(long = "seed")]
        seeds: Vec<String>,
        /// Discover and serve peers on the local network.
        #[arg(long)]
        lan: bool,
        /// Upload cap, e.g. 20MB (per second). Default: unlimited.
        #[arg(long, value_parser = parse_size)]
        upload_limit: Option<u64>,
        /// Serve Prometheus metrics at `GET /metrics` on this TCP address (e.g. 127.0.0.1:9477). Off by default.
        #[arg(long)]
        metrics_addr: Option<std::net::SocketAddr>,
        /// Trusted plan-signing key (hex public key); repeatable. Without
        /// any, plans from anyone are accepted (private swarms only).
        #[arg(long = "trust")]
        trust: Vec<String>,
    },
    /// Fetch a model by manifest root from the swarm into the local store.
    Pull {
        /// Manifest root id (hex).
        root: String,
        #[arg(long = "seed", required = true)]
        seeds: Vec<String>,
        /// Also fetch and accept the erasure plan so fragments can be used.
        #[arg(long)]
        plan: bool,
        #[arg(long = "trust")]
        trust: Vec<String>,
        /// Require this many signatures from --trust keys on the manifest.
        #[arg(long, default_value_t = 0)]
        threshold: usize,
        /// Skip downloading the weights; fetch only the manifest (and plan).
        #[arg(long)]
        manifest_only: bool,
    },
    /// Erasure-code a stored model and distribute fragments to peers.
    Publish {
        reference: String,
        #[arg(long = "seed", required = true)]
        seeds: Vec<String>,
        /// Reconstruction threshold k.
        #[arg(long, default_value_t = 4)]
        k: u16,
        /// Total fragments n (≥ k).
        #[arg(long, default_value_t = 8)]
        n: u16,
        /// Copies of each fragment.
        #[arg(long, default_value_t = 1)]
        replication: usize,
        /// Sign the plan with this key file.
        #[arg(long)]
        sign: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum DeltaCmd {
    /// Write the compressed difference of `target` from `base`.
    Create {
        base: String,
        target: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Rebuild the target model's files from a delta and its base.
    Apply {
        base: String,
        delta: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Register the rebuilt model (linked in place) in the store.
        #[arg(long)]
        register: bool,
    },
}

#[derive(Subcommand)]
enum FoundryCmd {
    /// Print a model's execution blueprint.
    Analyze { reference: String },
    /// Benchmark kernel schedules/formats on this machine and keep real wins only.
    Tune {
        reference: String,
        /// Baseline weight format.
        #[arg(long, default_value = "q4_0")]
        format: String,
        /// Also try these formats (comma-separated), subject to the error budget.
        #[arg(long, value_delimiter = ',')]
        also: Vec<String>,
        #[arg(long)]
        rows: Option<usize>,
        #[arg(long)]
        cols: Option<usize>,
        #[arg(long, default_value_t = 12)]
        rounds: usize,
        /// Relative output error allowed for lossy candidates.
        #[arg(long, default_value_t = 0.25)]
        max_error: f64,
        /// Sign a winning capsule with this key and register it.
        #[arg(long)]
        publish_with: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum CapsuleCmd {
    /// List registered capsules.
    List,
    /// Show one capsule (id prefix).
    Show { id: String },
    /// Verify and register a signed capsule file.
    Publish {
        file: PathBuf,
        #[arg(long = "trust", required = true)]
        trust: Vec<String>,
        #[arg(long, default_value_t = 1)]
        threshold: usize,
    },
    /// Sign a recipe (JSON) with a key, writing the signed capsule.
    Sign {
        recipe: PathBuf,
        #[arg(long)]
        key: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Choose the best usable capsule for a model on this machine.
    Select {
        reference: String,
        #[arg(long, default_value = "decode")]
        target: String,
        #[arg(long = "trust", required = true)]
        trust: Vec<String>,
        #[arg(long, default_value_t = 1)]
        threshold: usize,
        #[arg(long)]
        hardware: Option<PathBuf>,
    },
    /// Withdraw a capsule.
    Revoke {
        id: String,
        #[arg(long)]
        reason: String,
    },
}

#[derive(Subcommand)]
enum PackCmd {
    /// Build a pack from a stored MoE model.
    Build {
        reference: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 4096)]
        align: u64,
    },
    /// Check every block's digest.
    Verify { pack: PathBuf },
    /// Compare buffered and direct-I/O read throughput.
    Bench {
        pack: PathBuf,
        #[arg(long, default_value_t = 3)]
        rounds: usize,
    },
}

fn parse_size(s: &str) -> std::result::Result<u64, String> {
    let t = s.trim().to_ascii_lowercase();
    let t = t.trim_end_matches('b').trim_end_matches('i');
    let (num, mult) = match t.chars().last() {
        Some('k') => (&t[..t.len() - 1], 1u64 << 10),
        Some('m') => (&t[..t.len() - 1], 1 << 20),
        Some('g') => (&t[..t.len() - 1], 1 << 30),
        Some('t') => (&t[..t.len() - 1], 1 << 40),
        _ => (t, 1),
    };
    let n: f64 = num
        .trim()
        .parse()
        .map_err(|_| format!("invalid size '{s}'"))?;
    if n < 0.0 || !n.is_finite() {
        return Err(format!("invalid size '{s}'"));
    }
    Ok((n * mult as f64) as u64)
}

fn human(bytes: u64) -> String {
    const U: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut i = 0;
    while v >= 1024.0 && i < U.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.2} {}", U[i])
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn load_key(path: &Path) -> Result<Keypair> {
    Keypair::from_secret_hex(&std::fs::read_to_string(path)?)
}

fn print_json<T: Serialize>(v: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(v)?);
    Ok(())
}

fn write_secret(path: &Path, contents: &str) -> Result<()> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    let mut f = opts.open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            Error::Store(format!(
                "{} already exists; refusing to overwrite a key",
                path.display()
            ))
        } else {
            e.into()
        }
    })?;
    f.write_all(contents.as_bytes())?;
    f.write_all(b"\n")?;
    Ok(())
}

#[derive(Serialize)]
struct ListRow {
    root: String,
    name: String,
    revision: String,
    bytes: u64,
    files: usize,
    tensors: usize,
    signatures: usize,
    pinned: bool,
    missing_chunks: usize,
}

fn parse_contact(s: &str) -> Result<ws_net::Contact> {
    let (id, addr) = s
        .split_once('@')
        .ok_or_else(|| Error::Store(format!("seed '{s}' must look like <node-id>@<host:port>")))?;
    let raw = hex::decode(id).map_err(|e| Error::Store(format!("bad node id in '{s}': {e}")))?;
    let id: [u8; 32] = raw
        .try_into()
        .map_err(|_| Error::Store(format!("node id in '{s}' must be 32 bytes")))?;
    let addr = std::net::ToSocketAddrs::to_socket_addrs(addr)
        .map_err(|e| Error::Store(format!("bad address in '{s}': {e}")))?
        .next()
        .ok_or_else(|| Error::Store(format!("'{s}' does not resolve")))?;
    Ok(ws_net::Contact {
        id: ws_net::NodeId(id),
        addr,
    })
}

fn load_identity(home: &Path) -> Result<ws_net::Identity> {
    let path = home.join("node.key");
    match std::fs::read_to_string(&path) {
        Ok(s) => ws_net::Identity::from_secret_hex(&s).map_err(|e| Error::Store(e.to_string())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let id = ws_net::Identity::generate().map_err(|e| Error::Store(e.to_string()))?;
            write_secret(&path, &id.secret_hex())?;
            Ok(id)
        }
        Err(e) => Err(e.into()),
    }
}

fn trust_policy(keys: &[String], threshold: usize) -> Result<ws_swarm::TrustPolicy> {
    if keys.is_empty() {
        return Ok(ws_swarm::TrustPolicy::Anyone);
    }
    let keys: Vec<PublicKey> = keys
        .iter()
        .map(|k| PublicKey::from_hex(k))
        .collect::<Result<_>>()?;
    Ok(ws_swarm::TrustPolicy::Keys {
        keys,
        threshold: threshold.max(1),
    })
}

static CONNECTIONS_PER_PEER: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(1);

async fn start_swarm(
    home: &Path,
    listen: std::net::SocketAddr,
    trust: ws_swarm::TrustPolicy,
    lan: bool,
    upload: Option<u64>,
) -> Result<std::sync::Arc<ws_swarm::Swarm>> {
    let identity = load_identity(home)?;
    let mut cfg = ws_swarm::SwarmConfig::new(home.to_path_buf(), trust);
    cfg.listen = listen;
    cfg.node.connections_per_peer = CONNECTIONS_PER_PEER.load(std::sync::atomic::Ordering::Relaxed);
    if let Some(u) = upload {
        cfg.upload_bps = u;
    }
    if lan {
        cfg.lan = Some(ws_swarm::lan::LanConfig::standard());
    }
    ws_swarm::Swarm::start(identity, cfg).await
}

/// Quantizes every eligible tensor of `provider`'s model into `out` and
/// registers the result (linked, zero-copy) as a variant of `source`.
#[allow(clippy::too_many_arguments)]
async fn quantize_model(
    store: &ObjectStore,
    provider: &WeightProvider,
    source: &ObjectId,
    format: Option<&str>,
    budget: Option<u64>,
    out: &Path,
    name: Option<String>,
    revision: Option<String>,
) -> Result<String> {
    use ws_quant::alloc::{TensorOption, TensorSpec, allocate};
    use ws_quant::formats::{Format, QuantMatrix};
    use ws_quant::gguf::{Meta, OutTensor};

    let env = store.load_envelope(source)?;
    let src = &env.manifest;
    let fixed = match format {
        Some(f) => {
            Some(Format::parse(f).ok_or_else(|| Error::Store(format!("unknown format '{f}'")))?)
        }
        None if budget.is_none() => return Err(Error::Store("give --format or --budget".into())),
        None => None,
    };

    // classify tensors: 2-D float matrices with block-aligned rows are
    // quantizable; everything else is carried as F32
    struct Plan {
        name: String,
        shape: Vec<u64>,
        dtype: String,
        quantizable: bool,
    }
    let plans: Vec<Plan> = src
        .tensors
        .iter()
        .filter(|t| src.files[t.file as usize].kind == ws_core::manifest::FileKind::Safetensors)
        .map(|t| Plan {
            name: t.name.clone(),
            shape: t.shape.clone(),
            dtype: t.dtype.clone(),
            quantizable: t.shape.len() == 2
                && t.shape[1] % 32 == 0
                && matches!(t.dtype.as_str(), "F32" | "F16" | "BF16"),
        })
        .collect();
    if plans.is_empty() {
        return Err(Error::Store(
            "source model has no safetensors tensors to quantize".into(),
        ));
    }
    for p in plans.iter().filter(|p| !p.quantizable) {
        if !matches!(p.dtype.as_str(), "F32" | "F16" | "BF16") {
            return Err(Error::Store(format!(
                "tensor '{}' has unsupported dtype {}",
                p.name, p.dtype
            )));
        }
    }

    // choose a format per quantizable tensor
    let mut chosen: HashMap<String, Format> = HashMap::new();
    if let Some(f) = fixed {
        for p in plans.iter().filter(|p| p.quantizable) {
            chosen.insert(p.name.clone(), f);
        }
    } else if let Some(budget) = budget {
        let mut specs = Vec::new();
        let mut fixed_bytes = 0u64;
        for p in &plans {
            let elems: u64 = p.shape.iter().product();
            if !p.quantizable {
                fixed_bytes += elems * 4;
                continue;
            }
            let view = provider
                .read_tensor(&p.name, ReadOptions::lane(Lane::Background))
                .await?;
            let data = ws_quant::convert::decode_float(&p.dtype, &view.data.to_bytes())
                .ok_or_else(|| Error::Store(format!("cannot decode {}", p.name)))?;
            let cols = p.shape[1] as usize;
            // estimate error on a row sample to keep planning cheap
            let rows = data.len() / cols;
            let step = (rows / 64).max(1);
            let sample: Vec<f32> = (0..rows)
                .step_by(step)
                .flat_map(|r| data[r * cols..(r + 1) * cols].iter().copied())
                .collect();
            let options = [
                Format::Q4_0,
                Format::Q4_1,
                Format::Q5_0,
                Format::Q5_1,
                Format::Q8_0,
                Format::F16,
            ]
            .into_iter()
            .map(|f| {
                let q = QuantMatrix::quantize(f, &sample, cols, None);
                let err =
                    ws_quant::metrics::tensor_error(&sample, &q.dequantize()).mse * elems as f64;
                TensorOption {
                    format: f,
                    bytes: (elems / f.block_elems() as u64) * f.block_bytes() as u64,
                    error: err,
                }
            })
            .collect();
            specs.push(TensorSpec {
                name: p.name.clone(),
                options,
            });
        }
        let avail = budget.checked_sub(fixed_bytes).ok_or_else(|| {
            Error::Store(format!(
                "budget is below the {} of non-quantizable tensors",
                human(fixed_bytes)
            ))
        })?;
        let alloc = allocate(&specs, avail).map_err(|e| Error::Store(e.to_string()))?;
        for (s, c) in specs.iter().zip(&alloc.choice) {
            chosen.insert(s.name.clone(), s.options[*c].format);
        }
    }

    // quantize and collect output tensors
    let mut outs = Vec::new();
    let mut tally: std::collections::BTreeMap<&'static str, usize> = Default::default();
    for p in &plans {
        let view = provider
            .read_tensor(&p.name, ReadOptions::lane(Lane::Background))
            .await?;
        let data = ws_quant::convert::decode_float(&p.dtype, &view.data.to_bytes())
            .ok_or_else(|| Error::Store(format!("cannot decode {}", p.name)))?;
        let (fmt, bytes) = if p.quantizable {
            let f = chosen[&p.name];
            (
                f,
                QuantMatrix::quantize(f, &data, p.shape[1] as usize, None).data,
            )
        } else {
            (
                Format::F32,
                data.iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>()
                    .into(),
            )
        };
        *tally.entry(fmt.name()).or_default() += 1;
        outs.push(OutTensor {
            name: p.name.clone(),
            shape: p.shape.clone(),
            format: fmt,
            data: bytes.to_vec(),
        });
    }
    let total: u64 = outs.iter().map(|t| t.data.len() as u64).sum();
    let weights: u64 = outs.iter().map(|t| t.shape.iter().product::<u64>()).sum();
    let model_name = name.unwrap_or_else(|| format!("{}-quant", src.name));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str(
                src.architecture
                    .family
                    .clone()
                    .unwrap_or_else(|| "unknown".into()),
            ),
        ),
        ("general.name".to_string(), Meta::Str(model_name.clone())),
        ("general.quantization_version".to_string(), Meta::U32(2)),
        (
            "general.source_manifest".to_string(),
            Meta::Str(source.to_hex()),
        ),
    ];
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let file = std::fs::File::create(out)?;
    ws_quant::gguf::write(std::io::BufWriter::new(file), &meta, &outs)?;

    // register the artifact as a variant of its source, linked in place
    let revision = revision.unwrap_or_else(|| match (fixed, budget) {
        (Some(f), _) => f.name().to_lowercase(),
        (None, Some(b)) => format!("mixed-{}", b >> 20),
        _ => "quant".into(),
    });
    let opts = ImportOptions {
        name: model_name,
        revision,
        license: src.license.clone(),
        source: Some(format!("quantized from {source}")),
        created_unix: now_unix(),
        base: Some(ws_core::manifest::BaseRef {
            manifest: *source,
            relation: ws_core::manifest::Relation::Variant,
        }),
    };
    let abs = out.canonicalize()?;
    let result = import_path(&abs, &opts, &mut NullSink)?;
    let root = store.save_envelope(&Envelope::unsigned(result.manifest))?;
    store.save_link(&LinkRecord {
        manifest: root,
        base: abs.parent().map(Path::to_path_buf).unwrap_or_default(),
        files: result
            .files
            .iter()
            .map(|f| LinkFile {
                path: f.rel.clone(),
                size: f.size,
                mtime_ns: f.mtime_ns,
            })
            .collect(),
    })?;
    let mix: Vec<String> = tally.iter().map(|(k, v)| format!("{v}×{k}")).collect();
    Ok(format!(
        "root        {root}\nvariant of  {source}\nformats     {}\nsize        {} ({:.2} effective bits/weight)\nwritten     {}",
        mix.join(" "),
        human(total),
        total as f64 * 8.0 / weights as f64,
        out.display()
    ))
}

/// Free bytes on the filesystem holding `path` (POSIX `df`), if it can be read.
fn free_bytes(path: &Path) -> Option<u64> {
    let out = std::process::Command::new("df")
        .arg("-Pk")
        .arg(path)
        .output()
        .ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    text.lines()
        .nth(1)?
        .split_whitespace()
        .nth(3)?
        .parse::<u64>()
        .ok()
        .map(|k| k * 1024)
}

fn meminfo_kib(key: &str) -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()?
        .lines()
        .find(|l| l.starts_with(key))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
}

fn doctor_report(home: &Path, store: &ObjectStore) -> Result<String> {
    use std::fmt::Write;
    let mut o = String::new();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    writeln!(o, "weightswarm {} — doctor", env!("CARGO_PKG_VERSION")).ok();
    writeln!(o, "home        {}", home.display()).ok();
    writeln!(o, "threads     {threads}").ok();
    let simd = ws_quant::simd::simd_active();
    #[cfg(target_arch = "x86_64")]
    let cpu = format!(
        "avx2 {} · fma {} · f16c {}",
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("fma"),
        is_x86_feature_detected!("f16c")
    );
    #[cfg(not(target_arch = "x86_64"))]
    let cpu = std::env::consts::ARCH.to_string();
    writeln!(
        o,
        "kernels     {} ({cpu})",
        if simd {
            "AVX2+FMA"
        } else {
            "portable (results are identical, only slower)"
        }
    )
    .ok();
    match (meminfo_kib("MemTotal:"), meminfo_kib("MemAvailable:")) {
        (Some(t), Some(a)) => writeln!(
            o,
            "memory      {} total, {} available",
            gib(t * 1024),
            gib(a * 1024)
        )
        .ok(),
        _ => writeln!(o, "memory      unknown on this platform").ok(),
    };
    writeln!(
        o,
        "memory tiers {}",
        ws_core::memtier::Topology::detect().summary()
    )
    .ok();
    match free_bytes(home) {
        Some(f) => writeln!(o, "disk        {} free where the store lives", gib(f)).ok(),
        None => writeln!(o, "disk        free space unknown").ok(),
    };
    let objects = store.list_objects()?;
    let stored: u64 = objects.iter().map(|(_, n, _)| *n).sum();
    let manifests = store.list_manifests()?;
    writeln!(
        o,
        "store       {} objects, {} on disk, {} manifests",
        objects.len(),
        gib(stored),
        manifests.len()
    )
    .ok();
    for (_, env) in &manifests {
        let m = &env.manifest;
        writeln!(
            o,
            "  model     {} {}  {} · {} files",
            m.name,
            m.revision,
            gib(m.total_size()),
            m.files.len()
        )
        .ok();
    }
    if let (Some(a), true) = (meminfo_kib("MemAvailable:"), !manifests.is_empty()) {
        writeln!(o, "advice      models larger than {} available memory need `--stream-budget` (layer streaming) or `--quantize q4_0`/`q8_0`", gib(a * 1024)).ok();
    }
    Ok(o)
}

async fn run(cli: Cli) -> Result<()> {
    let home = cli
        .home
        .clone()
        .unwrap_or_else(ws_store::fsutil::default_home);
    let store = ObjectStore::open(&home)?;

    let ctx = cli.ctx;
    let expert_budget = cli.expert_budget;
    let merge_adapter = cli.merge_adapter;
    let dflash = match &cli.dflash {
        Some(r) => Some(WeightProvider::open_local(
            &store,
            &store.resolve(r)?,
            ProviderConfig::default(),
        )?),
        None => None,
    };
    let eagle = match &cli.eagle {
        Some(r) => Some(WeightProvider::open_local(
            &store,
            &store.resolve(r)?,
            ProviderConfig::default(),
        )?),
        None => None,
    };
    match cli.cmd {
        Cmd::Import {
            path,
            name,
            revision,
            license,
            source,
            copy,
            sign,
            no_pin,
        } => {
            let path = path.canonicalize()?;
            let name = name.unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model")
                    .to_string()
            });
            let opts = ImportOptions {
                name,
                revision,
                license,
                source,
                created_unix: now_unix(),
                base: None,
            };
            let before = store.stats()?;
            let started = Instant::now();
            let result = if copy {
                import_path(&path, &opts, &mut StoreSink(&store))?
            } else {
                import_path(&path, &opts, &mut NullSink)?
            };
            let mut env = Envelope::unsigned(result.manifest);
            if let Some(k) = sign {
                env.sign(&load_key(&k)?)?;
            }
            let root = store.save_envelope(&env)?;
            if copy {
                if !no_pin {
                    store.pin(&root)?;
                }
            } else {
                let base = if path.is_dir() {
                    path.clone()
                } else {
                    path.parent().map(Path::to_path_buf).unwrap_or_default()
                };
                store.save_link(&LinkRecord {
                    manifest: root,
                    base,
                    files: result
                        .files
                        .iter()
                        .map(|f| LinkFile {
                            path: f.rel.clone(),
                            size: f.size,
                            mtime_ns: f.mtime_ns,
                        })
                        .collect(),
                })?;
            }
            let m = &env.manifest;
            let unique = m.unique_chunk_ids().len();
            let total_chunks = m.chunk_ids().count();
            let after = store.stats()?;
            println!("root        {root}");
            println!("model       {}@{}", m.name, m.revision);
            println!("files       {} ({})", m.files.len(), human(m.total_size()));
            println!("tensors     {}", m.tensors.len());
            println!(
                "chunks      {total_chunks} ({unique} unique, {} deduplicated)",
                total_chunks - unique
            );
            if let Some(f) = &m.architecture.family {
                println!("family      {f}");
            }
            println!(
                "mode        {}",
                if copy {
                    format!("copied ({} new)", human(after.bytes - before.bytes))
                } else {
                    "linked (zero-copy, served from original files)".into()
                }
            );
            println!("signatures  {}", env.signatures.len());
            println!("time        {:.2}s", started.elapsed().as_secs_f64());
        }

        Cmd::ImportUrl {
            files,
            name,
            revision,
            license,
            token_env,
            copy,
        } => {
            let files = files
                .iter()
                .map(|f| web_cmd::parse_file_arg(f))
                .collect::<Result<Vec<_>>>()?;
            let started = Instant::now();
            let r = web_cmd::import(
                &store,
                web_cmd::WebImport {
                    files,
                    name,
                    revision,
                    license,
                    token_env,
                    copy,
                    created_unix: now_unix(),
                },
            )?;
            let m = &r.manifest;
            println!("root        {}", r.root);
            println!("model       {}@{}", m.name, m.revision);
            println!("files       {} ({})", m.files.len(), human(m.total_size()));
            println!("tensors     {}", m.tensors.len());
            println!(
                "mode        web seed ({})",
                if copy {
                    "chunks kept on disk"
                } else {
                    "nothing stored but the manifest"
                }
            );
            println!("time        {:.2}s", started.elapsed().as_secs_f64());
        }

        Cmd::ImportHf {
            repo,
            include,
            revision,
            name,
            token_env,
            copy,
        } => {
            let files = web_cmd::hf_files(&repo, &revision, &include, Some(&token_env))?;
            println!("files       {} from {repo}@{revision}", files.len());
            let name = name.unwrap_or_else(|| repo.rsplit('/').next().unwrap_or(&repo).to_string());
            let started = Instant::now();
            let r = web_cmd::import(
                &store,
                web_cmd::WebImport {
                    files,
                    name,
                    revision: revision.clone(),
                    license: None,
                    token_env: Some(token_env),
                    copy,
                    created_unix: now_unix(),
                },
            )?;
            println!("root        {}", r.root);
            println!("size        {}", human(r.manifest.total_size()));
            println!("tensors     {}", r.manifest.tensors.len());
            println!("time        {:.2}s", started.elapsed().as_secs_f64());
        }

        Cmd::List { json } => {
            let mut rows = Vec::new();
            for (root, env) in store.list_manifests()? {
                let m = &env.manifest;
                rows.push(ListRow {
                    root: root.to_hex(),
                    name: m.name.clone(),
                    revision: m.revision.clone(),
                    bytes: m.total_size(),
                    files: m.files.len(),
                    tensors: m.tensors.len(),
                    signatures: env.valid_signers()?.len(),
                    pinned: store.is_pinned(&root),
                    missing_chunks: ws_store::missing_locally(&store, &root)?,
                });
            }
            if json {
                print_json(&rows)?;
            } else if rows.is_empty() {
                println!("no models stored in {}", home.display());
            } else {
                println!(
                    "{:<14} {:<32} {:>11} {:>8} {:>4} {:>6} {:>8}",
                    "ROOT", "MODEL", "SIZE", "TENSORS", "SIG", "PINNED", "MISSING"
                );
                for r in rows {
                    println!(
                        "{:<14} {:<32} {:>11} {:>8} {:>4} {:>6} {:>8}",
                        &r.root[..12],
                        format!("{}@{}", r.name, r.revision),
                        human(r.bytes),
                        r.tensors,
                        r.signatures,
                        if r.pinned { "yes" } else { "no" },
                        r.missing_chunks
                    );
                }
            }
        }

        Cmd::Show {
            reference,
            tensors,
            json,
        } => {
            let root = store.resolve(&reference)?;
            let env = store.load_envelope(&root)?;
            if json {
                return print_json(&env);
            }
            let m = &env.manifest;
            println!("root        {root}");
            println!("model       {}@{}", m.name, m.revision);
            println!("license     {}", m.license.as_deref().unwrap_or("-"));
            println!(
                "family      {}",
                m.architecture.family.as_deref().unwrap_or("-")
            );
            println!("created     {}", m.provenance.created_unix);
            println!("tool        {}", m.provenance.tool);
            if let Some(s) = &m.provenance.source {
                println!("source      {s}");
            }
            println!("pinned      {}", store.is_pinned(&root));
            for k in env.valid_signers()? {
                println!("signed by   {}", k.to_hex());
            }
            println!("files:");
            for f in &m.files {
                println!(
                    "  {:<48} {:>11}  {:?}  {} chunks",
                    f.path,
                    human(f.size),
                    f.kind,
                    f.chunks.len()
                );
            }
            if tensors {
                println!("tensors:");
                for t in &m.tensors {
                    println!(
                        "  {:<56} {:<10} {:<24} {:>11}{}",
                        t.name,
                        t.dtype,
                        format!("{:?}", t.shape),
                        human(t.len),
                        t.quant
                            .as_ref()
                            .map(|q| format!("  [{q}]"))
                            .unwrap_or_default()
                    );
                }
            } else {
                println!("tensors     {} (use --tensors to list)", m.tensors.len());
            }
        }

        Cmd::Verify {
            reference,
            trust,
            threshold,
        } => {
            let root = store.resolve(&reference)?;
            let env = store.load_envelope(&root)?;
            if !trust.is_empty() {
                let keys: Vec<PublicKey> = trust
                    .iter()
                    .map(|k| PublicKey::from_hex(k))
                    .collect::<Result<_>>()?;
                let good = env.verify_trusted(&keys, threshold)?;
                println!("signatures  ok ({} trusted)", good.len());
            } else {
                println!("signatures  not checked (no --trust given)");
            }
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            let rep = provider.verify(Lane::Background).await?;
            println!(
                "chunks      {} checked, {}",
                rep.chunks_checked,
                human(rep.bytes_checked)
            );
            if rep.corrupt_replaced > 0 {
                println!(
                    "corrupt     {} bad copies were discarded and replaced from another source",
                    rep.corrupt_replaced
                );
            }
            if !rep.unavailable.is_empty() {
                for id in rep.unavailable.iter().take(10) {
                    println!("missing     {id}");
                }
                return Err(Error::Unavailable(rep.unavailable[0]));
            }
            println!("result      ok");
        }

        Cmd::Export { reference, dest } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            let started = Instant::now();
            let rep = provider
                .export(&dest, ReadOptions::lane(Lane::Background))
                .await?;
            let secs = started.elapsed().as_secs_f64().max(1e-9);
            println!(
                "exported {} file(s), {} to {} ({:.0} MB/s)",
                rep.files,
                human(rep.bytes),
                dest.display(),
                rep.bytes as f64 / 1e6 / secs
            );
        }

        Cmd::Tensor {
            reference,
            name,
            out,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            let before = provider.residency(&name)?;
            let started = Instant::now();
            let view = provider.read_tensor(&name, ReadOptions::default()).await?;
            let took = started.elapsed();
            let data = view.data.to_bytes();
            println!(
                "tensor      {name}  {} {:?}",
                view.info.dtype, view.info.shape
            );
            println!(
                "bytes       {} ({} segment(s))",
                data.len(),
                view.data.parts().len()
            );
            println!("blake3      {}", ObjectId::of(&data));
            println!(
                "residency   {:?} -> read in {:.1} ms",
                before.state,
                took.as_secs_f64() * 1e3
            );
            if let Some(out) = out {
                std::fs::write(&out, &data)?;
                println!("written     {}", out.display());
            }
        }

        Cmd::Bench {
            reference,
            passes,
            ram,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(
                &store,
                &root,
                ProviderConfig {
                    ram_budget: ram,
                    ..Default::default()
                },
            )?;
            let names: Vec<String> = provider
                .manifest()
                .tensors
                .iter()
                .map(|t| t.name.clone())
                .collect();
            let total: u64 = provider.manifest().tensors.iter().map(|t| t.len).sum();
            println!(
                "{} tensors, {} total, RAM budget {}",
                names.len(),
                human(total),
                human(ram)
            );
            for pass in 1..=passes.max(1) {
                let started = Instant::now();
                for n in &names {
                    provider.read_tensor(n, ReadOptions::default()).await?;
                }
                let secs = started.elapsed().as_secs_f64().max(1e-9);
                let s = provider.stats();
                println!(
                    "pass {pass}: {:>8.2}s  {:>9.0} MB/s   fetched {} chunks, ram hits {}, coalesced {}",
                    secs,
                    total as f64 / 1e6 / secs,
                    s.fetched_chunks,
                    s.ram_hits,
                    s.coalesced
                );
            }
            print_json(&provider.stats().per_source)?;
        }

        Cmd::Keygen { out } => {
            let k = Keypair::generate();
            write_secret(&out, &k.secret_hex())?;
            println!("secret key written to {} (keep it private)", out.display());
            println!("public key  {}", k.public().to_hex());
        }

        Cmd::Sign { reference, key } => {
            let root = store.resolve(&reference)?;
            let mut env = store.load_envelope(&root)?;
            let k = load_key(&key)?;
            env.sign(&k)?;
            store.save_envelope(&env)?;
            println!("signed {root} as {}", k.public().to_hex());
        }

        Cmd::Pin { reference } => {
            let root = store.resolve(&reference)?;
            store.pin(&root)?;
            println!("pinned {root}");
        }
        Cmd::Unpin { reference } => {
            let root = store.resolve(&reference)?;
            store.unpin(&root)?;
            println!("unpinned {root}");
        }
        Cmd::Rm { reference } => {
            let root = store.resolve(&reference)?;
            store.remove_manifest(&root)?;
            println!(
                "removed manifest {root}; run `weightswarm gc` to reclaim unreferenced objects"
            );
        }

        Cmd::Gc { budget } => {
            let r = store.gc(budget)?;
            println!(
                "orphans removed  {} ({})",
                r.orphans_removed,
                human(r.orphan_bytes)
            );
            println!(
                "evicted          {} ({})",
                r.evicted,
                human(r.evicted_bytes)
            );
            println!("remaining        {}", human(r.remaining_bytes));
        }

        Cmd::Run {
            reference,
            prompt,
            max_new,
            temperature,
            top_k,
            top_p,
            seed,
            heads,
            quantize,
            kv,
            tokenizer,
            config,
            speculative,
            lookahead,
            threads,
            adapter,
            stream_budget,
            prefetch,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            run_cmd::run(
                &provider,
                run_cmd::RunArgs {
                    dflash,
                    eagle,
                    ctx,
                    expert_budget,
                    adapter: run_cmd::open_adapter(&store, adapter.as_deref(), merge_adapter)
                        .await?,
                    prompt,
                    max_new,
                    temperature,
                    top_k,
                    top_p,
                    seed,
                    heads,
                    quantize,
                    kv,
                    tokenizer,
                    config,
                    speculative,
                    lookahead: run_cmd::parse_lookahead(lookahead.as_deref())?,
                    threads,
                    stream_budget,
                    prefetch,
                },
            )
            .await?;
        }

        Cmd::Tokenize {
            reference,
            text,
            bos,
            tokenizer,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            run_cmd::tokenize(&provider, &text, tokenizer.as_ref(), bos).await?;
        }

        Cmd::TrainHeads {
            reference,
            out,
            num_heads,
            samples,
            length,
            epochs,
            lr,
            seed,
            corpus,
            heads,
            quantize,
            tokenizer,
            config,
            threads,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            run_cmd::train_heads(
                &provider,
                run_cmd::TrainHeadsArgs {
                    out,
                    num_heads,
                    samples,
                    length,
                    epochs,
                    lr,
                    seed,
                    corpus,
                    load: run_cmd::LoadArgs {
                        heads,
                        quantize,
                        tokenizer,
                        config,
                        threads,
                        stream_budget: None,
                        prefetch: 0,
                        ctx,
                        expert_budget,
                        adapter: None,
                    },
                },
            )
            .await?;
        }

        Cmd::Check {
            reference,
            tokens,
            expect,
            top,
            tolerance,
            heads,
            quantize,
            tokenizer,
            config,
            threads,
            adapter,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            run_cmd::check(
                &provider,
                run_cmd::CheckArgs {
                    tokens,
                    expect,
                    top,
                    tolerance,
                    load: run_cmd::LoadArgs {
                        heads,
                        quantize,
                        tokenizer,
                        config,
                        threads,
                        stream_budget: None,
                        prefetch: 0,
                        ctx,
                        expert_budget,
                        adapter: run_cmd::open_adapter(&store, adapter.as_deref(), merge_adapter)
                            .await?,
                    },
                },
            )
            .await?;
        }

        Cmd::Chat {
            reference,
            system,
            max_new,
            temperature,
            top_k,
            top_p,
            seed,
            kv,
            heads,
            quantize,
            tokenizer,
            config,
            threads,
            adapter,
            stream_budget,
            prefetch,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            let adapter = run_cmd::open_adapter(&store, adapter.as_deref(), merge_adapter).await?;
            run_cmd::chat(
                &provider,
                run_cmd::ChatArgs {
                    system,
                    max_new,
                    temperature,
                    top_k,
                    top_p,
                    seed,
                    kv,
                    load: run_cmd::LoadArgs {
                        heads,
                        quantize,
                        tokenizer,
                        config,
                        threads,
                        stream_budget,
                        prefetch,
                        ctx,
                        expert_budget,
                        adapter,
                    },
                },
            )
            .await?;
        }

        Cmd::Serve {
            reference,
            addr,
            api_key,
            name,
            max_concurrent,
            kv,
            speculative,
            lookahead,
            heads,
            quantize,
            tokenizer,
            config,
            threads,
            adapter,
            stream_budget,
            prefetch,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            run_cmd::serve(
                &provider,
                &reference,
                run_cmd::ServeArgs {
                    addr,
                    api_key,
                    name,
                    max_concurrent,
                    kv,
                    speculative,
                    lookahead: run_cmd::parse_lookahead(lookahead.as_deref())?,
                    load: run_cmd::LoadArgs {
                        heads,
                        quantize,
                        tokenizer,
                        config,
                        threads,
                        stream_budget,
                        prefetch,
                        ctx,
                        expert_budget,
                        adapter: run_cmd::open_adapter(&store, adapter.as_deref(), merge_adapter)
                            .await?,
                    },
                },
            )
            .await?;
        }

        Cmd::Delta { cmd } => match cmd {
            DeltaCmd::Create { base, target, out } => {
                let (br, tr) = (store.resolve(&base)?, store.resolve(&target)?);
                let bp = WeightProvider::open_local(&store, &br, ProviderConfig::default())?;
                let tp = WeightProvider::open_local(&store, &tr, ProviderConfig::default())?;
                let started = Instant::now();
                let c = delta_cmd::create(&bp, &br, &tp, &store.load_envelope(&tr)?, &out).await?;
                println!(
                    "delta       {} ({:.1}% of the target's {})",
                    human(c.delta_bytes),
                    100.0 * c.delta_bytes as f64 / c.target_bytes.max(1) as f64,
                    human(c.target_bytes)
                );
                println!(
                    "tensors     {} as deltas, {} stored whole",
                    c.delta_tensors, c.full_tensors
                );
                println!("time        {:.2}s", started.elapsed().as_secs_f64());
            }
            DeltaCmd::Apply {
                base,
                delta,
                out,
                register,
            } => {
                let br = store.resolve(&base)?;
                let bp = WeightProvider::open_local(&store, &br, ProviderConfig::default())?;
                let (env, expected_base) = delta_cmd::apply(&bp, &delta, &out).await?;
                if expected_base != br {
                    eprintln!(
                        "warning: this delta was made against base {expected_base}, not {br}"
                    );
                }
                println!(
                    "rebuilt     {}@{} into {}",
                    env.manifest.name,
                    env.manifest.revision,
                    out.display()
                );
                if register {
                    let root = store.save_envelope(&env)?;
                    let abs = out.canonicalize()?;
                    let r = import_path(
                        &abs,
                        &ImportOptions {
                            name: env.manifest.name.clone(),
                            revision: env.manifest.revision.clone(),
                            license: env.manifest.license.clone(),
                            source: env.manifest.provenance.source.clone(),
                            created_unix: env.manifest.provenance.created_unix,
                            base: env.manifest.base.clone(),
                        },
                        &mut NullSink,
                    )?;
                    if r.manifest.root_id()? != root {
                        return Err(Error::Integrity {
                            id: root,
                            reason: "rebuilt files do not re-import to the target manifest".into(),
                        });
                    }
                    store.save_link(&LinkRecord {
                        manifest: root,
                        base: abs,
                        files: r
                            .files
                            .iter()
                            .map(|f| LinkFile {
                                path: f.rel.clone(),
                                size: f.size,
                                mtime_ns: f.mtime_ns,
                            })
                            .collect(),
                    })?;
                    println!("registered  {root}");
                }
            }
        },

        Cmd::Doctor => {
            print!("{}", doctor_report(&home, &store)?);
        }

        Cmd::Levers {
            filter,
            for_model,
            json,
        } => {
            let text = match for_model {
                Some(r) => {
                    let root = store.resolve(&r)?;
                    let bp = foundry_cmd::blueprint(&store, &root)?;
                    let hw = ws_infer::hardware::probe();
                    foundry_cmd::levers_report(filter.as_deref(), Some((&bp, &hw)), json)?
                }
                None => foundry_cmd::levers_report(filter.as_deref(), None, json)?,
            };
            println!("{text}");
        }

        Cmd::Foundry { cmd } => match cmd {
            FoundryCmd::Analyze { reference } => {
                let root = store.resolve(&reference)?;
                print!(
                    "{}",
                    foundry_cmd::describe(&foundry_cmd::blueprint(&store, &root)?)
                );
            }
            FoundryCmd::Tune {
                reference,
                format,
                also,
                rows,
                cols,
                rounds,
                max_error,
                publish_with,
            } => {
                let root = store.resolve(&reference)?;
                let parse = |f: &str| {
                    Format::parse(f).ok_or_else(|| Error::Store(format!("unknown format '{f}'")))
                };
                let opts = foundry_cmd::TuneOptions {
                    rows,
                    cols,
                    format: parse(&format)?,
                    rounds,
                    also: also.iter().map(|f| parse(f)).collect::<Result<_>>()?,
                    max_output_error: max_error,
                };
                let hw = ws_infer::hardware::probe();
                let key = publish_with.as_deref().map(load_key).transpose()?;
                let t = foundry_cmd::tune(&store, &root, &hw, &opts, key.as_ref(), now_unix())?;
                print!("{}", t.text);
                if let (Some(signed), Some(k)) = (t.signed, key) {
                    let id = foundry_cmd::registry(&home)?.publish(&signed, &[k.public()], 1)?;
                    println!("registered  {id}");
                }
            }
        },

        Cmd::Capsule { cmd } => {
            let reg = foundry_cmd::registry(&home)?;
            match cmd {
                CapsuleCmd::List => {
                    let all = reg.list()?;
                    if all.is_empty() {
                        println!("no capsules registered");
                    }
                    for s in all {
                        let id = s.id()?;
                        let sp = s.capsule.evidence.speedup.map_or("-".into(), |c| {
                            format!("{:.2}× (CI {:.2}–{:.2})", c.ratio, c.ci_low, c.ci_high)
                        });
                        let rev = reg
                            .revocation(&id)
                            .map_or(String::new(), |r| format!("  REVOKED: {r}"));
                        println!(
                            "{}  {}/{}  {}  {}  {}{}",
                            &id.to_hex()[..12],
                            s.capsule.family,
                            s.capsule.target,
                            s.capsule.weight_repr,
                            sp,
                            s.capsule.evidence.hardware_label,
                            rev
                        );
                    }
                }
                CapsuleCmd::Show { id } => {
                    let found = reg
                        .list()?
                        .into_iter()
                        .find(|s| s.id().is_ok_and(|i| i.to_hex().starts_with(&id)));
                    let s = found.ok_or_else(|| Error::NotFound(format!("capsule '{id}'")))?;
                    print_json(&s)?;
                }
                CapsuleCmd::Publish {
                    file,
                    trust,
                    threshold,
                } => {
                    let s: SignedCapsule = serde_json::from_slice(&std::fs::read(&file)?)?;
                    let id = reg.publish(&s, &foundry_cmd::parse_keys(&trust)?, threshold)?;
                    println!("registered  {id}");
                }
                CapsuleCmd::Sign { recipe, key, out } => {
                    let cap: Capsule = serde_json::from_slice(&std::fs::read(&recipe)?)?;
                    let signed = SignedCapsule::sign(cap, &[&load_key(&key)?])?;
                    std::fs::write(&out, serde_json::to_vec_pretty(&signed)?)?;
                    println!("signed      {} → {}", signed.id()?, out.display());
                }
                CapsuleCmd::Select {
                    reference,
                    target,
                    trust,
                    threshold,
                    hardware,
                } => {
                    let root = store.resolve(&reference)?;
                    let hw = plan_cmd::load_hardware(hardware.as_deref())?;
                    let env = foundry_cmd::environment(&hw);
                    match reg.select(
                        &root,
                        &target,
                        &env,
                        &foundry_cmd::parse_keys(&trust)?,
                        threshold,
                    )? {
                        Some(s) => {
                            println!("selected    {}", s.id()?);
                            println!("recipe      {}", s.capsule.config);
                        }
                        None => println!("none usable; the planner's own defaults apply"),
                    }
                }
                CapsuleCmd::Revoke { id, reason } => {
                    let found = reg
                        .list()?
                        .into_iter()
                        .find(|s| s.id().is_ok_and(|i| i.to_hex().starts_with(&id)));
                    let s = found.ok_or_else(|| Error::NotFound(format!("capsule '{id}'")))?;
                    reg.revoke(&s.id()?, &reason)?;
                    println!("revoked     {}", s.id()?);
                }
            }
        }

        Cmd::Probe { json } => {
            let hw = ws_infer::hardware::probe();
            if json {
                print_json(&hw)?;
            } else {
                println!("label       {}", hw.label());
                println!(
                    "cpu         {} cores, ~{:.0} GFLOP/s",
                    hw.cpu_cores,
                    hw.cpu_flops / 1e9
                );
                println!(
                    "ram         {} free of {} ({:.0} GB/s measured)",
                    human(hw.ram_free_bytes),
                    human(hw.ram_bytes),
                    hw.ram_bw / 1e9
                );
                if hw.devices.is_empty() {
                    println!("accelerator none detected");
                }
                for d in &hw.devices {
                    println!(
                        "accelerator {} · {} ({} free) · {:.0} GB/s · {:?} specs",
                        d.name,
                        human(d.vram_bytes),
                        human(d.vram_free_bytes),
                        d.mem_bw / 1e9,
                        d.spec_source
                    );
                }
            }
        }

        Cmd::Plan {
            reference,
            profile,
            prompt_tokens,
            output_tokens,
            concurrency,
            context,
            quality_floor,
            hardware,
            quality,
            layers,
            kv_heads,
            head_dim,
            json,
        } => {
            let root = store.resolve(&reference)?;
            let profile = ws_infer::Profile::parse(&profile)
                .ok_or_else(|| Error::Store(format!("unknown profile '{profile}'")))?;
            let q: Vec<(String, f64)> = quality
                .iter()
                .map(|s| {
                    let (n, v) = s.rsplit_once('=').ok_or_else(|| {
                        Error::Store(format!("--quality '{s}' must be name=value"))
                    })?;
                    Ok((
                        n.to_string(),
                        v.parse::<f64>()
                            .map_err(|_| Error::Store(format!("bad quality value in '{s}'")))?,
                    ))
                })
                .collect::<Result<_>>()?;
            let spec = plan_cmd::spec_from_store(
                &store,
                &root,
                plan_cmd::Overrides {
                    layers,
                    kv_heads,
                    head_dim,
                },
                &q,
            )?;
            let hw = plan_cmd::load_hardware(hardware.as_deref())?;
            let opts = plan_cmd::Options {
                profile,
                prompt_tokens,
                output_tokens,
                concurrency,
                context,
                quality_floor,
                backends: plan_cmd::installed_backends(),
            };
            println!("{}", plan_cmd::run(&spec, &hw, &opts, json)?);
        }

        Cmd::Expertpack { cmd } => match cmd {
            PackCmd::Build {
                reference,
                out,
                align,
            } => {
                let root = store.resolve(&reference)?;
                let provider =
                    WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
                let started = Instant::now();
                let (n, bytes) = expertpack::build(&provider, &out, align).await?;
                println!("experts     {n}");
                println!(
                    "pack        {} ({} incl. {align}-byte alignment padding)",
                    out.display(),
                    human(bytes)
                );
                println!("time        {:.2}s", started.elapsed().as_secs_f64());
            }
            PackCmd::Verify { pack } => {
                let n = expertpack::verify(&pack)?;
                println!("verified    {n} expert blocks");
            }
            PackCmd::Bench { pack, rounds } => {
                for r in expertpack::bench(&pack, rounds)? {
                    println!(
                        "{:<9} {:>8.3}s  {:>9.0} MB/s",
                        r.mode, r.seconds, r.mb_per_s
                    );
                }
            }
        },

        Cmd::Quantize {
            reference,
            format,
            budget,
            out,
            name,
            revision,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            let rep = quantize_model(
                &store,
                &provider,
                &root,
                format.as_deref(),
                budget,
                &out,
                name,
                revision,
            )
            .await?;
            println!("{rep}");
        }

        Cmd::Node {
            listen,
            seeds,
            lan,
            upload_limit,
            metrics_addr,
            trust,
        } => {
            let seeds: Vec<_> = seeds
                .iter()
                .map(|s| parse_contact(s))
                .collect::<Result<_>>()?;
            let swarm =
                start_swarm(&home, listen, trust_policy(&trust, 1)?, lan, upload_limit).await?;
            let me = swarm.contact();
            println!("listening {}@{}", me.id, me.addr);
            let known = swarm.join(&seeds).await;
            let announced = swarm.announce_all().await?;
            println!("joined: {known} peers known, {announced} announcements");
            let _maintenance = swarm.start_maintenance();
            let _metrics = match metrics_addr {
                Some(a) => {
                    let (bound, task) = swarm.serve_metrics(a).await.map_err(Error::Io)?;
                    println!("metrics     http://{bound}/metrics");
                    Some(task)
                }
                None => None,
            };
            run_cmd::shutdown_signal().await;
            println!("shutting down");
            swarm.shutdown().await;
        }

        Cmd::Pull {
            root,
            seeds,
            plan,
            trust,
            threshold,
            manifest_only,
        } => {
            let root = ObjectId::from_hex(&root)?;
            let seeds: Vec<_> = seeds
                .iter()
                .map(|s| parse_contact(s))
                .collect::<Result<_>>()?;
            let swarm = start_swarm(
                &home,
                "0.0.0.0:0".parse().expect("valid"),
                trust_policy(&[], 0)?,
                false,
                None,
            )
            .await?;
            swarm.join(&seeds).await;
            let keys: Vec<PublicKey> = trust
                .iter()
                .map(|k| PublicKey::from_hex(k))
                .collect::<Result<_>>()?;
            let signers = (threshold > 0).then_some((keys.as_slice(), threshold));
            let env = swarm.pull_manifest(&root, signers).await?;
            println!(
                "manifest    {}@{} ({})",
                env.manifest.name,
                env.manifest.revision,
                human(env.manifest.total_size())
            );
            if plan {
                let n = swarm.pull_plan(&root).await?;
                println!("plan        {n} chunk commitments accepted");
            }
            if !manifest_only {
                let provider = WeightProvider::new(
                    env.manifest.clone(),
                    swarm.all_sources()?,
                    Some(swarm.store.clone()),
                    ProviderConfig::default(),
                )?;
                let started = Instant::now();
                let rep = provider.verify(Lane::Background).await?;
                let secs = started.elapsed().as_secs_f64().max(1e-9);
                println!(
                    "downloaded  {} in {:.1}s ({:.0} MB/s)",
                    human(rep.bytes_checked),
                    secs,
                    rep.bytes_checked as f64 / 1e6 / secs
                );
                if !rep.unavailable.is_empty() {
                    return Err(Error::Unavailable(rep.unavailable[0]));
                }
                // let write-through finish, then serve what we now hold
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                let n = swarm.announce_model(&root).await?;
                println!("announced   {n} records (this node now seeds the model)");
            }
            swarm.shutdown().await;
        }

        Cmd::Publish {
            reference,
            seeds,
            k,
            n,
            replication,
            sign,
        } => {
            let root = store.resolve(&reference)?;
            let env = store.load_envelope(&root)?;
            let seeds: Vec<_> = seeds
                .iter()
                .map(|s| parse_contact(s))
                .collect::<Result<_>>()?;
            let swarm = start_swarm(
                &home,
                "0.0.0.0:0".parse().expect("valid"),
                trust_policy(&[], 0)?,
                false,
                None,
            )
            .await?;
            swarm.join(&seeds).await;
            let params = ws_erasure::Params::new(k, n).map_err(|e| Error::Store(e.to_string()))?;
            let key = sign.as_deref().map(load_key).transpose()?;
            let started = Instant::now();
            let plan = swarm
                .diffuse(&env.manifest, params, replication, key.as_ref())
                .await?;
            println!(
                "plan        {} ({} chunks, k={k} n={n}, overhead {:.2}x)",
                plan.plan.digest()?,
                plan.plan.entries.len(),
                params.overhead()
            );
            println!("signers     {}", plan.valid_signers()?.len());
            println!("time        {:.1}s", started.elapsed().as_secs_f64());
            tokio::time::sleep(std::time::Duration::from_secs(1)).await; // let holders announce
            swarm.shutdown().await;
        }

        Cmd::Status => {
            let s = store.stats()?;
            println!("home      {}", home.display());
            println!("objects   {} ({})", s.objects, human(s.bytes));
            println!("models    {}", store.list_manifests()?.len());
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum LogFormat {
    Text,
    Json,
}

/// Installs the global tracing subscriber: `RUST_LOG` (or the `-v` level) filters, `--log-format` shapes each
/// record and `--log-file` redirects them. A log file that cannot be opened is reported and logging falls back to
/// standard error rather than stopping the command.
fn init_logging(level: &str, format: LogFormat, file: Option<&std::path::Path>) {
    use tracing_subscriber::fmt;
    let filter =
        tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| level.into());
    let file = file.and_then(|p| {
        let mut o = std::fs::OpenOptions::new();
        o.create(true).append(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        match o.open(p) {
            Ok(f) => Some(std::sync::Arc::new(f)),
            Err(e) => {
                eprintln!(
                    "warning: cannot open log file {}: {e}; logging to standard error",
                    p.display()
                );
                None
            }
        }
    });
    match (format, file) {
        (LogFormat::Text, None) => fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .init(),
        (LogFormat::Json, None) => fmt()
            .json()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .init(),
        (LogFormat::Text, Some(f)) => fmt()
            .with_env_filter(filter)
            .with_ansi(false)
            .with_writer(f)
            .init(),
        (LogFormat::Json, Some(f)) => fmt().json().with_env_filter(filter).with_writer(f).init(),
    }
    tracing::debug!(format = ?format, "logging initialised");
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let level = match cli.verbose {
        0 => "warn",
        1 => "info",
        _ => "debug",
    };
    init_logging(level, cli.log_format, cli.log_file.as_deref());
    if let Some(p) = &cli.stream_trace {
        run_cmd::set_stream_trace(p.clone());
    }
    if cli.int8_act
        || (!cli.float_act
            && matches!(
                cli.cmd,
                Cmd::Run { .. } | Cmd::Chat { .. } | Cmd::Serve { .. }
            ))
    {
        ws_quant::int8::set_enabled(true);
    }
    if let Some(p) = cli.mem_policy {
        match ws_core::memtier::apply(&ws_core::memtier::Topology::detect(), p) {
            Ok(msg) => eprintln!("{msg}"),
            Err(e) => {
                eprintln!("error: --mem-policy: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    run_cmd::set_upgrade_precision(cli.upgrade_precision.clone());
    run_cmd::set_medusa(cli.medusa.clone(), cli.medusa_gamma);
    run_cmd::set_mtp(cli.mtp, cli.mtp_gamma);
    CONNECTIONS_PER_PEER.store(
        cli.connections_per_peer.clamp(1, 16),
        std::sync::atomic::Ordering::Relaxed,
    );
    if cli.gpu {
        match ws_gpu::Gpu::new_with(cli.gpu_backend, cli.gpu_software) {
            Ok(g) => {
                let i = g.info();
                eprintln!("gpu: {} ({}, {})", i.name, i.backend, i.kind);
                ws_runtime::matrix::enable_gpu(g, cli.gpu_min);
            }
            Err(e) => {
                eprintln!("error: --gpu: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    match run(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            if e.is_storage_full() {
                eprintln!(
                    "hint: the disk holding the store is full. Nothing already stored was damaged. Free space, or make room with `weightswarm gc --budget <size>` (unpinned models are evicted least recently used first; pinned ones never are), or point --home at a larger disk."
                );
            }
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_parse() {
        assert_eq!(parse_size("1024").unwrap(), 1024);
        assert_eq!(parse_size("1KiB").unwrap(), 1024);
        assert_eq!(parse_size("2g").unwrap(), 2 << 30);
        assert_eq!(parse_size("1.5MB").unwrap(), 1_572_864);
        assert!(parse_size("abc").is_err());
        assert!(parse_size("-1g").is_err());
    }

    #[test]
    fn human_formats() {
        assert_eq!(human(10), "10 B");
        assert_eq!(human(1536), "1.50 KiB");
        assert_eq!(human(3 << 30), "3.00 GiB");
    }
}
