//! `weightswarm`: import, inspect, verify, stream and export models through
//! the content-addressed store.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

mod apps;
mod compete_cmd;
mod delta_cmd;
mod embed_cmd;
mod expertpack;
mod foundry_cmd;
mod gateway;
mod lora_cmd;
mod matrix_cmd;
mod merge_cmd;
mod plan_cmd;
mod pull_cmd;
mod register_cmd;
mod rescue_cmd;
mod run_cmd;
mod sim_cmd;
mod source_cmd;
mod swarm_cmd;
mod transcribe_cmd;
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
    /// With --stream-budget: hold a mixture's little-used experts in this smaller format (e.g. q4_0), so that more of them
    /// fit. The most influential ones keep full precision within half the expert budget. The output is then approximate.
    #[arg(long, global = true, value_name = "FORMAT")]
    expert_low_precision: Option<String>,
    /// Time the loaded model with different numbers of threads, separately for prompts and for single tokens, and use the
    /// best: the fastest, or the one that takes least energy per token (needs readable RAPL counters). Remembered per
    /// model and machine
    #[arg(long, global = true, value_name = "speed|energy", value_parser = run_cmd::parse_aim)]
    tune_threads: Option<ws_runtime::pace::Aim>,
    /// Use fewer threads while the processor is at least this hot (°C)
    #[arg(long, global = true, value_name = "CELSIUS")]
    max_temperature: Option<f64>,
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
    /// Rearrange Q8_0/Q4_0 weights in memory for this CPU's int8 instructions (AVX2, AVX-512 VNNI, AMX).
    ///
    /// Faster prompts and decoding, for a copy of the weights in memory instead of a view of the file.
    #[arg(
        long,
        global = true,
        env = "WEIGHTSWARM_PREPACK",
        value_enum,
        default_value_t
    )]
    prepack: run_cmd::Prepack,
    /// Skip feed-forward weights whose inputs are quiet, dropping at most this share of each activation's energy
    /// (0.01 = 1%). An approximation; pays only for models whose activations are sparse in whole blocks. Blocks that are
    /// exactly zero are always skipped.
    #[arg(long, global = true, default_value_t = 0.0, value_parser = parse_share)]
    ffn_drop: f64,
    /// Keep chunks that no longer fit in the memory cache compressed in this much more memory (e.g. 4GB). Helps when they
    /// would otherwise come over the network or from a slow disk; costs CPU time.
    #[arg(long, global = true, env = "WEIGHTSWARM_COMPRESSED_RAM", value_parser = parse_size)]
    compressed_ram: Option<u64>,
    /// Connections kept per peer (default 1). More than one gives parallel transfers independent congestion
    /// windows on lossy or long paths; extra connections open only while the existing ones are busy.
    #[arg(
        long,
        global = true,
        default_value_t = 1,
        env = "WEIGHTSWARM_CONNECTIONS_PER_PEER"
    )]
    connections_per_peer: usize,
    /// Network paths one connection may use at once (QUIC multipath): Wi-Fi and cable, or a home network and the internet.
    /// 1 turns it off.
    #[arg(
        long,
        global = true,
        default_value_t = 4,
        env = "WEIGHTSWARM_MAX_PATHS"
    )]
    max_paths: u32,
    /// Another address this node can be reached at, such as a forwarded port or a second line. May be given more than once.
    #[arg(
        long,
        global = true,
        env = "WEIGHTSWARM_ALSO_AT",
        value_delimiter = ','
    )]
    also_at: Vec<std::net::SocketAddr>,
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
    /// Draft with this smaller stored model (same tokenizer). Output is unchanged. The draft length adapts to how often
    /// drafts are accepted, up to --mtp-gamma. `auto` picks the largest stored model with the same tokens that is at most a
    /// third of the size (run and serve).
    #[arg(long, global = true, value_name = "REFERENCE")]
    draft_model: Option<String>,
    /// Draft with the model's own first N layers. Output is unchanged.
    #[arg(long, global = true, value_name = "N")]
    early_exit: Option<usize>,
    /// Tokens the MTP head drafts per pass.
    #[arg(long, global = true, default_value_t = 3)]
    mtp_gamma: usize,
    /// With --gpu: smallest matrix (in weights) worth offloading.
    #[arg(long, global = true, default_value_t = 65536)]
    gpu_min: usize,
    /// With --gpu: run `run` with the layers, KV cache and activations all on the device
    /// (norms, rotary, attention, feed-forward as device kernels), reading back only the final hidden state per
    /// token. Plain decoding only, for dense gated-FFN models; a model outside that is refused with the reason.
    /// CUDA, ROCm, Vulkan, Metal and DX12. The matrices must all be on the device, so --gpu-min is ignored.
    /// Tested on a software Vulkan device and a CUDA emulation, not yet on real GPUs.
    #[arg(long, global = true, env = "WEIGHTSWARM_GPU_RESIDENT")]
    gpu_resident: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
// parsed once per run; its size does not matter
#[allow(clippy::large_enum_variant)]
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
        /// Show models that were removed instead.
        #[arg(long)]
        removed: bool,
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
    /// Run one model through every installed engine standalone, fed by WeightSwarm (export / FUSE mount),
    /// with WeightSwarm's planned acceleration, and on the native engine; compare them all on this machine.
    Matrix(matrix_cmd::MatrixArgs),
    /// Remove access tokens, bearer headers, your user name, home path, host name and IP addresses from text files before you
    /// send them to someone (the `matrix` report bundle is already redacted; use this for anything else, e.g. a hardware report).
    Redact(matrix_cmd::RedactArgs),
    /// Reconstruct the model's files into a directory.
    Export { reference: String, dest: PathBuf },
    /// Mount a stored model as a read-only directory (FUSE): any runtime that opens model files
    /// (llama.cpp, vLLM, transformers, ExLlama, MLX, Ollama imports...) then reads them through the
    /// provider, hash-verified on demand, without a full copy. Runs until interrupted.
    Mount {
        reference: String,
        mountpoint: PathBuf,
        /// Read-ahead on the prefetch lane for sequential readers, in MiB (0 disables).
        #[arg(long, default_value_t = 32)]
        readahead_mib: u64,
        /// RAM cache for verified chunks, e.g. 1GiB.
        #[arg(long)]
        ram_budget: Option<String>,
    },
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
    /// Short for `source import hf:REPO`. A token for models that need one is read from HF_TOKEN.
    ImportHf {
        repo: String,
        /// Files to include: names, in which `*` stands for anything (default: the model without conversions, logs and duplicates).
        #[arg(long = "include")]
        include: Vec<String>,
        #[arg(long)]
        all: bool,
        /// Branch, tag or commit (default: main as it is now).
        #[arg(long)]
        revision: Option<String>,
        #[arg(long)]
        name: Option<String>,
        /// Do not keep the data here: it is read from Hugging Face again whenever it is needed. For disks too small for the model.
        #[arg(long)]
        no_keep: bool,
        /// Accepted for older scripts: keeping the data is the default.
        #[arg(long, hide = true)]
        copy: bool,
    },
    /// Offer models you already have. The files stay where they are and are not copied: the network is told what they are, a running node
    /// looks at them every few minutes, and offers them only while they are there and unchanged.
    Register(register_cmd::RegisterArgs),
    /// Compare a stored model with what others in the network have: the same version, other versions, and how they differ.
    Versions {
        reference: String,
        #[arg(long = "seed")]
        seeds: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// Give a stored model to another program: Ollama, LM Studio, or a folder any engine reads. One copy on disk serves both.
    Use(register_cmd::UseArgs),
    /// What `node` does on this machine unless told otherwise: disk space for others, and torrents.
    Settings {
        /// Disk space for models others may lose, e.g. 100GB; 0 for none.
        #[arg(long, value_parser = parse_size)]
        hold: Option<u64>,
        /// Take part in Pirate Face's torrents.
        #[arg(long, value_parser = ["on", "off"])]
        torrents: Option<String>,
        /// Nodes to ask first instead of those the program comes with, <node-id>@<host:port>; repeatable. `none` for nobody,
        /// `default` to forget them.
        #[arg(long = "seed")]
        seeds: Vec<String>,
    },
    /// Places models come from: Hugging Face, ModelScope, Pirate Face, torrents. Import from them, record and check them, seed back.
    Source {
        #[command(subcommand)]
        cmd: source_cmd::SourceCmd,
    },
    /// Generate text from a stored Llama-family model on the CPU.
    Run {
        reference: String,
        #[arg(long)]
        prompt: String,
        /// A picture for models that take them (repeatable). It goes where the prompt says `<image>`, otherwise in front.
        #[arg(long = "image", value_name = "FILE")]
        images: Vec<PathBuf>,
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
        /// Attention cache format: f32, f16, q8_0, q5_0, q4_0, fp8, fp8_e5m2, tiled, or `plan:SIZE` to measure which
        /// layers tolerate which precision and fit a full context into SIZE.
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
    /// Measure stored variants of one model against their reference on this machine and name a winner.
    ///
    /// A contender is a stored model, or `NAME=FORMAT` to quantize one while loading.
    Compete {
        /// The model the others are judged by, normally the full-precision one.
        reference: String,
        #[arg(required = true)]
        contenders: Vec<String>,
        /// Text to score on. A few hundred tokens of your own kind of input is best.
        #[arg(long, conflicts_with = "tokens", required_unless_present = "tokens")]
        text: Option<PathBuf>,
        /// Comma-separated token ids to score on.
        #[arg(long, value_delimiter = ',')]
        tokens: Vec<u32>,
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        /// Largest mean KL divergence from the reference, in nats.
        #[arg(long)]
        max_kl: Option<f64>,
        /// Largest size of the weights in memory.
        #[arg(long, value_parser = parse_size)]
        max_size: Option<u64>,
        #[arg(long)]
        heads: Option<usize>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        json: bool,
    },
    /// Print an embedding vector for each text, one JSON array per line.
    ///
    /// Works with text encoders (BERT, RoBERTa, XLM-R families: MiniLM, BGE, E5, ...) and, from their hidden states,
    /// with decoder models.
    Embed {
        reference: String,
        #[arg(required = true)]
        texts: Vec<String>,
        /// mean, cls or last. Default: what the model's own files say, else mean.
        #[arg(long)]
        pooling: Option<String>,
        /// Keep only the first N values.
        #[arg(long)]
        dimensions: Option<usize>,
        /// Print the cosine similarity between every pair of texts instead of the vectors.
        #[arg(long)]
        similarity: bool,
        #[arg(long)]
        quantize: Option<String>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Write down what is said in recordings, with a stored Whisper model.
    Transcribe(transcribe_cmd::TranscribeArgs),
    /// Compare a model's logits on fixed token ids with another implementation's.
    Check {
        reference: String,
        /// Comma-separated token ids.
        #[arg(long, value_delimiter = ',', required = true)]
        tokens: Vec<u32>,
        /// A picture that takes the place of the next image token (repeatable).
        #[arg(long = "image", value_name = "FILE")]
        images: Vec<PathBuf>,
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
        /// Attention cache format: f32, f16, q8_0, q5_0, q4_0, fp8, fp8_e5m2, tiled, or `plan:SIZE` to measure which
        /// layers tolerate which precision and fit a full context into SIZE.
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
    /// Serve a stored Llama-family model over HTTP, with OpenAI's and Ollama's API.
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
        /// Attention cache format: f32, f16, q8_0, q5_0, q4_0, fp8, fp8_e5m2, tiled, or `plan:SIZE` to measure which
        /// layers tolerate which precision and fit a full context into SIZE.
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
        #[command(flatten)]
        serving: run_cmd::ServingOpts,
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
        /// Prefer the speeds measured by this `matrix` run (its results.json) over predictions. Without it, runs of
        /// `matrix --home` in this store are used.
        #[arg(long)]
        measured: Option<PathBuf>,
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
        /// Keep only the two largest of every four weights in a row (the 2:4 pattern GPU sparse cores expect).
        /// Lossy and experimental: without retraining it usually costs a lot of quality.
        #[arg(long)]
        prune_2_4: bool,
        /// Mixture-of-experts models: also store what rounding an expert to --format left over, in this format. The
        /// experts then run from the small base, and `--stream-budget` runs add the refinements of the most used ones.
        #[arg(long, value_name = "FORMAT", requires = "format")]
        refine: Option<String>,
        /// Mixture-of-experts models: average experts whose weights are at least this alike (cosine, 0 to 1) and store one
        /// for all of them. Changes the model: compare with `compete`. Only this engine runs the result.
        #[arg(long, value_name = "SIMILARITY")]
        merge_experts: Option<f64>,
        /// Also leave out experts that got less than this share of their layer's use; the most similar one stands in.
        /// Needs statistics from earlier `--stream-budget` runs or from the swarm.
        #[arg(
            long,
            value_name = "SHARE",
            requires = "merge_experts",
            default_value_t = 0.0
        )]
        drop_experts: f64,
        /// Output .gguf path.
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        revision: Option<String>,
    },
    /// Simulate a swarm under churn to judge erasure-code and repair settings.
    Simulate(sim_cmd::SimArgs),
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
        /// This node's invitation (`weightswarm invite create`), presented to the seeds for standing.
        #[arg(long)]
        credential: Option<PathBuf>,
        /// Minutes between rounds of upkeep: auditing and repairing known objects, challenging holders, spreading what is
        /// in demand (0: only answer requests).
        #[arg(long, default_value_t = 10)]
        upkeep_minutes: u64,
        /// Fragments to keep beyond those needed to rebuild an object, in percent.
        #[arg(long, default_value_t = 20)]
        repair_margin: u32,
        /// Report this machine's measured speeds (see `matrix --home`) to the swarm, and fetch what others measured for
        /// `plan`. Off unless given. Never sends prompts, outputs, paths or names of anything but published models.
        #[arg(long)]
        share_measurements: bool,
        /// Disk space given to models the network has too few copies of (see `rescue`); 0: hold nothing for others. Default: what
        /// `settings` says, or 20GB.
        #[arg(long, value_parser = parse_size)]
        rescue: Option<u64>,
        /// With --rescue: disk space that stays free whatever happens.
        #[arg(long, value_parser = parse_size, default_value = "20GB")]
        rescue_keep_free: u64,
        /// With --rescue: copies wanted of every model.
        #[arg(long, default_value_t = 3)]
        rescue_copies: usize,
        /// Take no part in Pirate Face's torrents. Otherwise models that are in one are given to its peers, and what the network does
        /// not need of --rescue is used for files that site asks for; peers and trackers see this machine's address.
        #[arg(long)]
        no_bt: bool,
        /// Accepted for older scripts: this is the default.
        #[arg(long, hide = true)]
        rescue_pirateface: bool,
        /// Accepted for older scripts: this is the default.
        #[arg(long, hide = true)]
        bt: bool,
        /// Serve other programs at this address, e.g. 127.0.0.1:7448: as Hugging Face (`HF_ENDPOINT=http://127.0.0.1:7448`) for
        /// transformers, vLLM, SGLang, llama.cpp and others, and as a registry for `ollama pull 127.0.0.1:7448/org/name:Q4_K_M --insecure`.
        #[arg(long)]
        gateway: Option<std::net::SocketAddr>,
        /// Minutes between looks at registered files.
        #[arg(long, default_value_t = 5)]
        heartbeat_minutes: u64,
        #[command(flatten)]
        torrent: source_cmd::TorrentArgs,
        /// Minutes between rounds of checking and completing what is stored here, of --rescue and of --bt.
        #[arg(long, default_value_t = 60)]
        rescue_minutes: u64,
    },
    /// Check what is stored here against its ids, throw away what is damaged, and complete every kept model: from the network, and from the
    /// place a model comes from only what no node has. `node` does this by itself.
    Sync {
        #[arg(long = "seed")]
        seeds: Vec<String>,
    },
    /// Show how the network's models stand, and hold those at risk of disappearing within a disk budget. What is held is given to others
    /// while `node` runs; `node --rescue` repeats this by itself.
    Rescue {
        #[command(flatten)]
        args: rescue_cmd::RescueArgs,
        /// Peers of the swarm. Without any, only --pirateface has something to do.
        #[arg(long = "seed")]
        seeds: Vec<String>,
        /// Only show what would be done.
        #[arg(long)]
        dry_run: bool,
        #[command(flatten)]
        torrent: source_cmd::TorrentArgs,
    },
    /// Invitations: who may join with standing.
    Invite {
        #[command(subcommand)]
        cmd: swarm_cmd::InviteCmd,
    },
    /// Curation lists: which models the network keeps, chosen by score and signed by a committee.
    Curate {
        #[command(subcommand)]
        cmd: swarm_cmd::CurateCmd,
    },
    /// Fetch a model from the swarm into the local store: by its id, or by the place it comes from. From a place that has it, everything
    /// is checked against the hashes published there, the place helps out where the swarm lacks something, and if nobody in the swarm
    /// has it yet, this node brings it in.
    Pull {
        /// The package's id (hex), or a place: hf:org/name, ms:org/name, pf:org/name, each with @revision if wanted.
        root: String,
        #[command(flatten)]
        select: source_cmd::Selection,
        /// Peers of the network. Not needed once this store has been on it: known peers are remembered.
        #[arg(long = "seed")]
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
        /// Fetch it even though it was removed from this store before.
        #[arg(long)]
        restore: bool,
    },
    /// Erasure-code a stored model and distribute fragments to peers.
    Publish {
        reference: String,
        #[arg(long = "seed")]
        seeds: Vec<String>,
        /// Use the redundancy of this curation tier instead of -k/-n: A (150 of 300), B (150 of 225), C (100 of 120).
        /// Needs a swarm with enough nodes to spread that many fragments.
        #[arg(long, value_parser = parse_tier, conflicts_with_all = ["k", "n"])]
        tier: Option<ws_erasure::Tier>,
        /// Publish although the manifest names no licence known to permit redistribution, because you hold that right.
        #[arg(long)]
        i_have_the_rights: bool,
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
    /// Write the difference of `target` from `base` as a LoRA adapter (PEFT layout), if it is low-rank.
    Lora {
        base: String,
        target: String,
        /// Directory for adapter_model.safetensors and adapter_config.json.
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 64)]
        max_rank: usize,
        /// Largest relative error of each update.
        #[arg(long, default_value_t = 0.02)]
        tolerance: f64,
        /// Write the low-rank updates even if other changed tensors are left out.
        #[arg(long)]
        partial: bool,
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

/// Resolves on SIGINT or SIGTERM.
async fn wait_for_shutdown() {
    #[cfg(unix)]
    if let Ok(mut t) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        tokio::select! { _ = tokio::signal::ctrl_c() => {} _ = t.recv() => {} }
        return;
    }
    let _ = tokio::signal::ctrl_c().await;
}

fn parse_tier(s: &str) -> std::result::Result<ws_erasure::Tier, String> {
    match s.trim().to_ascii_uppercase().as_str() {
        "A" => Ok(ws_erasure::Tier::A),
        "B" => Ok(ws_erasure::Tier::B),
        "C" => Ok(ws_erasure::Tier::C),
        _ => Err(format!("'{s}' is not a tier; use A, B or C")),
    }
}

pub(crate) fn parse_size(s: &str) -> std::result::Result<u64, String> {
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

/// The nodes a new installation asks first.
const BUILT_IN_SEEDS: &str = include_str!("../seeds.txt");

/// Whom to ask first: those named on the command line, else in `WEIGHTSWARM_SEEDS` (with commas between), else in the settings, else
/// those the program comes with. `none` stands for nobody.
fn first_peers(home: &Path, given: &[String]) -> Result<Vec<ws_net::Contact>> {
    let env = std::env::var("WEIGHTSWARM_SEEDS").unwrap_or_default();
    let env: Vec<String> = env
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    let kept = register_cmd::NodeSettings::load(home)?.seeds;
    if let Some(named) = [given, &env, &kept].into_iter().find(|l| !l.is_empty()) {
        return named
            .iter()
            .filter(|s| *s != "none")
            .map(|s| parse_contact(s))
            .collect();
    }
    let lines = BUILT_IN_SEEDS
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    // one whose name does not resolve today is no reason to stop
    Ok(lines
        .filter_map(|l| parse_contact(l).map_err(|e| tracing::warn!("{e}")).ok())
        .collect())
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

/// A short visit to the network, for one command.
async fn join_network(home: &Path, seeds: &[String]) -> Result<std::sync::Arc<ws_swarm::Swarm>> {
    let seeds = first_peers(home, seeds)?;
    let any = "0.0.0.0:0".parse().expect("valid");
    let swarm = start_swarm(home, any, trust_policy(&[], 0)?, false, None, None, false).await?;
    if swarm.join(&seeds).await == 0 {
        swarm.shutdown().await;
        return Err(Error::Store(
            "no peer of the network answers: give one with --seed".into(),
        ));
    }
    Ok(swarm)
}

static NODE_PATHS: std::sync::OnceLock<(u32, Vec<std::net::SocketAddr>)> =
    std::sync::OnceLock::new();
static CONNECTIONS_PER_PEER: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(1);

async fn start_swarm(
    home: &Path,
    listen: std::net::SocketAddr,
    trust: ws_swarm::TrustPolicy,
    lan: bool,
    upload: Option<u64>,
    credential: Option<PathBuf>,
    telemetry: bool,
) -> Result<std::sync::Arc<ws_swarm::Swarm>> {
    let identity = load_identity(home)?;
    let mut cfg = ws_swarm::SwarmConfig::new(home.to_path_buf(), trust);
    cfg.listen = listen;
    cfg.telemetry_enabled = telemetry;
    cfg.credential = match credential {
        Some(p) => Some(
            ws_swarm::trust::Credential::from_bytes(&std::fs::read(p)?)
                .map_err(|e| Error::Store(e.to_string()))?,
        ),
        None => None,
    };
    if let Some((paths, also)) = NODE_PATHS.get() {
        cfg.node.max_paths = *paths;
        cfg.node.also_at = also.clone();
    }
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
    prune: bool,
    refine: Option<&str>,
    merged: Option<merge_cmd::Merged>,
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

    let refine = match refine {
        Some(f) => {
            Some(Format::parse(f).ok_or_else(|| Error::Store(format!("unknown format '{f}'")))?)
        }
        None => None,
    };
    let mut refined = 0usize;

    let gguf = src
        .files
        .iter()
        .find(|f| f.kind == ws_core::manifest::FileKind::Gguf);
    if gguf.is_some() && src.files.len() > 1 {
        return Err(Error::Store(
            "a GGUF model in several files must be merged into one first".into(),
        ));
    }
    if merged.is_some() && gguf.is_some() {
        return Err(Error::Store(
            "--merge-experts needs the original safetensors model".into(),
        ));
    }
    let is_float = |d: &str| matches!(d, "F32" | "F16" | "BF16");

    // classify tensors: float matrices with block-aligned rows are
    // quantizable; everything else is carried as F32. From a GGUF file, tensors
    // that are already quantized are carried as they are.
    struct Plan {
        name: String,
        shape: Vec<u64>,
        dtype: String,
        quantizable: bool,
    }
    let plans: Vec<Plan> = src
        .tensors
        .iter()
        .filter(|t| src.files[t.file as usize].kind != ws_core::manifest::FileKind::Opaque)
        .filter(|t| merged.as_ref().is_none_or(|m| !m.gone.contains(&t.name)))
        .map(|t| {
            let mut shape = t.shape.clone();
            let hf = gguf.is_none() || src.tensor("model.embed_tokens.weight").is_some();
            if !hf {
                shape.reverse(); // GGUF lists the fastest dimension first
            }
            // the token table and the matrices of layers, not the norms a GGUF file may hold in 2-D
            let wide = shape.len() == 2 || (!hf && shape.len() == 3 && t.name.contains("_exps"));
            Plan {
                name: t.name.clone(),
                // tables that are added to or exponentiated, not multiplied with, stay exact
                quantizable: wide
                    && !t.name.contains("position_embedding")
                    && !t.name.ends_with("A_log")
                    && shape[shape.len() - 1].is_multiple_of(32)
                    && is_float(&t.dtype),
                shape,
                dtype: t.dtype.clone(),
            }
        })
        .collect();
    if plans.is_empty() {
        return Err(Error::Store(
            "source model has no tensors to quantize".into(),
        ));
    }
    for p in plans.iter().filter(|p| !p.quantizable) {
        if !is_float(&p.dtype) && Format::parse(&p.dtype).is_none() {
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
                fixed_bytes += match src.tensor(&p.name) {
                    Some(t) if !is_float(&p.dtype) => t.len,
                    _ => elems * 4,
                };
                continue;
            }
            let view = provider
                .read_tensor(&p.name, ReadOptions::lane(Lane::Background))
                .await?;
            let data = ws_quant::convert::decode_float(&p.dtype, &view.data.to_bytes())
                .ok_or_else(|| Error::Store(format!("cannot decode {}", p.name)))?;
            let cols = p.shape[p.shape.len() - 1] as usize;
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
    let mut pruned: Vec<f64> = Vec::new();
    for p in &plans {
        let view = provider
            .read_tensor(&p.name, ReadOptions::lane(Lane::Background))
            .await?;
        if let Some(format) = Format::parse(&p.dtype).filter(|_| !is_float(&p.dtype)) {
            *tally.entry(format.name()).or_default() += 1;
            outs.push(OutTensor {
                name: p.name.clone(),
                shape: p.shape.clone(),
                format,
                data: view.data.to_bytes().to_vec(),
            });
            continue;
        }
        let mut data = ws_quant::convert::decode_float(&p.dtype, &view.data.to_bytes())
            .ok_or_else(|| Error::Store(format!("cannot decode {}", p.name)))?;
        if let Some(from) = merged.as_ref().and_then(|m| m.mean.get(&p.name)) {
            let mut sum = vec![0f64; data.len()];
            for (other, share) in from {
                let v = provider
                    .read_tensor(other, ReadOptions::lane(Lane::Background))
                    .await?;
                let dtype = src.tensor(other).map_or("", |t| t.dtype.as_str());
                let x = ws_quant::convert::decode_float(dtype, &v.data.to_bytes())
                    .filter(|x| x.len() == sum.len())
                    .ok_or_else(|| Error::Store(format!("cannot average {other}")))?;
                sum.iter_mut()
                    .zip(x)
                    .for_each(|(s, x)| *s += share * f64::from(x));
            }
            data = sum.into_iter().map(|s| s as f32).collect();
        }
        // like the sparse recipes for GPUs: layer matrices only, not the token tables
        if prune
            && p.quantizable
            && p.shape.len() == 2
            && !p.name.starts_with("token_embd")
            && !p.name.contains("embed")
            && !p.name.contains("lm_head")
        {
            let (rows, cols) = (p.shape[0] as usize, p.shape[1] as usize);
            if let Some(s) = ws_quant::sparsity::prune(&data, rows, cols) {
                pruned.push(ws_quant::sparsity::pruning_error(&data, &s));
                data = s.to_dense();
            }
        }
        let (fmt, bytes) = if p.quantizable {
            let f = chosen[&p.name];
            (
                f,
                QuantMatrix::quantize(f, &data, p.shape[p.shape.len() - 1] as usize, None).data,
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
        let rest = refine.filter(|_| p.quantizable && p.name.contains(".experts."));
        if let Some(r) = rest {
            let cols = p.shape[1] as usize;
            let nested = ws_moe::precision::NestedExpert::build(&data, cols, fmt, r);
            refined += 1;
            *tally.entry(r.name()).or_default() += 1;
            outs.push(OutTensor {
                name: format!("{}{}", p.name, ws_runtime::loader::REFINE),
                shape: p.shape.clone(),
                format: r,
                data: nested.refinement.data.to_vec(),
            });
        }
        outs.push(OutTensor {
            name: p.name.clone(),
            shape: p.shape.clone(),
            format: fmt,
            data: bytes.to_vec(),
        });
    }
    if refine.is_some() && refined == 0 {
        return Err(Error::Store(
            "--refine: this model has no experts stored one by one that can be quantized".into(),
        ));
    }
    let total: u64 = outs.iter().map(|t| t.data.len() as u64).sum();
    let weights: u64 = outs
        .iter()
        .filter(|t| !t.name.ends_with(ws_runtime::loader::REFINE))
        .map(|t| t.shape.iter().product::<u64>())
        .sum();
    let model_name = name.unwrap_or_else(|| format!("{}-quant", src.name));
    let meta = match gguf {
        // the same model for the same engines: everything the source says about itself, but not its precision
        Some(f) => {
            let mut want = 4u64 << 20;
            let kept = loop {
                let len = f.size.min(want);
                let head = provider
                    .read_range(&f.path, 0, len, ReadOptions::lane(Lane::Background))
                    .await?
                    .to_bytes();
                match ws_quant::gguf::metadata(&head) {
                    Some(m) => break m,
                    None if len < f.size => want *= 4,
                    None => return Err(Error::Store("the GGUF metadata cannot be read".into())),
                }
            };
            let mut m: Vec<(String, Meta)> = kept
                .into_iter()
                .filter(|(k, _)| {
                    !matches!(
                        k.as_str(),
                        "general.file_type"
                            | "general.quantization_version"
                            | "general.alignment"
                            | "general.name"
                    )
                })
                .collect();
            m.push(("general.name".into(), Meta::Str(model_name.clone())));
            m.push(("general.quantization_version".into(), Meta::U32(2)));
            m
        }
        None => {
            let mut m = vec![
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
            // the tensors keep their names and the model its own description, so the artifact runs by itself
            m.push((
                ws_core::format::LAYOUT.to_string(),
                Meta::Str("row-major".into()),
            ));
            for f in &src.files {
                let text = [".json", ".jinja", ".txt"]
                    .iter()
                    .any(|e| f.path.ends_with(e));
                if !text || f.path.contains('/') || f.path.ends_with(".index.json") {
                    continue;
                }
                if let Some(mut t) = ws_runtime::encoder::side_file(provider, &f.path).await {
                    if let Some(g) = merged.as_ref().filter(|_| f.path == "config.json") {
                        let mut v: serde_json::Value = serde_json::from_str(&t)?;
                        v[ws_runtime::config::EXPERT_ALIAS] = serde_json::to_value(&g.alias)?;
                        t = v.to_string();
                    }
                    let key = format!("{}{}", ws_core::format::EMBEDDED_FILE, f.path);
                    m.push((key, Meta::Str(t)));
                }
            }
            m
        }
    };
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
    } + if prune { "-2of4" } else { "" }
        + if refine.is_some() { "-nested" } else { "" }
        + if merged.is_some() { "-merged" } else { "" });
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
                at: None,
            })
            .collect(),
    })?;
    let mix: Vec<String> = tally.iter().map(|(k, v)| format!("{v}×{k}")).collect();
    let pruning = if pruned.is_empty() {
        String::new()
    } else {
        format!(
            "\npruned      {} matrices to 2:4; relative weight error {:.1}% on average, {:.1}% at worst",
            pruned.len(),
            100.0 * pruned.iter().sum::<f64>() / pruned.len() as f64,
            100.0 * pruned.iter().fold(0f64, |m, e| m.max(*e))
        )
    };
    Ok(format!(
        "root        {root}\nvariant of  {source}\nformats     {}\nsize        {} ({:.2} effective bits/weight){pruning}{}\nwritten     {}",
        mix.join(" "),
        human(total),
        total as f64 * 8.0 / weights as f64,
        merged.map_or(String::new(), |m| m.summary),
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

fn parse_share(s: &str) -> std::result::Result<f64, String> {
    s.parse::<f64>()
        .ok()
        .filter(|v| (0.0..1.0).contains(v))
        .ok_or_else(|| "a share between 0 and 1 (exclusive)".into())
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
    if let Cmd::Matrix(a) = cli.cmd {
        // the matrix uses its own isolated store unless --home is given; it must not touch the user's default one
        let h = cli.home.clone();
        return tokio::task::spawn_blocking(move || matrix_cmd::run(a, h))
            .await
            .map_err(|e| Error::Store(e.to_string()))?;
    }
    if let Cmd::Redact(a) = cli.cmd {
        return matrix_cmd::redact_files(a);
    }
    let home = cli
        .home
        .clone()
        .unwrap_or_else(ws_store::fsutil::default_home);
    let store = ObjectStore::open(&home)?;
    run_cmd::set_expert_options(cli.expert_low_precision.clone(), &home);
    run_cmd::set_pace(cli.tune_threads, cli.max_temperature, &home)?;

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
    let draft_model = match &cli.draft_model {
        Some(r) if r == "auto" => match &cli.cmd {
            Cmd::Run { reference, .. } | Cmd::Serve { reference, .. } => {
                run_cmd::find_draft(&store, &store.resolve(reference)?).await?
            }
            _ => None,
        },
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
            let _mark = copy.then(|| store.importing()).transpose()?;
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
                            at: None,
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
            for a in store.names(&root) {
                println!("also named  {}@{}", a.name, a.revision);
            }
            if let Some(w) = m.weights_id()? {
                println!("weights     {w}");
            }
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
            all,
            revision,
            name,
            no_keep,
            copy,
        } => {
            let place = match revision {
                Some(r) => format!("hf:{repo}@{r}"),
                None => format!("hf:{repo}"),
            };
            let select = source_cmd::Selection {
                include,
                all,
                accept_terms: None,
            };
            source_cmd::network_first(
                &home,
                &store,
                source_cmd::ImportArgs::plain(place, select, name, copy || !no_keep),
            )
            .await?;
        }

        Cmd::Source { cmd } => source_cmd::run(&home, &store, cmd).await?,

        Cmd::List { json, removed } => {
            if removed {
                let t = store.tombstones()?;
                if json {
                    print_json(&t)?;
                } else {
                    for t in t {
                        println!("{}  {}@{}", t.root, t.name, t.revision);
                    }
                }
                return Ok(());
            }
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
            source_cmd::show_where(&store, &root)?;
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

        Cmd::Matrix(_) | Cmd::Redact(_) => {
            unreachable!("`matrix` and `redact` return before the store is opened")
        }

        Cmd::Mount {
            reference,
            mountpoint,
            readahead_mib,
            ram_budget,
        } => {
            let root = store.resolve(&reference)?;
            let mut cfg = ProviderConfig::default();
            if let Some(b) = ram_budget {
                cfg.ram_budget = parse_size(&b).map_err(Error::Store)?;
            }
            let provider = WeightProvider::open_local(&store, &root, cfg)?;
            std::fs::create_dir_all(&mountpoint)?;
            let opts = ws_mount::MountOptions {
                readahead: readahead_mib << 20,
                ..Default::default()
            };
            let mounted = ws_mount::mount(
                provider,
                tokio::runtime::Handle::current(),
                &mountpoint,
                opts,
            )
            .map_err(|e| {
                Error::Store(format!(
                    "cannot mount at {}: {e} (needs FUSE: /dev/fuse and fusermount)",
                    mountpoint.display()
                ))
            })?;
            println!(
                "mounted {} at {} (read-only; Ctrl-C or `fusermount -u` to stop)",
                reference,
                mountpoint.display()
            );
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            wait_for_shutdown().await;
            let (r, b, e) = (
                mounted
                    .stats
                    .reads
                    .load(std::sync::atomic::Ordering::Relaxed),
                mounted
                    .stats
                    .bytes
                    .load(std::sync::atomic::Ordering::Relaxed),
                mounted
                    .stats
                    .errors
                    .load(std::sync::atomic::Ordering::Relaxed),
            );
            drop(mounted);
            println!("unmounted: {r} reads, {} served, {e} errors", human(b));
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
            if store.drop_name(&root, &reference)? {
                println!(
                    "removed the name {reference}; the same files are still stored as {root} under another name"
                );
                return Ok(());
            }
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
            images,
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
            let _mark = ws_store::activity::InferenceMark::new(&home);
            run_cmd::run(
                &provider,
                run_cmd::RunArgs {
                    dflash,
                    eagle,
                    draft_model,
                    ctx,
                    expert_budget,
                    adapter: run_cmd::open_adapter(&store, adapter.as_deref(), merge_adapter)
                        .await?,
                    prompt,
                    images,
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

        Cmd::Compete {
            reference,
            contenders,
            text,
            tokens,
            max_tokens,
            max_kl,
            max_size,
            heads,
            tokenizer,
            config,
            threads,
            json,
        } => {
            compete_cmd::run(
                &store,
                compete_cmd::CompeteArgs {
                    reference,
                    contenders,
                    text,
                    tokens,
                    max_tokens,
                    limits: ws_quant::tournament::Constraints {
                        max_output_error: max_kl,
                        max_bytes: max_size,
                    },
                    heads,
                    config,
                    tokenizer,
                    threads,
                    ctx,
                    json,
                },
            )
            .await?;
        }

        Cmd::Simulate(a) => sim_cmd::run(a)?,
        Cmd::Transcribe(a) => {
            let root = store.resolve(&a.reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            transcribe_cmd::run(&provider, a).await?;
        }
        Cmd::Embed {
            reference,
            texts,
            pooling,
            dimensions,
            similarity,
            quantize,
            tokenizer,
            threads,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            embed_cmd::run(
                &provider,
                embed_cmd::EmbedArgs {
                    texts,
                    pooling,
                    dimensions,
                    similarity,
                    load: run_cmd::LoadArgs {
                        heads: None,
                        quantize,
                        tokenizer,
                        config: None,
                        threads,
                        stream_budget: None,
                        prefetch: 0,
                        ctx,
                        expert_budget: None,
                        adapter: None,
                    },
                },
            )
            .await?;
        }

        Cmd::Check {
            reference,
            tokens,
            images,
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
                    images,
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
            let _mark = ws_store::activity::InferenceMark::new(&home);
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
            serving,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            run_cmd::serve(
                &store,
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
                    eagle,
                    draft_model,
                    dflash,
                    serving,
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
            DeltaCmd::Lora {
                base,
                target,
                out,
                max_rank,
                tolerance,
                partial,
            } => {
                let (br, tr) = (store.resolve(&base)?, store.resolve(&target)?);
                let bp = WeightProvider::open_local(&store, &br, ProviderConfig::default())?;
                let tp = WeightProvider::open_local(&store, &tr, ProviderConfig::default())?;
                let r = lora_cmd::extract(&bp, &tp, &out, max_rank, tolerance, partial).await?;
                let ranks: std::collections::BTreeSet<usize> =
                    r.updates.iter().map(|(_, k)| *k).collect();
                println!(
                    "adapter     {} in {} ({:.2}% of the target's {})",
                    human(r.bytes),
                    out.display(),
                    100.0 * r.bytes as f64 / tp.manifest().total_size().max(1) as f64,
                    human(tp.manifest().total_size())
                );
                println!(
                    "updates     {} matrices, ranks {ranks:?}; {} tensors unchanged",
                    r.updates.len(),
                    r.unchanged
                );
                for (n, why) in &r.missed {
                    println!("left out    {n}: {why}");
                }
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
                                at: None,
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
            let numa = ws_infer::topology::probe_numa();
            let gpus = plan_cmd::gpu_topology();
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
                for (node, cpus) in &numa.nodes {
                    println!("numa node   {node}: {} CPUs", cpus.len());
                }
                if let Some(t) = &gpus {
                    for (i, row) in t.links.iter().enumerate() {
                        let near: Vec<String> = row
                            .iter()
                            .enumerate()
                            .filter(|(j, _)| *j != i)
                            .map(|(j, l)| format!("gpu{j} {l:?}"))
                            .collect();
                        println!("gpu{i} links  {}", near.join(", "));
                    }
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
            measured,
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
                measured: {
                    let mut m = ws_telemetry::ProfileStore::open(&plan_cmd::profiles_path(&home))?;
                    if let Some(f) = &measured {
                        let res = serde_json::from_slice(&std::fs::read(f)?)?;
                        let mut only = ws_telemetry::ProfileStore::in_memory();
                        let n = plan_cmd::record_matrix(&res, &spec, &hw, &mut only)?;
                        eprintln!("using {n} measured decode runs from {}", f.display());
                        m = only;
                    }
                    m
                },
                priors: ws_telemetry::ProfileStore::open(&plan_cmd::priors_path(&home))?,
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
            prune_2_4,
            refine,
            merge_experts,
            drop_experts,
            out,
            name,
            revision,
        } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            let merged = match merge_experts {
                Some(similar) => {
                    let m = &store.load_envelope(&root)?.manifest;
                    let usage = run_cmd::expert_usage(&home, &root);
                    Some(
                        merge_cmd::merge(&provider, m, similar, drop_experts, usage.as_deref())
                            .await?,
                    )
                }
                None => None,
            };
            let rep = quantize_model(
                &store,
                &provider,
                &root,
                format.as_deref(),
                budget,
                prune_2_4,
                refine.as_deref(),
                merged,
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
            credential,
            upkeep_minutes,
            repair_margin,
            share_measurements,
            rescue,
            rescue_keep_free,
            rescue_copies,
            no_bt,
            rescue_pirateface: _,
            bt: _,
            gateway: door,
            heartbeat_minutes,
            mut torrent,
            rescue_minutes,
        } => {
            let seeds = first_peers(&home, &seeds)?;
            let swarm = start_swarm(
                &home,
                listen,
                trust_policy(&trust, 1)?,
                lan,
                upload_limit,
                credential,
                share_measurements,
            )
            .await?;
            let me = swarm.contact();
            println!("listening {}@{}", me.id, me.addr);
            let known = swarm.join(&seeds).await;
            let announced = swarm.announce_all().await?;
            println!("joined: {known} peers known, {announced} announcements");
            let _maintenance = swarm.start_maintenance();
            let _upkeep = (upkeep_minutes > 0).then(|| {
                swarm.start_upkeep(ws_swarm::swarm::Upkeep {
                    every: std::time::Duration::from_secs(upkeep_minutes * 60),
                    margin_percent: repair_margin,
                    ..Default::default()
                })
            });
            let _watch = swarm.watch_inference(home.clone());
            let _sharing = share_measurements.then(|| {
                swarm_cmd::share_measurements(
                    swarm.clone(),
                    store.clone(),
                    home.clone(),
                    std::time::Duration::from_secs(6 * 3600),
                )
            });
            let key = source_cmd::my_key(&home, &store)?;
            let _statements = swarm.start_statements(std::time::Duration::from_secs(12 * 3600));
            let _heartbeat = swarm.start_heartbeat(
                key,
                std::time::Duration::from_secs(heartbeat_minutes.max(1) * 60),
            );
            let own = register_cmd::NodeSettings::load(&home)?;
            let bt = own.torrents() && !no_bt;
            let hold = rescue.or(own.hold).unwrap_or(register_cmd::DEFAULT_HOLD);
            if hold > 0 {
                println!(
                    "holding     up to {} of models others may lose (settings --hold 0 turns it off)",
                    human(hold)
                );
            }
            if bt {
                if torrent.bt_listen.is_none() && !torrent.bt_closed {
                    // the usual port, or any if another program has it
                    let usual: std::net::SocketAddr = "0.0.0.0:6881".parse().expect("valid");
                    let free = std::net::TcpListener::bind(usual).is_ok();
                    let any = "0.0.0.0:0".parse().expect("valid");
                    torrent.bt_listen = Some(if free { usual } else { any });
                }
                println!(
                    "torrents    on: Pirate Face's peers and trackers see this machine's address (settings --torrents off turns it off)"
                );
            }
            let rescue = (hold > 0).then_some(rescue_cmd::RescueArgs {
                budget: hold,
                keep_free: rescue_keep_free,
                copies: rescue_copies,
                pirateface: bt,
            });
            let every = std::time::Duration::from_secs(rescue_minutes.max(1) * 60);
            let _sync = swarm.start_sync(every);
            let _rescue = Some({
                rescue_cmd::keep_going(
                    home.clone(),
                    swarm.clone(),
                    rescue,
                    bt.then_some(torrent),
                    every,
                )
            });
            if let Some(addr) = door {
                let l = tokio::net::TcpListener::bind(addr).await?;
                let at = l.local_addr()?;
                ws_store::places::set_own_door(at.port());
                println!("gateway     http://{at}  (HF_ENDPOINT=http://{at})");
                if !at.ip().is_loopback() {
                    println!(
                        "note        everybody who can reach {at} can make this machine fetch models"
                    );
                }
                let key = source_cmd::my_key(&home, &store)?;
                tokio::spawn(gateway::Gateway::new(home.clone(), swarm.clone(), key, at).serve(l));
            }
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

        Cmd::Register(a) => {
            tokio::task::block_in_place(|| register_cmd::run_register(&home, &store, a))?
        }

        Cmd::Use(a) => tokio::task::block_in_place(|| register_cmd::run_use(&store, a))?,

        Cmd::Settings {
            hold,
            torrents,
            seeds,
        } => {
            let mut s = register_cmd::NodeSettings::load(&home)?;
            for x in seeds.iter().filter(|x| *x != "none" && *x != "default") {
                parse_contact(x)?;
            }
            if hold.is_some() || torrents.is_some() || !seeds.is_empty() {
                s.hold = hold.or(s.hold);
                s.torrents = torrents.map(|t| t == "on").or(s.torrents);
                if !seeds.is_empty() {
                    s.seeds = seeds;
                    s.seeds.retain(|x| x != "default");
                }
                s.save(&home)?;
            }
            s.show();
        }

        Cmd::Versions {
            reference,
            seeds,
            json,
        } => {
            let root = store.resolve(&reference)?;
            let swarm = join_network(&home, &seeds).await?;
            let _ = swarm.learn_about(&root).await;
            swarm.learn_names(&root)?;
            let all = swarm.versions(&root).await;
            swarm.shutdown().await;
            let all = all?;
            if json {
                print_json(&all)?;
            } else {
                register_cmd::show_versions(&reference, &all);
            }
        }

        Cmd::Sync { seeds } => {
            let seeds = first_peers(&home, &seeds)?;
            source_cmd::my_key(&home, &store)?;
            let any = "0.0.0.0:0".parse().expect("valid");
            let swarm =
                start_swarm(&home, any, trust_policy(&[], 0)?, false, None, None, false).await?;
            swarm.join(&seeds).await;
            let r = swarm.sync_once(usize::MAX, &mut 0).await?;
            println!(
                "checked     {} chunks, {} damaged and thrown away",
                r.scrubbed, r.damaged
            );
            println!(
                "restored    {} to {} models: {} from the network, {} from the places they come from",
                human(r.restored),
                r.packages,
                human(r.restored.saturating_sub(r.from_reserve)),
                human(r.from_reserve)
            );
            swarm.shutdown().await;
            if r.missing > 0 {
                return Err(Error::Store(format!(
                    "{} chunks could be had nowhere now",
                    r.missing
                )));
            }
        }

        Cmd::Rescue {
            args,
            seeds,
            dry_run,
            torrent,
        } => {
            let seeds = first_peers(&home, &seeds)?;
            if seeds.is_empty() && !args.pirateface {
                return Err(Error::Store(
                    "nothing to look at: give --seed for the swarm, --pirateface, or both".into(),
                ));
            }
            source_cmd::my_key(&home, &store)?;
            let swarm = if seeds.is_empty() {
                None
            } else {
                let any = "0.0.0.0:0".parse().expect("valid");
                let s = start_swarm(&home, any, trust_policy(&[], 0)?, false, None, None, false)
                    .await?;
                s.join(&seeds).await;
                Some(s)
            };
            rescue_cmd::once(&home, &store, swarm.as_ref(), &args, &torrent, dry_run).await?;
            if let Some(s) = swarm {
                s.shutdown().await;
            }
        }

        Cmd::Invite { cmd } => swarm_cmd::invite(&home, cmd)?,

        Cmd::Curate { cmd } => swarm_cmd::curate(cmd)?,

        Cmd::Pull {
            root,
            select,
            seeds,
            plan,
            trust,
            threshold,
            manifest_only,
            restore,
        } => {
            if let Ok(id) = ObjectId::from_hex(&root) {
                pull_cmd::refuse_removed(&store, &id, restore)?;
            }
            let seeds = first_peers(&home, &seeds)?;
            let swarm = start_swarm(
                &home,
                "0.0.0.0:0".parse().expect("valid"),
                trust_policy(&[], 0)?,
                false,
                None,
                None,
                false,
            )
            .await?;
            if swarm.join(&seeds).await == 0 {
                if ObjectId::from_hex(&root).is_ok() {
                    swarm.shutdown().await;
                    return Err(Error::Store(
                        "no peer of the network answers: give one with --seed".into(),
                    ));
                }
                println!(
                    "note        no peer of the network answers (--seed names one): reading from the place itself"
                );
            }
            let keys: Vec<PublicKey> = trust
                .iter()
                .map(|k| PublicKey::from_hex(k))
                .collect::<Result<_>>()?;
            let a = pull_cmd::PullArgs {
                what: root,
                select,
                plan,
                signers: keys,
                threshold,
                manifest_only,
                restore,
            };
            let done = pull_cmd::pull(&home, &swarm, a).await;
            swarm.shutdown().await;
            done?;
        }

        Cmd::Publish {
            reference,
            seeds,
            tier,
            i_have_the_rights,
            k,
            n,
            replication,
            sign,
        } => {
            let root = store.resolve(&reference)?;
            let env = store.load_envelope(&root)?;
            let license = env.manifest.license.as_deref().unwrap_or("");
            if !i_have_the_rights && !ws_swarm::curation::redistributable(license) {
                return Err(Error::Store(format!(
                    "not published: the manifest's licence ({}) is not one known to permit redistributing the weights. Import with --license, or add --i-have-the-rights if you hold them",
                    if license.is_empty() {
                        "none given"
                    } else {
                        license
                    }
                )));
            }
            let (k, n) = tier.map_or((k, n), |t| (t.params().k, t.params().n));
            let seeds = first_peers(&home, &seeds)?;
            let swarm = start_swarm(
                &home,
                "0.0.0.0:0".parse().expect("valid"),
                trust_policy(&[], 0)?,
                false,
                None,
                None,
                false,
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
            register_cmd::show_beats(&store)?;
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
                Cmd::Run { .. } | Cmd::Chat { .. } | Cmd::Serve { .. } | Cmd::Embed { .. }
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
    run_cmd::set_gpu_resident(cli.gpu_resident);
    run_cmd::set_early_exit(cli.early_exit);
    run_cmd::set_prepack(cli.prepack);
    ws_provider::set_default_compressed_ram(cli.compressed_ram.unwrap_or(0));
    run_cmd::set_ffn_drop(cli.ffn_drop);
    let _ = NODE_PATHS.set((cli.max_paths.clamp(1, 16), cli.also_at.clone()));
    CONNECTIONS_PER_PEER.store(
        cli.connections_per_peer.clamp(1, 16),
        std::sync::atomic::Ordering::Relaxed,
    );
    if cli.gpu {
        match ws_gpu::Gpu::new_with(cli.gpu_backend, cli.gpu_software) {
            Ok(g) => {
                let i = g.info();
                eprintln!("gpu: {} ({}, {})", i.name, i.backend, i.kind);
                ws_runtime::matrix::enable_gpu(g, if cli.gpu_resident { 0 } else { cli.gpu_min });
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
