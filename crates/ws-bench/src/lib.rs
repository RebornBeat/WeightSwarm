//! The engine-adapter and comparison harness (Roadmap Phase 1.4 and Part X; Review §18, §38, §58, §80).
//!
//! WeightSwarm is both a weight layer that other engines can run on top of and an engine of its own. This
//! crate measures exactly that, on one machine, with one method:
//!
//! * [`engine`]: how to start llama.cpp, vLLM, SGLang, MLX-LM, TGI, TensorRT-LLM, ExLlamaV2 or WeightSwarm itself,
//! * [`provision`]: how the model reaches the engine (the user's own file, a WeightSwarm export, or a FUSE mount),
//! * [`procs`]: process-group management with peak RSS and CPU accounting,
//! * [`client`]: a streaming OpenAI-compatible client measuring TTFT, inter-token latency and throughput,
//! * [`matrix`]: the interleaved, paired, seeded run of every arm and workload, plus the analysis,
//! * [`report`]: JSON, Markdown and the redacted bundle users send back,
//! * [`hw`] and [`redact`]: the machine fingerprint and what must never leave a machine.

pub mod client;
pub mod engine;
pub mod hw;
pub mod matrix;
pub mod procs;
pub mod provision;
pub mod redact;
pub mod report;
