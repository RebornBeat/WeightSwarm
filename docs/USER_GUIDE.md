# WeightSwarm user guide

WeightSwarm stores model weights as content-addressed chunks, can fetch them from peers or HTTPS
origins, verifies every chunk by hash, and runs supported models on the CPU. Everything below is the
`weightswarm` command line; `weightswarm <command> --help` is always authoritative.

## 1. Check the machine

    weightswarm doctor

Shows the CPU kernels in use (AVX2+FMA or portable — results are identical, only speed differs),
memory, free disk where the store lives, stored models, and when a model will not fit in memory.

## 2. Get a model into the store

From local files (the store *links* to your files and copies nothing unless you pass `--copy`):

    weightswarm import ./Qwen2.5-0.5B --name qwen
    weightswarm import ./model.Q4_K_M.gguf --name gemma-q4

From a Hugging Face repository without keeping a local copy (disks too small for the model):

    HF_TOKEN=...  weightswarm import-hf Qwen/Qwen2.5-0.5B --include '*.safetensors' --include '*.json'
    weightswarm import-url weights=https://host/model.gguf tokenizer.json=https://host/tokenizer.json --name m

The file is streamed once to build its manifest; afterwards chunks are fetched with HTTP `Range`
requests and hash-verified. The token is read from the environment at request time, only its *name* is
stored, and it is never sent to a different host after a redirect (CDN). Use `--copy` to keep chunks on disk.

From the swarm: `weightswarm pull <root>` (see the operator guide for running nodes).

List and inspect: `weightswarm list`, `show <ref>`, `verify <ref>`, `status`. A `<ref>` is a name or a manifest root prefix.

## 3. Run a model

    weightswarm run qwen --prompt "The capital of France is" --max-new 32
    weightswarm chat qwen --system "You are terse."
    weightswarm serve qwen --addr 127.0.0.1:8080 --api-key $KEY

Useful options (same for run, chat, serve, check):

| option | effect |
|---|---|
| `--quantize q8_0\|q4_0\|q4_1…` | quantize while loading (16-bit checkpoints stay 16-bit otherwise) |
| `--kv f32\|q8_0\|q4_0` | KV-cache format; q8_0 is about 3.8× smaller than f32 with negligible error, q4_0 about 7× smaller at a visible but small quality cost (needs a head size divisible by 32; otherwise f32 is used) |
| `--ctx N` | context window to allocate (default: the model's, at most 8192) |
| `--threads N` | worker threads (default: all cores) |
| `--stream-budget 2GiB --prefetch 2` | keep only that much of the model resident; layers stream from the store with read-ahead |
| `--expert-budget 1GiB` | for mixture-of-experts models: memory for the expert cache |
| `--adapter <ref>` | apply a stored PEFT LoRA adapter; `--merge-adapter` folds it into the weights at load |
| `--speculative` | exact speculative decoding with a self-drafter |
| `--tokenizer file`, `--config file` | override what the model directory provides |

Supported architectures: Llama/Mistral, Gemma 1/2/3, Qwen2, Qwen3, Phi-3, Granite, SmolLM3, OLMo, OLMo-2, StableLM, Starcoder2, Phi-2, Qwen2/3-MoE, Mixtral,
Granite-MoE, Muse Glimmer text decoder; formats: safetensors (f32/f16/bf16) and GGUF (F32, F16, Q4_0, Q4_1, Q5_0, Q5_1,
Q8_0, Q2_K–Q8_K, IQ4_NL, IQ4_XS as listed by `CHECKLIST.md`). A model whose `model_type` is not supported
is refused with a message naming it.

## 4. The HTTP API

`serve` speaks a subset of the OpenAI API:

- `POST /v1/chat/completions`, `POST /v1/completions` — `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`,
  `stop`, `stream` (server-sent events), `response_format: {"type": "json_object"}` for JSON-constrained decoding.
- `GET /v1/models`, `GET /health` (no key needed), `GET /metrics` (JSON), `GET /metrics/prometheus` (text exposition).

Errors use `{"error": {"message", "type"}}`. `401` bad key, `408` slow request, `413` body too large,
`503` all slots busy or too many connections (with `Retry-After`). With `--api-key`, send `Authorization: Bearer <key>`.
The key can also be given as `WEIGHTSWARM_API_KEY`, which keeps it out of the process list.

## 5. Verify an implementation against another

    weightswarm check qwen --tokens 1,2,3 --expect expected_logits.json

`scripts/verify_model.py` and `scripts/verify_tiny.py` automate this against Hugging Face transformers.

## 6. Analysis and planning

`probe` (this machine), `plan <ref>` (variant, backend, placement), `levers [--for <ref>]` (which of the 120
acceleration levers apply and which are built), `foundry` and `capsule` (analysis and signed recipes),
`quantize` (write a quantized GGUF variant), `delta` (compress a fine-tune against its base).
