# WeightSwarm user guide

WeightSwarm stores model weights as content-addressed chunks, can fetch them from peers or HTTPS
origins, verifies every chunk by hash, and runs supported models on the CPU. Everything below is the
`weightswarm` command line; `weightswarm <command> --help` is always authoritative.

## 1. Check the machine

    weightswarm doctor

Shows the CPU kernels in use,
memory, free disk where the store lives, stored models, and when a model will not fit in memory.

## 2. Get a model into the store

From local files (the store *links* to your files and copies nothing unless you pass `--copy`):

    weightswarm import ./Qwen2.5-0.5B --name qwen
    weightswarm import ./model.Q4_K_M.gguf --name gemma-q4

From the network, by the name a model has at Hugging Face, ModelScope or Pirate Face:

    weightswarm pull hf:Qwen/Qwen2.5-0.5B --seed <node-id>@host:7447      # --seed only the first time
    weightswarm pull pf:HuggingFaceTB/SmolLM2-135M-Instruct
    weightswarm source find hf:Qwen/Qwen2.5-0.5B                          # only look

The data comes from other nodes. If nobody has the model yet, it is read from that place once, and from then on others get it from you. Every file is compared with the hashes the place publishes. For
models that need an account set `HF_TOKEN`; only the variable's name is stored, and the token goes to that site alone. [SOURCES.md](SOURCES.md) explains the whole of it.

Without a network, straight from the place:

    weightswarm source import hf:Qwen/Qwen2.5-0.5B
    weightswarm source import hf:unsloth/some-GGUF --include '*Q4_K_M*'
    weightswarm import-url weights=https://host/model.gguf tokenizer.json=https://host/tokenizer.json --name m

If the disk is too small, `--no-keep` stores only the description and reads the data from the place whenever it is needed. That is slow, and it loads the place every time.

### Models you already have

    weightswarm register --scan --dry-run                  # what Ollama, LM Studio, the Hugging Face cache, llama.cpp, GPT4All and Jan have
    weightswarm register --scan                            # offer them; --app ollama for one program only
    weightswarm register ./my-model --from hf:org/name     # one folder or file, compared with the place it is from
    weightswarm versions org/name                          # the same model elsewhere: same files, same weights, other weights
    weightswarm status                                     # are they still there and unchanged?

The files stay where they are and nothing is copied. A running `weightswarm node` looks at them every five minutes, compares some parts with their hashes, and offers them only while they are there and
unchanged. If a file is gone, others are not sent to it; when it is back, it is offered again. If its content has changed, it becomes a version of its own (`changed-...`) that **stays private** until you register it again.

A model is offered only when its licence is known to let anyone pass it on. The others are registered for you alone; `--license apache-2.0` says what you know, `--private` keeps one to yourself.

`weightswarm source add MODEL hf:org/name` compares an imported model with a place and records it; nothing is downloaded.

Is a model still complete? `weightswarm sync --seed <peer>` checks everything stored and repairs it. A running `weightswarm node` does that by itself.

List and inspect: `weightswarm list`, `show <ref>`, `verify <ref>`, `status`. A `<ref>` is a name or a manifest root prefix.

## 3. Run a model

    weightswarm run qwen --prompt "The capital of France is" --max-new 32
    weightswarm chat qwen --system "You are terse."
    weightswarm serve qwen --addr 127.0.0.1:8080 --api-key $KEY

Useful options (same for run, chat, serve, check):

| option | effect |
|---|---|
| `--quantize q8_0\|q4_0\|q4_1…` | quantize while loading (16-bit checkpoints stay 16-bit otherwise) |
| `--kv f32\|q8_0\|q4_0\|plan:SIZE` | KV-cache format; `plan:512MiB` measures every layer on your prompt and gives each its own format within that size; q8_0 is about 3.8× smaller than f32 with negligible error, q4_0 about 7× smaller at a visible but small quality cost (needs a head size divisible by 32; otherwise f32 is used) |
| `--ctx N` | context window to allocate (default: the model's, at most 8192) |
| `--threads N` | worker threads (default: all cores) |
| `--stream-budget 2GiB --prefetch 2` | keep only that much of the model resident; layers stream from the store with read-ahead |
| `--expert-budget 1GiB` | for mixture-of-experts models: memory for the expert cache |
| `--adapter <ref>` | apply a stored PEFT LoRA adapter; `--merge-adapter` folds it into the weights at load |
| `--expert-low-precision q4_0` | with `--stream-budget`: hold little-used experts in a smaller format. The output becomes an approximation |
| `--speculative N` | guess up to N tokens from repetitions in the text and check them; output unchanged |
| `--draft-model REF` or `auto` | guess with a smaller stored model that has the same tokens; `auto` finds one |
| `--early-exit DEPTH` | guess with the model's own first layers |
| `--image FILE` | (run) a picture for LLaVA models; it goes where the prompt says `<image>`, otherwise in front |
| `--prepack auto\|always\|never` | rearrange 8- and 4-bit weights for this CPU at load (faster, needs the memory twice for mapped files) |
| `--tune-threads speed\|energy` | time the loaded model with 1, 2, 4… threads, separately for prompts and single tokens, and use the best; remembered per model. `energy` needs readable RAPL counters |
| `--max-temperature C` | use fewer threads while the processor is at least this hot |
| `--compressed-ram SIZE` | keep evicted 16-bit weights compressed in memory instead of reading them again |
| `--tokenizer file`, `--config file` | override what the model directory provides |

Supported architectures: Llama/Mistral, Gemma 1/2/3, Qwen2, Qwen3, Phi-3, Granite, SmolLM3, OLMo, OLMo-2, StableLM, Starcoder2, Phi-2, Qwen2/3-MoE, Mixtral,
Granite-MoE, DeepSeek V2/V3/V3.2 (safetensors), GLM-4, GLM-4.5 to 4.7 and 4.7 Flash, GLM-5 to 5.2, GLM-5.4 (text; see [GLM-5.4.md](GLM-5.4.md)), MiniMax M2, Solar Open,
dots.llm1, Cohere Command R and R7B/A, OLMo 3, EXAONE 4, ERNIE 4.5 (dense, without biases), Hunyuan dense, Arcee, Seed-OSS, Ministral, Ministral 3 (text), GPT-NeoX, Falcon, BitNet (packed or float), Mamba and Mamba-2, the hybrids Granite 4, Bamba, Falcon-H1 and Jamba, LLaVA with CLIP
or SigLIP towers, Muse Glimmer text decoder; Whisper for speech (`transcribe`); text encoders for embeddings: BERT, RoBERTa, XLM-R; formats: safetensors (f32/f16/bf16) and GGUF (F32, F16, Q4_0, Q4_1, Q5_0, Q5_1,
Q8_0, Q2_K–Q8_K, IQ4_NL, IQ4_XS as listed by `CHECKLIST.md`). A model whose `model_type` is not supported
is refused with a message naming it.

### Several network lines

`--max-paths N` (default 4; 1 turns it off): network paths one connection may use at once, for example Wi-Fi and cable. `--also-at ADDRESS:PORT`: another address this
node can be reached at, such as a forwarded port. Peers behind ordinary home routers are reached with the help of a peer both sides know; this does not work with
"symmetric" routers.

### Speech

    weightswarm import ./whisper-tiny --name whisper
    weightswarm transcribe whisper talk.wav                      # the text
    weightswarm transcribe whisper talk.wav --format srt         # subtitles; also: segments, json
    weightswarm transcribe whisper charla.mp3 --language es      # detected when not given; --translate writes English
    weightswarm serve whisper --addr 127.0.0.1:8081              # OpenAI's transcription API for other programs

Input is WAV, MP3, FLAC, Ogg Vorbis or M4A of any rate (`ffmpeg -i in.webm out.wav` converts the rest). Decoding is greedy, one window at a time: a recording that sends the
model into repetition is not tried again with other settings, and there are no word-level times.

## 4. The HTTP API

`serve` speaks a subset of the OpenAI API, and of Ollama's (`/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version`). Which programs have been tried with it:
[INTEGRATIONS.md](INTEGRATIONS.md).

- `POST /v1/chat/completions`, `POST /v1/completions` — `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`,
  `stop`, `stream` (server-sent events), `response_format: {"type": "json_object"}` for JSON-constrained decoding,
  `cache_salt` (requests share cached context only with the same one), `service_tier: "batch"` for work that can wait.
  Message content may be a list of `text` and `image_url` parts; pictures must be `data:image/...;base64,...` URLs.
- `POST /v1/embeddings` — `input` as text, a list of texts, or token ids; `dimensions` shortens the vectors.
- `POST /v1/audio/transcriptions`, `/v1/audio/translations` — for Whisper models: a form with `file`, `language`, `response_format` (json, text, srt, vtt, verbose_json).
- `GET /v1/models`, `GET /health` (no key needed), `GET /metrics` (JSON), `GET /metrics/prometheus` (text exposition).

Tool calls are refused with 400. Without an API key the server answers only to this machine's own names and not to web pages from elsewhere (403).

Errors use `{"error": {"message", "type"}}`. `401` bad key, `408` slow request, `413` body too large,
`503` all slots busy or too many connections (with `Retry-After`). With `--api-key`, send `Authorization: Bearer <key>`.
A chat longer than the context window is refused with 400, or with `serve --compact-context` its oldest messages are replaced by notes: the user's
short messages word for word and a summary by the model. The answer then has a `compacted` field with those notes, so that you can see what was kept.
The key can also be given as `WEIGHTSWARM_API_KEY`, which keeps it out of the process list.

## 5. Verify an implementation against another

    weightswarm check qwen --tokens 1,2,3 --expect expected_logits.json

`scripts/verify_model.py` and `scripts/verify_tiny.py` automate this against Hugging Face transformers.

## 6. Analysis and planning

`probe` (this machine), `plan <ref>` (variant, backend, placement), `levers [--for <ref>]` (which of the 120
acceleration levers apply and which are built), `foundry` and `capsule` (analysis and signed recipes),
`delta` (compress a fine-tune against its base; `delta lora` writes it as a low-rank adapter), `embed` (vectors for texts),
`simulate` (which erasure codes survive which churn).

    weightswarm quantize qwen --format q8_0 --out qwen-q8.gguf        # one format
    weightswarm quantize qwen --budget 400MB --out qwen-mix.gguf      # the best mix within a size
    weightswarm quantize moe --format q4_0 --refine q4_0 --out m.gguf # experts as a small base plus a refinement
    weightswarm quantize moe --format q8_0 --merge-experts 0.95 --out s.gguf   # store one expert for several that are alike
    weightswarm compete qwen qwen-quant@q8_0 qwen-quant@q4_0          # same text, compared by accuracy, size and speed

`--merge-experts` averages experts whose weights are at least that similar; `--drop-experts SHARE` also leaves out experts used less than that, by the
statistics earlier `--stream-budget` runs left. Both change the model, and how much that costs on a real mixture has not been measured: compare
the result with `compete` before relying on it. They need a safetensors model whose experts are stored one by one.

The result runs by itself in WeightSwarm: configuration and tokenizer travel inside. Other engines read it only if the source was already
a GGUF file. For a file llama.cpp can run, convert the model to an F16 GGUF with llama.cpp's converter first, import that, and
quantize it here.

## 7. Using another engine on a stored model, and comparing engines

The easiest way is the gateway: `weightswarm node --gateway 127.0.0.1:7448` answers in Hugging Face's place and as a registry for Ollama. [INTEGRATIONS.md](INTEGRATIONS.md) has every program. With files:

```
weightswarm use mymodel --in ollama        # or lmstudio, or a folder; one copy on disk serves both
weightswarm mount mymodel /mnt/ws          # read-only FUSE directory; any engine can open the files in it
llama-server -m /mnt/ws/model.gguf         # unmodified engine, verified bytes
weightswarm export mymodel out/            # or write ordinary files
weightswarm matrix --gguf model.gguf       # compare engines alone / fed by WeightSwarm / WeightSwarm's own engine
```

`matrix` and how to send results back: [`TESTING_GUIDE.md`](TESTING_GUIDE.md).
