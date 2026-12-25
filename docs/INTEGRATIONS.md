# WeightSwarm under other programs

Four ways in. No program has to be changed for any of them.

| Way | Command | For |
|---|---|---|
| **A. Gateway, as Hugging Face** | `weightswarm node --gateway 127.0.0.1:7448`, then `HF_ENDPOINT=http://127.0.0.1:7448` for the program | Everything that downloads with `huggingface_hub`, and llama.cpp |
| **B. Gateway, as a registry** | the same, then `ollama pull 127.0.0.1:7448/ORG/NAME:QUANT --insecure` | Ollama |
| **C. Files** | `weightswarm use MODEL --in ollama\|lmstudio\|FOLDER`, `export`, or `mount` (Linux) | Everything that opens files |
| **D. API** | `weightswarm serve MODEL` (port 8080) | Everything that talks to OpenAI's or Ollama's API |

And the other way round: `weightswarm register --scan` offers the models those programs already have, without a copy.

The gateway gives a model from this store, else from the network, else it brings it in from Hugging Face once and offers it from then on. The program gets the data while it arrives.

## Programs

**Tested** means the unchanged program did it on this project's machine (Linux, no GPU) with a small model. **Should work** means it uses a mechanism that was tested with another program. Reports about those are welcome.

### Engines

| Program | Way | State |
|---|---|---|
| Ollama 0.9.6 | B, C, `register` | Tested: pull, answers with the right chat template, `use --in ollama` leaves one copy on disk |
| llama.cpp (`llama-cli`, `llama-server`, `-hf`) | A with `HF_ENDPOINT`; C | Tested: `llama-completion -hf`, build 13636 |
| llama-cpp-python | A, C | Tested: `Llama.from_pretrained` |
| transformers 5.27 | A, C | Tested |
| sentence-transformers | A | Tested |
| faster-whisper | A | Tested |
| diffusers | A, C | Tested with a tiny pipeline |
| vLLM, SGLang | A, C | Should work: both download with `huggingface_hub`. `weightswarm matrix --hf-dir` runs them on a machine with a GPU |
| Text Generation Inference, TensorRT-LLM, LMDeploy, ExLlamaV2 and V3, KTransformers | A for the download, else C | Should work |
| MLX, mlx-lm | A, C | Should work; nobody has tried on a Mac |
| ComfyUI | C into `models/`, or A for nodes that use `huggingface_hub` | Should work |

### Desktop programs

| Program | Way | State |
|---|---|---|
| LM Studio | C (`--in lmstudio`), D is not needed, `register` | Folder layout follows its documentation; not run |
| Jan, GPT4All | C into its model folder, `register` | Not run |
| KoboldCpp, text-generation-webui | C; text-generation-webui's downloader with A | Not run |

### Chat front ends and libraries, through the API

| Program | Setting | State |
|---|---|---|
| `openai` (Python) | `base_url="http://127.0.0.1:8080/v1"` | Tested: chat, streaming, transcription |
| `ollama` (Python) | `Client(host="http://127.0.0.1:8080")` | Tested: list, show, chat, streaming |
| LangChain | `ChatOpenAI` or `ChatOllama` with that address | Tested |
| LlamaIndex | its `Ollama` class with that address | Tested |
| Open WebUI | `OLLAMA_BASE_URL=http://HOST:8080`. Microphone: `AUDIO_STT_ENGINE=openai`, `AUDIO_STT_OPENAI_API_BASE_URL=http://HOST:PORT/v1` with a Whisper model in a second `serve` | Not run |
| Continue, Cline, Aider, LibreChat, AnythingLLM, SillyTavern, n8n, Dify | "OpenAI-compatible" or "Ollama" with that address | Not run. Agents that need tool calls do not work: the server refuses `tools` and says so |

### Interfaces for your own program

| | |
|---|---|
| C library | [C_ABI.md](C_ABI.md), `crates/ws-ffi` |
| Python | `integrations/python`: read tensors, or feed a transformers model |
| llama.cpp, inside its own loader | `integrations/llama.cpp` |
| Rust | `ws-provider::WeightProvider` |

## The API of `weightswarm serve`

| As OpenAI | As Ollama |
|---|---|
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings` | `POST /api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings` |
| `POST /v1/audio/transcriptions`, `/v1/audio/translations` (Whisper models; WAV, MP3, FLAC, Ogg Vorbis, M4A; not Opus or WebM) | |
| `GET /v1/models` | `GET /api/tags`, `/api/ps`, `/api/version`; `POST /api/show` |

Not offered: tool calls, JSON schemas (plain JSON mode works), pulling or deleting models through the API.

A program with Ollama's address built in: `weightswarm serve MODEL --addr 127.0.0.1:11434`, with Ollama stopped.

## Things that can go wrong

- **Set `HF_ENDPOINT` for the program, not for the node.** If it is set for the whole system the node notices its own address and asks the real site.
- **`--insecure` with Ollama** means "without TLS". The connection stays inside your machine.
- **The gateway answers only to this machine's own names** and has no login. Do not bind it to a public address.
- **Gated models:** start the node with `HF_TOKEN`. A program's own token is not passed on.
- **`use --in ollama`** moves the only copy into Ollama's folder. `ollama rm` then removes it for WeightSwarm too, and `weightswarm status` shows it as away. `--keep-copy` keeps both.

## Trying it all

```sh
python3 scripts/integrations_lab.py target/release/weightswarm --more --speech
```

runs every tested row above whose program is installed, each in a folder of its own.

## What comes next

| Step | Why in this order |
|---|---|
| 1. vLLM and SGLang on a machine with a GPU | The largest group of heavy downloads |
| 2. Tool calls in `serve` | Agents and coding assistants need them |
| 3. Open WebUI, LM Studio and Jan by hand on a desktop | Nothing new to build, only to check |
| 4. mlx-lm on a Mac | The same |
| 5. Pull requests to projects that want to name WeightSwarm as a source | After the network has nodes; asking earlier wastes their time |
