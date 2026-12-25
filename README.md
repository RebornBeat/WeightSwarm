# WeightSwarm

**Open model weights from a network of its users, for the programs you already use.**

[![ci](https://github.com/RebornBeat/WeightSwarm/actions/workflows/ci.yml/badge.svg)](https://github.com/RebornBeat/WeightSwarm/actions/workflows/ci.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

WeightSwarm keeps copies of open models on the computers of the people who use them. The first person who asks for a model brings it in from Hugging Face; everybody after that gets it from the others. If the page it came from
disappears, the model does not. Every piece is checked by its hash before use, whoever sent it.

It works underneath Ollama, llama.cpp, transformers, vLLM and other programs without changing them, and has an inference engine of its own.

> **State: alpha.** One machine has tested nearly all of this. No GPU speed has been measured, and no swarm has run across the open internet yet. [What works and what does not](docs/STATUS.md) says it in detail.

## Install

| | |
|---|---|
| Linux, macOS | `curl -fsSL https://raw.githubusercontent.com/RebornBeat/WeightSwarm/main/packaging/install.sh \| sh` |
| Windows (PowerShell) | `irm https://raw.githubusercontent.com/RebornBeat/WeightSwarm/main/packaging/install.ps1 \| iex` |
| From source (Rust 1.89 or newer) | `cargo install --locked --git https://github.com/RebornBeat/WeightSwarm ws-cli` |
| Docker | `docker run -v weightswarm:/data -p 7447:7447/udp ghcr.io/rebornbeat/weightswarm` |

The scripts fetch the newest release and compare it with its published checksum. `weightswarm doctor` then looks at your machine.

## Start

Run a node. It serves what you have and lets other programs ask it for models:

```sh
weightswarm node --gateway 127.0.0.1:7448
```

**With the program you already use:**

```sh
ollama pull 127.0.0.1:7448/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M --insecure   # Ollama

export HF_ENDPOINT=http://127.0.0.1:7448                    # transformers, vLLM, SGLang, llama.cpp -hf, diffusers ...
llama-cli -hf bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M
```

**With the engine inside:**

```sh
weightswarm pull hf:bartowski/SmolLM2-135M-Instruct-GGUF --include '*Q4_K_M*'
weightswarm chat bartowski/SmolLM2-135M-Instruct-GGUF
weightswarm serve bartowski/SmolLM2-135M-Instruct-GGUF      # OpenAI's and Ollama's API on 127.0.0.1:8080
```

**With models you already have.** They stay where they are; nothing is copied:

```sh
weightswarm register --scan --dry-run     # what Ollama, LM Studio, the Hugging Face cache ... have
weightswarm register --scan
```

[All programs and how they connect](docs/INTEGRATIONS.md) · [User guide](docs/USER_GUIDE.md) · [Running a node](docs/OPERATOR_GUIDE.md)

## What a node does without being asked

- **It holds up to 20 GB for others**, models with too few copies, and always leaves 20 GB of the disk free.
- **It takes part in Pirate Face's torrents** for the models it holds. The site's trackers and other peers see your IP address, as with any torrent.
- **Nodes you exchange data with see your IP address too.** They can also see which models you ask for.

```sh
weightswarm settings --hold 0          # hold nothing for others
weightswarm settings --torrents off    # no torrents
```

It never sends prompts, answers, file paths or tokens. It offers only models whose licence allows passing them on; everything else you register stays private.

## How it stays honest

| Question | Answer |
|---|---|
| Is this the real model? | While its page exists, every file is compared with the hashes published there. Afterwards, signed statements from people you trust, or from three different nodes, take their place |
| Can a peer send me something else? | Not once a model's description is known: each piece is named by the hash of its content |
| Are there two copies of one model? | No. The same files have the same id, whoever added them. A changed model is another one, stored as the difference and labelled |
| What if my file changes? | A running node looks at registered files every few minutes. A missing file is no longer offered; a changed one becomes a version of its own and stays private |

More in [SOURCES.md](docs/SOURCES.md).

## Measured

On a machine with two CPU cores and no GPU:

| | |
|---|---|
| A 260 MB model, first user | 260 MB from outside, 49 s |
| The same model, second user | 0 bytes from outside, 11 s |
| 400 nodes in one process, 140 of them hostile, half of the holders gone midway | 80 of 80 downloads complete, no wrong byte accepted |
| The built-in engine against llama.cpp, Gemma 3 270M Q8_0 | 0.86× its decoding speed |

[All measurements](docs/BENCHMARKS.md), with how to repeat them. Results from your machine are the most useful thing you can send: [testing guide](docs/TESTING_GUIDE.md).

## Limits

- The network is new. Until many people run it, most first downloads come from Hugging Face.
- The gateway has no login and is meant for your own machine. Gated models need `HF_TOKEN` in the node's environment.
- The built-in engine is a CPU engine first. Its CUDA, ROCm and Vulkan parts compile and pass tests on software devices, and nobody has run them on a real card. It does not do tool calls.
- Windows and macOS: the code compiles for both, and nobody has run it there yet. `mount` works on Linux only.

## Taking part

[CONTRIBUTING.md](CONTRIBUTING.md) · [Security](SECURITY.md) · [Design](docs/DESIGN.md) · [Every open item](CHECKLIST.md) · [Changes](CHANGELOG.md)

MIT licence. The models are under their own licences.
