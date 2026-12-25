# Changes

## 0.1.0 (not released yet)

The first public version.

**Network.** Content-addressed store; peer-to-peer transfer over QUIC with hole punching and several paths; erasure coding, repair, hot-spot spreading; local network discovery; invitations; signed curation lists.

**Sources.** Hugging Face, ModelScope and Pirate Face, each compared with its published hashes; one id for equal files; signed statements that outlive the page; every node repairs itself and holds up to 20 GB for others.

**Your own files.** `register` offers files where they lie; a running node looks at them every few minutes; `versions` compares them with what others have.

**Other programs.** A gateway that speaks Hugging Face's and Ollama's protocols; `use --in`; a server with OpenAI's and Ollama's API, transcription included.

**Engine.** About forty model families on the CPU, GGUF, safetensors, FP8 and NVFP4 files; experts and layers streamed from disk or network; CUDA, ROCm and Vulkan kernels that no real card has run yet.

**On by default, with a switch:** holding for others (`settings --hold 0`) and torrents (`settings --torrents off`).
