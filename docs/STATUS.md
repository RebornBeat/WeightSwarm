# Where WeightSwarm stands (2026-12-25)

**Ready for testers. Not ready for a public announcement:** the steps that need the owner's account, servers and other people's machines are in [LAUNCH.md](LAUNCH.md). [CHECKLIST.md](../CHECKLIST.md) has the detail (G43 to G55 are the
newest).

## Works, with the evidence

| | Evidence |
|---|---|
| Under other programs | Ollama, llama.cpp, transformers, sentence-transformers, faster-whisper and diffusers got models through a node, unchanged; the OpenAI, Ollama, LangChain and LlamaIndex clients talked to the server ([INTEGRATIONS.md](INTEGRATIONS.md)) |
| Files that stay with their owner | Offered while there and unchanged, withdrawn when gone, a private version when changed; compared with others' versions |
| Sources, sync, rescue | The network keeps the full copy; a place outside is read once, and then only for what no node has. A model from the real Pirate Face: the second user got all of it from the network ([SOURCES.md](SOURCES.md)) |
| FP8 and NVFP4 | Four published checkpoints (Qwen3-0.6B) agree with transformers to 0.00001, in half the memory FP8 took before |
| GLM-5.4 and GLM-5 | 24 of 24 comparisons with the reference on tiny models; real GLM-5.4 weights answered one prompt sensibly ([GLM-5.4.md](GLM-5.4.md)) |
| Sixteen more families | 24 of 24 set-ups agree on tiny models; none run with real weights |
| QUIC over several paths, hole punching | In network namespaces: 24 MB/s against 10.7 over one path; two homes behind ordinary routers connect |
| Swarm with hostile peers | 80 of 80 downloads among 400 nodes, 140 hostile, on one machine |
| Tests | 881 pass, 0 fail, 4 skipped (Linux, with a software Vulkan device) |

## Never tried

- **A swarm across the internet.** Everything ran on one machine.
- **Any graphics card.** The GPU code passes its tests on a software Vulkan device and a CPU emulation of the CUDA and HIP kernels.
- **Windows and macOS.** The Windows program was compiled and linked here, and the macOS one type-checked; both needed repairs that are done now. Nobody has started either. The CI jobs, the PowerShell installer, the container
  image and the Homebrew formula have never run.
- **Pirate Face with real BitTorrent peers.** This machine cannot reach any; files came from the site's web address.
- vLLM, SGLang, LM Studio, Jan, Open WebUI and the other "Not run" rows in [INTEGRATIONS.md](INTEGRATIONS.md).
- A model above about 1 GB through the network.
- Real weights of Muse Glimmer, Mistral and Gemma 2.

## Not built

- Tool calls in the server. Agents need them.
- Pictures for Gemma 3, Qwen-VL and Glimmer; Zamba; training of drafters; EAGLE-2 and 3; MTP drafting in the server.
- GPU paths for latent attention, experts, BitNet and hybrid layers.
- `quantize` reading FP8 and NVFP4 files.
- Bit planes (lever 81): decided against, as the quantized refinement that exists holds the same values in the same space.

## Worth a second look

1. **Three nodes are believed** about a model whose page is gone. One person can run three. A project key that signs statements is the better way ([LAUNCH.md](LAUNCH.md)).
2. **Defaults.** 20 GB for others and torrents are on. The program, the installers and the README say so, and still some people will be surprised. Expect the question.
3. **Speed.** The own engine decodes at 0.86× of llama.cpp in the one measured comparison ([BENCHMARKS.md](BENCHMARKS.md)).
4. **Breadth against depth.** Some forty families, few real-weight runs.
5. **"Implemented" did not always mean used.** Hole punching was ticked although nothing sent its messages. `check_trace.py` finds modules without a caller, not messages or options.
6. **Dependencies.** `librqbit` is new, with one changed copy in `vendor/`. `noq` is younger than quinn. The GLM-5.4 reference is an unmerged pull request.
