# Testing WeightSwarm: a guide for every kind of tester

You do not need to read any other document to take part. Pick the section that matches your machine; every section ends with
what to send back. **Nothing is uploaded by WeightSwarm.** You run one command, it writes one archive, you look inside it, and you
send it yourself.

What the test answers, in one line: *for the same model on your machine, how do other engines run on their own, how do they run
when WeightSwarm supplies the weights, how does WeightSwarm's own engine run, and what does full optimisation add?*

## 0. What you need

1. **The `weightswarm` binary.** Build it (Rust 1.89 or newer, no GPU SDK needed to build):
   ```
   git clone https://github.com/RebornBeat/WeightSwarm && cd WeightSwarm
   cargo build --release -p ws-cli          # about 5-10 minutes on a laptop; the binary is target/release/weightswarm
   ```
2. **A model file.** For a first run use a small one so the test finishes in minutes (any GGUF works; Gemma-3-270M-it Q8_0,
   Qwen2.5-0.5B-Instruct Q8_0 or Llama-3.2-1B-Instruct Q8_0 are good). Larger models are welcome once the small one passes. Check the
   download against the SHA-256 shown on the model's page.
3. **Optionally, other engines.** Whatever you already have is used; nothing is installed for you:

   | Engine | What makes it appear in the test |
   |---|---|
   | llama.cpp | `llama-server` on your `PATH` (any build: CPU, CUDA, ROCm, Metal, Vulkan) |
   | vLLM | `vllm` on your `PATH`; needs `--hf-dir` (a Hugging Face style model directory) |
   | SGLang, MLX-LM, ExLlamaV2/TabbyAPI | the Python module importable by `python3` (`sglang`, `mlx_lm`, `exllamav2`); needs `--hf-dir` |
   | TGI / TensorRT-LLM | `text-generation-launcher` / `trtllm-serve` on your `PATH`; needs `--hf-dir` |
   | anything else | write one JSON object (see `weightswarm matrix --help`, `--engine-file`) |

   `weightswarm matrix --list-engines` shows what it found on your machine and why anything is missing. Engines other than
   llama.cpp and WeightSwarm's own have never been run by the project, so a failure there is useful news, not your mistake.

## 1. The one command

```
scripts/tester.sh --gguf /path/to/model.gguf
# add --hf-dir /path/to/model_dir to include vLLM / SGLang / MLX-LM / TGI / TensorRT-LLM / ExLlamaV2
# add --ablation for one extra arm per single WeightSwarm optimisation
# add --reps 10 for tighter intervals (the default 5 is the minimum for useful ones)
```

It runs every arm that can run on your machine, five times each, each time in a fresh process, in an interleaved random order
(so thermal drift and background noise hit every arm alike), then writes `weightswarm-test-<time>/weightswarm-test-<time>.tar.gz`.

**The arms**

| Arm | What it is |
|---|---|
| `llama.cpp/standalone` (and the same for every other engine) | the engine reading your file directly: the baseline everything is judged against |
| `<engine>/ws-export` | WeightSwarm verifies and writes out the model, then the engine loads that file. The write is timed separately (`cold_start_total_s`) |
| `<engine>/ws-mount` | WeightSwarm exposes the model as a read-only FUSE directory and the unmodified engine loads from it, bytes verified as they are read. Needs FUSE (Linux `/dev/fuse`; on macOS install macFUSE or pass `--no-mount`) |
| `<engine>/ws-optimized` | the engine plus the acceleration WeightSwarm's planner picked for your machine (for llama.cpp: n-gram speculation) |
| `weightswarm/baseline` | WeightSwarm's own engine with every optimisation off |
| `weightswarm/default` | what a user gets by default |
| `weightswarm/planned` | the planner's choice for this machine and workload |
| `weightswarm/abl-*` | with `--ablation`: one optimisation at a time on top of the baseline |

**The workloads** are decode (tokens/s, time to first token, inter-token latency p50/p95/p99), prefill (prompt tokens/s; every
prompt starts with a unique number so no prompt cache can answer it), prefix reuse (second request with the same long prompt),
concurrency (aggregate tokens/s and tail latency), and cold start (time from "I want this model" to the first token, with
peak memory and CPU time). Greedy output is compared with the baseline, and output that changes between repetitions of the same arm
is flagged.

**Reading the report** (`REPORT.md` in the archive): every comparison is a speed-up factor with a 95% interval; above 1 is better
whether the metric is a throughput or a latency; a difference under 0.5% is never called a win. "no significant difference" is a
result, not a failure. Output text that differs between *different engines* is normal (different numerics); text that differs
between runs of the *same* arm is a bug worth reporting.

## 2. Pick your section

### 2.1 CPU-only laptop or desktop (Review §21.1)
Run the command in section 1 with a 0.3-1B Q8_0 or Q4 model. Close other programs; plug the laptop in; leave it alone while it runs.
Please add `--drop-caches` **only** if you run it as root (it makes every start read the model from disk, which is the honest
cold-start number; without it the report says the file cache was warm). Send the archive. The most useful extra: run once with the
laptop on battery and say so in your message.

### 2.2 Integrated GPU or shared-memory machines (§21.2)
Same command. If `vulkaninfo --summary` lists your iGPU, also run `weightswarm --gpu --gpu-backend wgpu doctor`; the hardware report
inside the archive records the result. Send both.

### 2.3 NVIDIA GPU, mid-range or high-end (§21.3, §21.4)
1. Have a CUDA build of llama.cpp (`llama-server` on `PATH`) and, if you can, vLLM with an HF-format copy of the same model.
2. `scripts/tester.sh --gguf model.gguf --hf-dir model_dir --reps 5`. The hardware report runs `weightswarm --gpu --gpu-backend cuda doctor`
   (compiles the kernels with NVRTC and self-tests them) and the GPU test suites when you run from the source tree.
3. If `doctor` prints a driver or NVRTC error, **that is the most valuable thing you can send**: it means the native CUDA path needs
   a fix. Everything GPU in WeightSwarm is unit-tested through a CPU shim only; no CUDA hardware has run it yet.
   From source, `python3 scripts/verify_tokenizers.py` and the `verify_*.py` scripts repeat the comparisons with llama.cpp's vocabularies and with transformers.
4. The device-resident path (all layers, KV cache and activations on the GPU) is a separate, opt-in test: run
   `weightswarm --gpu --gpu-backend cuda --gpu-resident run <model> --prompt "..." --max-new 64` and compare the printed text and tok/s with the
   same command without `--gpu-resident` (the text should be identical or differ only in a late token from float rounding). A refusal that
   names a feature (biases, MoE, LayerNorm...) is expected for models outside its scope; an NVRTC compile log or a launch error is the
   valuable result. Dense gated-FFN Llama/Qwen/Gemma-style models are the ones it accepts.
5. Optional and separate (each default-off): `WEIGHTSWARM_GPU_GRAPHS=1`, `WEIGHTSWARM_GDS=1` (cuFile direct reads). Run the matrix twice,
   with and without, and send both archives.

### 2.4 AMD GPU (ROCm)
As 2.3 with a ROCm llama.cpp / vLLM, and `--gpu-backend rocm` in the hardware report (and `--gpu-backend rocm --gpu-resident` for step 4). Same advice: a driver or hipRTC error is the result.

### 2.5 Apple Silicon (§21.6)
`scripts/tester.sh --gguf model.gguf --no-mount` (macFUSE is not assumed). llama.cpp with Metal and MLX-LM appear automatically when
installed (`--hf-dir` for MLX). WeightSwarm's own engine is CPU-only there; Metal goes through wgpu (also `--gpu-resident`, whole layers on the device) and is untested on real Apple
hardware, so please also send `weightswarm --gpu --gpu-backend wgpu doctor` output (the hardware report includes it).

### 2.6 Multi-GPU workstations and servers (§21.5)
As 2.3 on the full machine, then once more restricting engines to one GPU so single- and multi-GPU can be compared (use each engine's
own device selection, e.g. `CUDA_VISIBLE_DEVICES=0`). State the topology (`nvidia-smi topo -m`) in your message.

### 2.7 A household or office LAN (§21.7)
Two or more machines on one network. On machine A (holds the model): `weightswarm import model.gguf --name m`, then
`weightswarm node --lan`. On machine B: `weightswarm pull <root-hex> --lan` (the root is printed by `import`/`show`), then run
`scripts/tester.sh --gguf` against nothing: use `weightswarm run` or `serve` on B from the pulled store, and time
"pull to first token" with the clock. Run it once with A online and once with A stopped after the pull. Send the pull log and the
times; add the output of `weightswarm doctor` from both.

If both machines serve the same model, also try sharing context (`serve --kv-cache 1GB --kv-group <A's LAN address>:7450 --kv-peer <B's>:7450
--kv-group-key group.key`, the same key file on both). Send a prompt of a few thousand tokens to A, wait three seconds, send it to B, and
note both times. This has only been tried between two processes on one machine.

### 2.8 Swarm operators and WAN participants (§2 modes C, D, H)
Follow [`OPERATOR_GUIDE.md`](OPERATOR_GUIDE.md) to run a node and publish a model. For the test: from a clean store, `pull` a published model
(first with `--plan` to see what it would fetch), record time to first token (`weightswarm run` after the pull), then repeat with
the store warm. Send the node log (`-v`), the Prometheus metrics (`--metrics-addr`) from before and after, and your region/ISP type
(no addresses; they are removed anyway).

To test routers and several links on one Linux machine (needs root, iproute2, nft), and a swarm with hostile peers:

    cargo build --release -p ws-net --example lab && sudo python3 scripts/net_lab.py
    cargo run --release -p ws-swarm --example swarm_lab -- --nodes 300 --hostile 20

To test sources: the first needs a model folder from Hugging Face, the second `pip install libtorrent`; both use this machine only.

    cargo build --release -p ws-cli
    python3 scripts/sources_lab.py target/release/weightswarm /path/to/model_dir
    python3 scripts/bt_interop.py target/release/weightswarm

**What we need most from you:** Pirate Face with real BitTorrent peers, which our machine cannot reach. Run `weightswarm --home /tmp/t source import pf:HuggingFaceTB/SmolLM2-135M-Instruct --bt-dht` and send the lines
"from peers" and "from web". Then two people on different networks: one runs `node`, the other `pull hf:org/name --seed ...`; send the line starting with "from".

Options for real networks: `--max-paths N` (1 turns multipath off) and `--also-at ADDRESS` for a forwarded port.

**Other programs:** `python3 scripts/integrations_lab.py target/release/weightswarm --more --speech` tries every installed one through the gateway. The "Not run" rows of [INTEGRATIONS.md](INTEGRATIONS.md) are the ones we
want to hear about; there is an issue form for them.

### 2.9 You already have a large local model library (§21.8)
This is the case WeightSwarm most wants to be right about: **no duplicate copy, nothing re-downloaded, your files left alone.**
1. `weightswarm register --scan --dry-run` lists what it finds in other programs; `weightswarm register /path/to/your/model.gguf` takes one file (`weightswarm status` shows the store did not grow).
2. `scripts/tester.sh --gguf /path/to/your/model.gguf`.
3. Tell us how many models you have, their total size, and what `weightswarm status` says about shared chunks between fine-tunes.

### 2.10 Engine and runtime developers
* Unmodified engines: `weightswarm mount <ref> /some/dir` and point the engine at `/some/dir/<file>`.
* C programs: `include/weightswarm.h` and [`C_ABI.md`](C_ABI.md) (ranged, verified reads straight from the store or swarm).
* Python: `integrations/python/weightswarm.py` (ctypes over the same ABI; see its docstring).
* transformers, vLLM, SGLang: `integrations/python/weightswarm_loader.py`. Only transformers was run by the project; the vLLM (0.35) and SGLang (1.0.1)
  hooks were written from their sources and tested against stand-ins, so a stack trace from a real install is a useful report.
Run the matrix with `--engine-file` to add your engine, and send the JSON you wrote with your results.

## 3. What to send, what is in it

The archive contains: `REPORT.md` (the tables), `results.json` (every sample), `matrix-console.txt`, `hardware-report.txt`, and the tail
(last 400 lines) of every engine log. Before it is packed, tokens (Hugging Face, OpenAI-style, GitHub, AWS, Slack, GitLab), bearer
headers, your user name, home directory, host name and IPv4 addresses (other than 127.x) are replaced. **Open it and look anyway**; if
you spot something that should have been removed, tell us and do not send it. You can run the same redaction on any other file with
`weightswarm redact FILE`.

Send it with: your model name and quantisation, anything you changed (flags, power mode, background load), and what you expected.

## 4. If something fails

| Symptom | Meaning | What to do |
|---|---|---|
| `skipped <arm>: not installed: ...` | that engine is not on this machine | nothing; the other arms still run |
| `failed: engine exited before it was ready` | the engine's command line does not suit your install or version | send the archive: the engine log tail shows why; the preset is meant to be adjusted via `--engine-file` |
| `mount did not come up` | no FUSE | use `--no-mount`; or install FUSE (`/dev/fuse`, `fusermount`) |
| `export failed` | disk full or path not writable | free space (the export is a full copy, removed after each run) |
| a driver or NVRTC / hipRTC message in the hardware report | the GPU path needs a fix | send the report; this is the point of the exercise |
| all arms slower than expected | power saving, thermal limits, a busy machine | rerun on mains power with nothing else running and say so |
