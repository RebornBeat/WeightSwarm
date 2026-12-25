# WeightSwarm operator guide

For people running nodes and servers. User-facing commands are in `USER_GUIDE.md`.

## Store

`--home` (or `WEIGHTSWARM_HOME`) is the store directory: content-addressed objects, manifests, the pin list
and the node identity. Objects are written crash-safely (temp file, fsync, rename) and re-verified on read.
Imported files are *linked*, not copied, unless `--copy`; a linked file that changes on disk is detected by
hash and treated as missing, never served. `weightswarm status` summarizes; `gc [--budget N]` reclaims
orphans and evicts unpinned objects over the budget; `pin`/`unpin` protect models from eviction.

## Running a node

    weightswarm node --listen 0.0.0.0:7447 --seed <node-id>@host:7447 --upload-limit 20MB --lan

- UDP/QUIC. Open the listen port; one node id per `--home` (the identity key lives there — back it up or
  the node id changes).
- `--seed` bootstraps the DHT; repeatable. Without it the node asks those in `settings --seed`, else those the program comes with (`crates/ws-cli/seeds.txt`, empty until the first release); `--seed none` asks nobody. `--lan` also finds peers on the local network.
- `--upload-limit` caps what this node serves per second; the reciprocity ledger decides who is served first.
- `--trust <hex public key>` (repeatable): only erasure plans signed by these keys are accepted. Without any,
  plans from anyone are accepted — suitable for private swarms only.
- Every chunk received is hash-verified before it is stored or forwarded; a peer that serves bad data is
  penalized, never believed.
- Every request handler is rate-limited per peer (a token bucket: 500 tokens/s, burst 1000; pings cost 1,
  chunk reads, announcements and lookups 1, document reads and challenges 5). A peer over its limit gets `Busy` with a retry hint; other
  peers are unaffected. The node remembers the peers it has seen in `<home>/routing.bin` and re-pings them
  on restart, so it can rejoin without its seeds (a missing or damaged file is ignored).
- `--metrics-addr 127.0.0.1:9477` serves Prometheus text at `GET /metrics` (routing-table size, provider records,
  ledger peers, store objects/bytes, fragment bytes, requests handled and rate-limited, plus fetch-path series:
  lookup latency, fetch latency, bytes received, hedged and wasted requests, integrity failures, erasure
  reconstruction time, and the process's page faults and resident memory). It answers nothing else,
  reads at most 4 KiB of request, and times out slow clients. It is off unless you pass the flag; bind it to
  localhost or a private interface.
- Upkeep: every `--upkeep-minutes` (default 10; 0 turns it off) the node audits part of the objects it knows, rebuilds lost fragments up to
  `--repair-margin` percent beyond what decoding needs, asks holders to prove what they announced, and copies what is in demand.
- **Keeping models complete** ([SOURCES.md](SOURCES.md)). Every `--rescue-minutes` (default 60) the node checks part of its store, repairs what is damaged or missing (from other nodes; from the model's place of
  origin only what no node has), and holds models the network has too few copies of, in at most `--rescue 20GB` (the default; 0 holds nothing), leaving `--rescue-keep-free 20GB` of the disk free and aiming at `--rescue-copies 3`.
  Held models are listed in `<home>/holds.json`. `weightswarm rescue --budget 100GB --seed <peer> --dry-run` shows how the network's models stand and what this machine would take.
- **Torrents are on by default.** Models that are in a Pirate Face torrent are given to its peers, and what the network does not need of `--rescue` goes to files that site asks for. **Peers and trackers see this
  machine's address**, and the node says so when it starts. `settings --torrents off` turns it off for good, `--no-bt` for one run, `--bt-upload-limit 2MB` slows it.
- `settings --hold SIZE` changes the 20 GB for good. Settings are in `<home>/settings.json`; a flag wins over them.
- **Registered files** (`register`) are looked at every `--heartbeat-minutes` (default 5). `<home>/heartbeat.json` has the last result of each.
- **Gateway** (`--gateway 127.0.0.1:7448`): other programs ask this node as if it were Hugging Face or an Ollama registry ([INTEGRATIONS.md](INTEGRATIONS.md)). It brings in whatever they ask for, has no login and refuses web
  pages and public host names. Keep it on this machine or a network you trust.
- Statements about where models come from are kept for others in `<home>/shelf`, at most 50,000 keys. `<home>/sources.json` lists the keys this node believes and extra servers it may read from.
- `--share-measurements` (off by default) sends, every six hours, this machine's median decode speed and time to first token per stored model
  with the kind of hardware, and how often each expert of its mixture models was used. Prompts, texts, file names and addresses are
  never part of it. An aggregating node sees one vote per node under a pseudonym and publishes only medians of at least five.
- `weightswarm invite create|check` makes and checks invitations; `node --credential FILE` presents one.
- While an inference runs on the same store, the node slows its uploads.
- `node` and `serve` shut down cleanly on SIGINT **and SIGTERM** (what systemd, Docker and Kubernetes send): the
  ledger and routing table are flushed, and `serve` stops accepting and lets in-flight requests finish.
- `packaging/weightswarm-node.service` and `weightswarm-serve.service` are hardened systemd units.

### A seed node

New installations need a node they can ask first. Such a node needs a public address with UDP 7447 open, an address that does not change (a DNS name is best) and little else: 1 GB of memory and a small disk are enough with
`--rescue 0`.

    weightswarm --home /var/lib/weightswarm node --listen 0.0.0.0:7447 --rescue 0 --no-bt --metrics-addr 127.0.0.1:9477

Its first line is `listening <node-id>@<address>`. What others need is `<node-id>@seed1.example.org:7447`. **Back up `node.key`** in the home folder: with another key the node is another node, and the line that everybody has
no longer works. Three seeds with different providers are a sensible minimum. The project's own go into `crates/ws-cli/seeds.txt` before a release is built.

## Publishing and pulling

    weightswarm publish <ref> --seed <peer> --k 4 --n 8 --replication 2 --sign key.json
    weightswarm pull hf:org/name --seed <peer>          # by the name at its place of origin: network first
    weightswarm pull <root-hex> --seed <peer> --trust <pubkey> --threshold 1 [--plan] [--manifest-only]

`publish` refuses a model whose manifest does not name a licence known to allow redistribution, unless you add `--i-have-the-rights`. `--tier a|b|c`
picks the erasure code. Before choosing one, try it: `weightswarm simulate --help`. In its default case (peers online 62 % of the time, 30 % leaving at once halfway), tier B
(any 150 of 225) was readable only 66 % of the time and tier C (100 of 120) never; both need peers that are online about 95 % of the time.
`weightswarm curate select|sign|verify` handles signed lists of what a swarm carries.

`--threshold N` refuses a manifest unless N distinct trusted keys signed it. Generate keys with
`weightswarm keygen`, sign with `sign`.

## Serving inference

    WEIGHTSWARM_API_KEY=... weightswarm serve <ref> --addr 127.0.0.1:8080 --max-concurrent 4 --kv q8_0

Hardening already in the server: a 10 s request read timeout, a 1 MiB body cap, constant-time key comparison,
a slot semaphore (`503` + `Retry-After` when full), a cap of 256 simultaneous connections (excess get `503`
at once), bounded `max_tokens`, graceful shutdown that lets running generations finish. Bind to loopback
and put a TLS-terminating proxy in front for anything beyond the local machine — the server speaks plain HTTP.

More than one thing at once:

| option | effect |
|---|---|
| `--also REF` (repeatable), `--model-memory SIZE` | serve more models; the least valuable is released when memory runs out, the one that usually comes next is loaded ahead (`--no-prewarm`) |
| `--adapter-as NAME=ADAPTER` | serve a LoRA adapter under its own model name |
| `--workflow FILE` | say which model follows which, so that the next one is loaded from the first run on, and which stay loaded (below) |
| `--compact-context` | when a chat outgrows the window, replace its oldest messages by notes instead of refusing it. Costs a few extra generations; what the notes leave out is lost to the model |
| `--cascade SMALL,LARGE` | adds a model `auto`: the small one answers, the large one takes over when the small one is unsure (`--cascade-threshold`, `--cascade-check N`) |
| `--kv-cache SIZE` | reuse finished context between requests that begin alike and have the same `cache_salt` (or `user`) |
| `--kv-cache-disk SIZE` | let that context continue in files, readable by you only, deleted when the server ends |
| `--kv-group IP:PORT --kv-peer IP:PORT --kv-group-key FILE` | fetch finished context from other servers of the same model on a private network. Everyone with the key can read the context of all members' users: only for machines that trust each other. Encrypted; public addresses are refused |
| `--itl-target-ms`, `--ttft-target-ms` | keep running streams at this pace while prompts are processed |
| `--speculative N` | guesses inside the shared batch; other kinds of drafting answer one request at a time |

A workflow file names models as `--also` does:

```json
{"steps": [
  {"model": "router", "keep": true, "seconds": 1, "next": ["coder", {"model": "search", "share": 0.25}]},
  {"model": "coder",  "seconds": 20, "next": ["verifier"]},
  {"model": "search", "seconds": 5,  "next": ["coder"]},
  {"model": "verifier"}
]}
```

`share` is how often that model follows (the rest is divided evenly), `seconds` how long the step usually takes, `keep` that the model is never
unloaded. `serve` prints the loading time it expects with and without preparing. What is really asked for outweighs the file after a while, and
nothing in use is unloaded for a guess.

Clients that set no `cache_salt` share cached context, which can reveal by timing that someone else sent the same beginning.
Give each user their own salt when that matters. LLaVA models accept pictures in messages (body limit then 32 MiB); addresses other than
`data:` URLs are refused, so the server never fetches what a client names. Mamba models and text encoders are served too, the
encoders only on `/v1/embeddings`.

Scrape `GET /metrics/prometheus` (counters: requests, rejected_busy, prompt/reused-prefix/generated tokens; gauge
`weightswarm_requests_in_flight`; histograms `weightswarm_queue_seconds`, `weightswarm_time_to_first_token_seconds`,
`weightswarm_time_per_output_token_seconds`, `weightswarm_request_seconds`; process page faults and resident bytes).
`GET /metrics` returns the same as JSON with p50/p95/p99 estimates. With mmapped weights, a rising
`weightswarm_process_major_page_faults_total` means the model is being read from disk during decoding.
`GET /health` needs no key and is suitable for liveness probes.

## Logging

`-v` / `-vv` set the level (or set `RUST_LOG` for per-module filters). `--log-format json` writes one JSON object per
line for log collectors; `--log-file PATH` appends to a file (created `0600`) instead of standard error. Rotation is not
built in: use `logrotate` with `copytruncate`, or leave logs on stderr under systemd/journald.

## Acceleration

- `--int8-act` (env `WEIGHTSWARM_INT8_ACT`; the default for `run`, `chat` and `serve`) multiplies Q8_0 and Q4_0 weights with activations rounded to int8 using AVX2
  integer dot products. It is faster (measured: decode +8 %, 512-token prefill +34 % on the reference 2-core machine) but
  not bit-identical to the default path: logits move by about 1 % on a trained model, and a long greedy generation can
  diverge at a near-tie. Use `--float-act` when you need results that match the float reference.

- `--gpu` (or `WEIGHTSWARM_GPU=1`) runs matrix products on a GPU through wgpu (Vulkan, Metal, DX12) and prints the device it chose. It exits with an error rather than silently using the CPU when no device exists; `--gpu-software` accepts a CPU-emulated device (testing only, far slower than the CPU kernels), `--gpu-min N` sets the smallest matrix worth offloading. Without `--gpu-resident`, everything except the matrix products stays on the CPU; with it, whole layers of plain gated Llama-style models run on the device, and GPU results match the CPU to rounding error, not bit for bit. Only a software device has been tested; treat speed on real hardware as unmeasured.
- Weights of a model imported by link (the default) are read in place through a verified read-only memory mapping, so they are not copied into RAM and the OS can page them out. `WEIGHTSWARM_NO_MMAP=1` turns this off. Do not truncate or rewrite a model file while a process has it mapped.
- `run`/`serve --lookahead [W,N,G]` adds exact lookahead decoding (an n-gram pool drawn from the prompt and the model's own output; output identical to plain decoding). It helps on repetitive text and cost nothing measurable otherwise on the tested CPU; a Jacobi chain (W > 0) was slower than plain here.

## Sizing

Run `weightswarm doctor`. Resident memory is roughly the model's bytes at the loaded precision plus the
KV cache (`2 · layers · kv_heads · head_dim · ctx · 4 bytes`, a quarter of that with `--kv q8_0`, about a seventh with `--kv q4_0`) plus a few
MiB of scratch. If that exceeds available memory use `--stream-budget` (layer streaming; the weights are
read from the store with read-ahead, which needs the store on fast storage) and, for mixture-of-experts
models, `--expert-budget`. Decode speed is limited by memory bandwidth: expect roughly
`bandwidth / model bytes` tokens per second on a CPU.

## Failure behaviour worth knowing

- **Full disk.** Writes fail with a typed error, leave no temporary files and damage nothing already stored. While serving, a full cache disk never fails a request: the node evicts what it may (unreferenced objects, then unpinned models, least recently used first; pinned models never) and retries once, then serves uncached for 30 s. `weightswarm gc --budget <size>` frees space by hand.
- **Newer store.** A store written by a newer WeightSwarm (`<home>/FORMAT`) is refused and left unmodified; use the newer release or another `--home`.
- **Streaming.** `run --stream-budget N` prints how much layer loading was hidden behind compute; `--stream-trace FILE` saves the timeline.

- A missing or corrupt chunk fails the read with an error naming the object; it is never replaced with zeros.
- Web seeds: if the origin disappears, reads fail until it returns or another source (a peer) serves the
  same chunks — manifests are source-independent.
- A model the engine does not support is refused at load with its `model_type`; nothing partial runs.
