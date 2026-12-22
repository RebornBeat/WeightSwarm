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
- `--seed` bootstraps the DHT; repeatable. `--lan` also finds peers on the local network.
- `--upload-limit` caps what this node serves per second; the reciprocity ledger decides who is served first.
- `--trust <hex public key>` (repeatable): only erasure plans signed by these keys are accepted. Without any,
  plans from anyone are accepted — suitable for private swarms only.
- Every chunk received is hash-verified before it is stored or forwarded; a peer that serves bad data is
  penalized, never believed.
- Every request handler is rate-limited per peer (a token bucket: 500 tokens/s, burst 1000; pings cost 1,
  chunk reads 1, document reads and challenges 5). A peer over its limit gets `Busy` with a retry hint; other
  peers are unaffected. The node remembers the peers it has seen in `<home>/routing.bin` and re-pings them
  on restart, so it can rejoin without its seeds (a missing or damaged file is ignored).
- `--metrics-addr 127.0.0.1:9477` serves Prometheus text at `GET /metrics` (routing-table size, provider records,
  ledger peers, store objects/bytes, fragment bytes, requests handled and rate-limited, plus fetch-path series:
  lookup latency, fetch latency, bytes received, hedged and wasted requests, integrity failures, erasure
  reconstruction time, and the process's page faults and resident memory). It answers nothing else,
  reads at most 4 KiB of request, and times out slow clients. It is off unless you pass the flag; bind it to
  localhost or a private interface.
- `node` and `serve` shut down cleanly on SIGINT **and SIGTERM** (what systemd, Docker and Kubernetes send): the
  ledger and routing table are flushed, and `serve` stops accepting and lets in-flight requests finish.
- `packaging/weightswarm-node.service` and `weightswarm-serve.service` are hardened systemd units.

## Publishing and pulling

    weightswarm publish <ref> --seed <peer> --k 4 --n 8 --replication 2 --sign key.json
    weightswarm pull <root-hex> --seed <peer> --trust <pubkey> --threshold 1 [--plan] [--manifest-only]

`--threshold N` refuses a manifest unless N distinct trusted keys signed it. Generate keys with
`weightswarm keygen`, sign with `sign`.

## Serving inference

    WEIGHTSWARM_API_KEY=... weightswarm serve <ref> --addr 127.0.0.1:8080 --max-concurrent 4 --kv q8_0

Hardening already in the server: a 10 s request read timeout, a 1 MiB body cap, constant-time key comparison,
a slot semaphore (`503` + `Retry-After` when full), a cap of 256 simultaneous connections (excess get `503`
at once), bounded `max_tokens`, graceful shutdown that lets running generations finish. Bind to loopback
and put a TLS-terminating proxy in front for anything beyond the local machine — the server speaks plain HTTP.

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

- `--int8-act` (env `WEIGHTSWARM_INT8_ACT`) multiplies Q8_0 and Q4_0 weights with activations rounded to int8 using AVX2
  integer dot products. It is faster (measured: decode +8 %, 512-token prefill +34 % on the reference 2-core machine) but
  not bit-identical to the default path: logits move by about 1 % on a trained model, and a long greedy generation can
  diverge from the default's at a near-tie. Leave it off when you need results that match the float reference.

- `--gpu` (or `WEIGHTSWARM_GPU=1`) runs matrix products on a GPU through wgpu (Vulkan, Metal, DX12) and prints the device it chose. It exits with an error rather than silently using the CPU when no device exists; `--gpu-software` accepts a CPU-emulated device (testing only, far slower than the CPU kernels), `--gpu-min N` sets the smallest matrix worth offloading. Everything except the matrix products (attention, KV cache, norms) stays on the CPU, and GPU results match the CPU to rounding error, not bit for bit. Only a software device has been tested; treat speed on real hardware as unmeasured.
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
