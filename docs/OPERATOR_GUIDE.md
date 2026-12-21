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

Scrape `GET /metrics/prometheus` (counters: requests, rejected_busy, prompt/reused-prefix/generated tokens).
`GET /health` needs no key and is suitable for liveness probes.

## Sizing

Run `weightswarm doctor`. Resident memory is roughly the model's bytes at the loaded precision plus the
KV cache (`2 · layers · kv_heads · head_dim · ctx · 4 bytes`, a quarter of that with `--kv q8_0`) plus a few
MiB of scratch. If that exceeds available memory use `--stream-budget` (layer streaming; the weights are
read from the store with read-ahead, which needs the store on fast storage) and, for mixture-of-experts
models, `--expert-budget`. Decode speed is limited by memory bandwidth: expect roughly
`bandwidth / model bytes` tokens per second on a CPU.

## Failure behaviour worth knowing

- A missing or corrupt chunk fails the read with an error naming the object; it is never replaced with zeros.
- Web seeds: if the origin disappears, reads fail until it returns or another source (a peer) serves the
  same chunks — manifests are source-independent.
- A model the engine does not support is refused at load with its `model_type`; nothing partial runs.
