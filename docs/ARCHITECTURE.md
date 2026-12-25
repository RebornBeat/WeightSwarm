# WeightSwarm architecture (for contributors)

This is the map for people changing the code. `IMPLEMENTATION.md` lists what exists and how to use
it; `CHECKLIST.md` records what is verified and what is not; `MASTER_PROMPT.md` holds the working
rules. Read those first if you are about to commit.

## The one idea

Model weights are **content-addressed**: a model is a *manifest* (an ordered list of chunk hashes cut
on tensor boundaries, plus tensor metadata), and every byte that reaches an engine is verified against
a hash in that manifest. Where the bytes come from is a detail: your own files, the local store,
other peers, or, for what no peer has, the place a model came from ([SOURCES.md](SOURCES.md)). A source can be slow or hostile; it can never be believed.

```
 tensor request ──► WeightProvider ──► RAM LRU (L2) ──► object store (L3, disk) ──► ObjectSource
 (lane, deadline)   single-flight,        hit?              hit?                     • user's own files (zero-copy link)
                    priority lanes                                                   • HTTPS range source (web seed)
                    hash-verifies every                                              • swarm peers (hedged multi-peer fetch,
                    byte before returning                                              erasure-coded fragments)
```

## Layers (crate by crate)

1. **Foundation** — `ws-core` (ids, chunker, manifests, safetensors/GGUF parsers), `ws-store`
   (crash-safe object store, RAM LRU, sources, GC), `ws-provider` (the verified streaming API),
   `ws-ffi` (C ABI).
2. **Swarm** — `ws-erasure` (Reed–Solomon with self-verifying fragments), `ws-net` (QUIC, node
   identity, DHT), `ws-swarm` (placement, reciprocity, repair, curation, serving).
3. **Compute** — `ws-quant` (block formats, K-quants, SIMD decoders), `ws-runtime` (loader, forward
   pass, KV cache, sampler, tokenizer, batching engine, HTTP server pieces), `ws-spec`
   (speculative decoding), `ws-moe` (expert cache and routing), `ws-kv` (prefix cache).
4. **Control plane** — `ws-infer` (execution planner), `ws-foundry` (levers, blueprints, capsules),
   `ws-workflow` (multi-model residency and scheduling), `ws-telemetry` (statistics, population data).
5. **Front end** — `ws-cli`, the `weightswarm` binary.

Dependencies point downward only; the foundation never learns about inference.

## Invariants that must not break

* **Verify before use.** Sources return unverified bytes; the provider always hashes them. Never add a
  path that skips this "for speed".
* **Frozen formats.** The chunker and manifest encoding are frozen; changing them changes every root id.
* **Canonical dot product.** Every matrix kernel ends in `ws_quant::simd::dot` (32 lanes, fixed
  reduction order), fed by a row decoder. Batched, single, chunked and streamed paths therefore give
  *bit-identical* results, and the AVX2 and portable paths agree (`WEIGHTSWARM_NO_SIMD=1` forces the
  portable one). New decoders use multiply-then-add (never FMA) in the scalar order and ship with a
  bit-identity test against the scalar decoder.
* **Hostile input.** Every parser of untrusted bytes (GGUF, safetensors, tokenizer.json, config.json,
  HTTP, wire messages) has a seeded mutation test asserting no panic.
* **Privacy boundary.** Prompts, activations and KV state stay local. Only weights and population
  statistics that pass k-anonymity cross the network.
* **Honest status.** A claim is "verified" only if a reference comparison was run; otherwise it is
  written down as unverified.

## The inference path

`ws-runtime::loader` reads `config.json` (or GGUF metadata) into a `Config` with an `Arch` of flags
(norm kind, parallel residual, fused QKV layout, sliding windows, MoE, …). A `Scheme` (Hugging Face,
nested, GPT-NeoX, Falcon, GGUF) supplies tensor names; family conventions are applied by
`Scheme::names_for`. Tensors are pulled through the provider, optionally re-quantized on load, and
assembled into a `Model`. `Model::forward` is one function for prompt and decode; `engine` batches
requests so one weight pass serves every active sequence; `kv` stores keys/values (f32 or Q8_0) with
rollback so speculative decoding can reject tokens exactly.

Adding an architecture normally means: a config branch (flags only), a `Names` block if the tensor
names differ, any new forward-pass switch behind an `Arch` flag, a loader test with random tensors, and
a comparison against transformers (`scripts/verify_tiny.py` for a tiny random checkpoint,
`verify_model.py` for a real one, `verify_gguf.py` for GGUF).

## Where to start reading

* `crates/ws-provider/src/lib.rs` — the lane/deadline/single-flight logic.
* `crates/ws-runtime/src/model.rs` — the forward pass.
* `crates/ws-quant/src/simd.rs` and `kquants.rs` — the kernels and decoders.
* `crates/ws-swarm/src/` — placement, reciprocity and repair.
* `crates/ws-foundry/src/levers.rs` — the lever registry and its honest statuses.
