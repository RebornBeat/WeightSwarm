# WeightSwarm C ABI reference

`crates/ws-ffi` builds a C-callable library (`libws_ffi`) with the header
`crates/ws-ffi/include/weightswarm.h`. It lets an existing runtime (llama.cpp-style loaders, a CUDA
staging path, a Python extension) pull **hash-verified** tensor bytes from a WeightSwarm store without
linking any Rust. The tests compile real C against the header.

## Conventions

* Strings in are NUL-terminated UTF-8. Strings out are copied into caller buffers, or returned as a
  heap string that must be released with `ws_string_free`.
* Every pointer returned by a `*_open` / `*_start` function is owned by the caller and released with
  the matching `*_free`. Passing `NULL` to a `*_free` is a no-op.
* Functions return a `ws_status`; functions returning pointers return `NULL` on failure. The reason is
  available from `ws_last_error()` **on the same thread**, and stays valid until the next WeightSwarm
  call on that thread.
* A panic inside the library never unwinds into C; it is reported as `WS_INTERNAL`.
* All functions are thread-safe. A `ws_provider` may be shared between threads; reads are
  single-flight, so two threads asking for the same chunk cause one fetch.
* Bytes are written to the destination only after they have been verified against the manifest hash.
  A corrupt source can make a read fail (`WS_INTEGRITY` / `WS_UNAVAILABLE`); it cannot make a read
  return wrong bytes.

## Status codes

| Code | Name | Meaning |
|---|---|---|
| 0 | `WS_OK` | success |
| 1 | `WS_INVALID_ARGUMENT` | null pointer, bad UTF-8, wrong buffer length, unknown lane, ambiguous reference |
| 2 | `WS_NOT_FOUND` | no such manifest, tensor or file |
| 3 | `WS_UNAVAILABLE` | no source could supply a verified copy |
| 4 | `WS_INTEGRITY` | a source returned bytes whose hash did not match (they were discarded) |
| 5 | `WS_DEADLINE` | `deadline_ms` elapsed first |
| 6 | `WS_CANCELLED` | the operation was cancelled |
| 7 | `WS_IO` | local I/O failure |
| 8 | `WS_OUT_OF_RANGE` | the byte range lies outside the file |
| 9 | `WS_INTERNAL` | internal error or caught panic |

## Lanes

Every read names a lane. Under contention the provider serves lanes strictly in this order, so a
background download never delays a token that is waiting on a weight:

`WS_LANE_INFERENCE` (0) › `WS_LANE_PREFETCH` (1) › `WS_LANE_BACKGROUND` (2) › `WS_LANE_SEEDING` (3)

## Functions

| Function | Purpose |
|---|---|
| `ws_store_open(home)` / `ws_store_free` | Open (creating if needed) a store. `NULL` selects the default location (`$WEIGHTSWARM_HOME` or the XDG data directory). |
| `ws_provider_open(store, reference, ram_budget)` / `ws_provider_free` | Open a provider for a stored manifest. `reference` is a root-id prefix, `name`, or `name@revision`. `ram_budget` of 0 selects 512 MiB. |
| `ws_tensor_count(p)` | Number of tensors in the manifest. |
| `ws_tensor_name(p, index, buf, cap)` | Copy tensor `index`'s name (NUL-terminated, truncated to `cap`). |
| `ws_tensor_info_get(p, name, &info)` | Offset, byte length, file index, shape (up to 8 dims) and dtype string (`"F16"`, `"Q4_K"`, …). |
| `ws_tensor_read(p, name, dst, dst_len, lane, deadline_ms)` | Read a whole tensor. `dst_len` must equal `byte_len` exactly. `deadline_ms` 0 = none. |
| `ws_range_read(p, file, offset, len, dst, dst_len, lane, deadline_ms)` | Read any byte range of a manifest file. |
| `ws_tensor_residency(p, name, &res)` | `MISSING`, `FETCHING`, `LOCAL` (on disk) or `RESIDENT` (in RAM), with chunk counts. |
| `ws_prefetch_start(p, names, n, lane)` | Start fetching the named tensors in order; returns a handle. |
| `ws_prefetch_progress(h, &requested, &completed, &failed)` | Counters (any pointer may be `NULL`); returns 1 when finished. |
| `ws_prefetch_cancel(h)` / `ws_prefetch_free(h)` | Cancel; release (freeing does **not** cancel). |
| `ws_provider_stats_json(p)` | JSON statistics; release with `ws_string_free`. |

## Example: stream a tensor into a staging buffer

```c
#include "weightswarm.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    ws_store *store = ws_store_open(NULL);
    if (!store) { fprintf(stderr, "store: %s\n", ws_last_error()); return 1; }
    ws_provider *p = ws_provider_open(store, "llama3@f16", 0);
    if (!p) { fprintf(stderr, "provider: %s\n", ws_last_error()); return 1; }

    ws_tensor_info info;
    if (ws_tensor_info_get(p, "model.embed_tokens.weight", &info) != WS_OK) return 1;
    void *staging = malloc(info.byte_len);          /* a pinned buffer in a GPU runtime */

    /* warm the next layer on the prefetch lane while this one is read on the inference lane */
    const char *next[] = {"model.layers.0.self_attn.q_proj.weight"};
    ws_prefetch *pf = ws_prefetch_start(p, next, 1, WS_LANE_PREFETCH);

    ws_status st = ws_tensor_read(p, "model.embed_tokens.weight", staging, info.byte_len,
                                  WS_LANE_INFERENCE, /*deadline_ms=*/5000);
    if (st != WS_OK) fprintf(stderr, "read failed (%d): %s\n", st, ws_last_error());

    ws_prefetch_free(pf); free(staging);
    ws_provider_free(p); ws_store_free(store);
    return st;
}
```

Link against `libws_ffi` (`cargo build --release -p ws-ffi` produces it under `target/release/`).
