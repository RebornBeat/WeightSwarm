/* WeightSwarm C ABI. All functions are thread-safe unless noted.
 * Every pointer returned by a *_open/_start function must be released with
 * the matching *_free function. Strings passed in are NUL-terminated UTF-8.
 * On failure functions return a non-zero ws_status (or NULL) and the reason
 * is available from ws_last_error() on the same thread. */
#ifndef WEIGHTSWARM_H
#define WEIGHTSWARM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum ws_status {
    WS_OK = 0,
    WS_INVALID_ARGUMENT = 1,
    WS_NOT_FOUND = 2,
    WS_UNAVAILABLE = 3,   /* no source could supply a verified copy */
    WS_INTEGRITY = 4,
    WS_DEADLINE = 5,
    WS_CANCELLED = 6,
    WS_IO = 7,
    WS_OUT_OF_RANGE = 8,
    WS_INTERNAL = 9
} ws_status;

typedef enum ws_lane {
    WS_LANE_INFERENCE = 0,
    WS_LANE_PREFETCH = 1,
    WS_LANE_BACKGROUND = 2,
    WS_LANE_SEEDING = 3
} ws_lane;

typedef enum ws_residency_state {
    WS_RES_MISSING = 0,
    WS_RES_FETCHING = 1,
    WS_RES_LOCAL = 2,
    WS_RES_RESIDENT = 3
} ws_residency_state;

typedef struct ws_store ws_store;
typedef struct ws_provider ws_provider;
typedef struct ws_prefetch ws_prefetch;
typedef struct ws_session ws_session;

typedef struct ws_tensor_info {
    uint64_t file_offset;   /* offset inside its file */
    uint64_t byte_len;
    uint32_t file_index;
    uint32_t n_dims;        /* number of valid entries in shape */
    uint64_t shape[8];
    char dtype[32];         /* NUL-terminated, e.g. "F16", "Q4_K" */
} ws_tensor_info;

typedef struct ws_residency {
    ws_residency_state state;
    uint64_t total_chunks;
    uint64_t in_ram;
    uint64_t on_local_disk;
    uint64_t in_flight;
} ws_residency;

/* Thread-local description of the last failure ("" if none). Valid until the
 * next WeightSwarm call on this thread. */
const char *ws_last_error(void);

/* Opens (creating if needed) a store. NULL home selects the default location. */
ws_store *ws_store_open(const char *home);
void ws_store_free(ws_store *s);

/* Opens a provider for a stored manifest. `reference` is a root-id prefix,
 * "name" or "name@revision". ram_budget_bytes = 0 selects 512 MiB. */
ws_provider *ws_provider_open(const ws_store *s, const char *reference, uint64_t ram_budget_bytes);
void ws_provider_free(ws_provider *p);

uint64_t ws_tensor_count(const ws_provider *p);
/* Name of tensor `index` copied into buf (NUL-terminated, truncated to cap). */
ws_status ws_tensor_name(const ws_provider *p, uint64_t index, char *buf, size_t cap);
ws_status ws_tensor_info_get(const ws_provider *p, const char *name, ws_tensor_info *out);

/* Reads the tensor into dst, which must be exactly the tensor's byte_len
 * (e.g. a pinned staging buffer). deadline_ms = 0 means no deadline. The data
 * is hash-verified before it is written. */
ws_status ws_tensor_read(const ws_provider *p, const char *name, void *dst, size_t dst_len,
                         ws_lane lane, uint64_t deadline_ms);

/* Reads an arbitrary byte range of a manifest file. */
ws_status ws_range_read(const ws_provider *p, const char *file, uint64_t offset, uint64_t len,
                        void *dst, size_t dst_len, ws_lane lane, uint64_t deadline_ms);

/* Size in bytes of a manifest file (what ws_range_read addresses). */
ws_status ws_file_size_get(const ws_provider *p, const char *file, uint64_t *out);

ws_status ws_tensor_residency(const ws_provider *p, const char *name, ws_residency *out);

/* Starts background fetching of the named tensors, in order. */
ws_prefetch *ws_prefetch_start(const ws_provider *p, const char *const *names, size_t n, ws_lane lane);
/* Progress counters; any out pointer may be NULL. Returns 1 when finished. */
int ws_prefetch_progress(const ws_prefetch *h, uint64_t *requested, uint64_t *completed, uint64_t *failed);
void ws_prefetch_cancel(ws_prefetch *h);
void ws_prefetch_free(ws_prefetch *h);  /* does not cancel */

/* JSON document of provider statistics; free with ws_string_free. */
char *ws_provider_stats_json(const ws_provider *p);
/* JSON description of the model: name, revision, license, architecture, files (path, size). */
char *ws_manifest_json(const ws_provider *p);
void ws_string_free(char *s);

/* ---- sessions: what an engine is running, and what it tells us while it runs ---- */

/* How this machine should run a stored model, chosen among its stored variants: JSON as printed by `weightswarm plan
 * --json`. `profile` is interactive, max_speed, throughput, quality_first, memory_constrained or balanced (NULL:
 * interactive); context 0 means 4096. Free with ws_string_free. */
char *ws_recommend_config_json(const ws_store *s, const char *reference, const char *profile, uint32_t context);

/* A session holds one model, which can be replaced. All session calls may be made from any thread. */
ws_session *ws_session_begin(const ws_store *s, const char *reference, uint64_t ram_budget_bytes);
void ws_session_end(ws_session *h);

/* The model the session holds now, as a provider handle of your own (free with ws_provider_free). A handle keeps
 * reading the model it was made for, also after a swap or the end of the session. */
ws_provider *ws_session_provider(const ws_session *h);

/* Replaces the session's model. With warm != 0 the next model is read first (blocking this call only) while the
 * current one stays in place; if that fails, nothing changes. */
ws_status ws_session_swap(const ws_session *h, const char *reference, int warm);

/* The draft model that belongs to this session; NULL detaches it. */
ws_status ws_session_attach_speculator(const ws_session *h, const char *reference);
ws_provider *ws_session_speculator(const ws_session *h);

/* Router feedback for mixture-of-experts models whose experts are separate tensors. Call ws_route_begin before a pass
 * (tokens may be NULL), then ws_route_stats once per layer with tokens x per_token expert numbers. The read_ahead most
 * likely experts of the next layer start loading at background priority. WS_INVALID_ARGUMENT if the model has none. */
void ws_route_begin(const ws_session *h, const uint32_t *tokens, size_t n);
ws_status ws_route_stats(const ws_session *h, uint32_t layer, const uint32_t *experts, size_t tokens,
                         size_t per_token, size_t read_ahead);

/* JSON: the model, the speculator, and what the routes have taught. Free with ws_string_free. */
char *ws_session_json(const ws_session *h);

#ifdef __cplusplus
}
#endif
#endif
