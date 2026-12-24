#include "ws_file.h"

#include <stdlib.h>
#include <string.h>

struct ws_file {
    ws_store *store;
    ws_provider *provider;
    char *name;
    uint64_t size;
};

ws_file *ws_file_open(const char *home, const char *reference, const char *file) {
    if (!reference || !file) return NULL;
    ws_file *f = calloc(1, sizeof *f);
    if (!f) return NULL;
    f->store = ws_store_open(home);
    if (!f->store) goto fail;
    f->provider = ws_provider_open(f->store, reference, 0);
    if (!f->provider) goto fail;
    f->name = strdup(file);
    if (!f->name) goto fail;
    if (ws_file_size_get(f->provider, f->name, &f->size) != WS_OK) goto fail;
    return f;
fail:
    ws_file_close(f);
    return NULL;
}

void ws_file_close(ws_file *f) {
    if (!f) return;
    if (f->provider) ws_provider_free(f->provider);
    if (f->store) ws_store_free(f->store);
    free(f->name);
    free(f);
}

int ws_file_pread(const ws_file *f, void *dst, size_t len, uint64_t offset) {
    if (!f || (!dst && len)) return WS_INVALID_ARGUMENT;
    if (len == 0) return WS_OK;
    return (int)ws_range_read(f->provider, f->name, offset, (uint64_t)len, dst, len, WS_LANE_INFERENCE, 0);
}

uint64_t ws_file_size(const ws_file *f) { return f ? f->size : 0; }
