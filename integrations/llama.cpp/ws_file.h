/* A pread()-shaped reader over a WeightSwarm store, for engines that load a model through a file abstraction (llama.cpp's
 * llama_file, ggml's gguf reader, mmap replacements). Every byte returned is hash-verified against the manifest, and bytes
 * that are not local yet are fetched from the swarm on demand. Link with -lweightswarm (cargo build --release -p ws-ffi).
 *
 *   ws_file *f = ws_file_open(NULL, "mymodel", "model.gguf");
 *   uint8_t magic[4]; ws_file_pread(f, magic, 4, 0);            // "GGUF"
 *   ws_file_pread(f, buf, n, tensor_data_offset + t->offset);   // exactly what llama_file::read_raw needs
 *
 * Patching llama.cpp: replace the fopen/fread/fseek in `llama_file::impl` (src/llama-mmap.cpp) with ws_file_open/ws_file_pread
 * (see integrations/llama.cpp/README.md). Without patching, `weightswarm mount` gives the same verified bytes to an unmodified llama.cpp. */
#ifndef WS_FILE_H
#define WS_FILE_H
#include <stddef.h>
#include <stdint.h>
#include "weightswarm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ws_file ws_file;

/* home NULL = default store. reference as for ws_provider_open. file = the manifest file name inside the model (e.g. "model.gguf").
 * Returns NULL on failure; ws_last_error() says why. */
ws_file *ws_file_open(const char *home, const char *reference, const char *file);
void ws_file_close(ws_file *f);

/* Reads exactly len bytes at offset into dst. Returns 0 on success, or a ws_status (never a short read). */
int ws_file_pread(const ws_file *f, void *dst, size_t len, uint64_t offset);

/* Total size of the file in bytes (0 if unknown). */
uint64_t ws_file_size(const ws_file *f);

#ifdef __cplusplus
}
#endif
#endif
