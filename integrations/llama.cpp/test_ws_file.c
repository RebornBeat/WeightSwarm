/* usage: test_ws_file HOME REF FILE EXPECT_SIZE_AT_LEAST : checks GGUF magic, reads across chunk boundaries, rejects a read past the end. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ws_file.h"

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    ws_file *f = ws_file_open(argv[1], argv[2], argv[3]);
    if (!f) { fprintf(stderr, "open: %s\n", ws_last_error()); return 1; }
    uint8_t head[8];
    if (ws_file_pread(f, head, 8, 0) != WS_OK || memcmp(head, "GGUF", 4) != 0) { fprintf(stderr, "bad magic\n"); return 1; }
    uint64_t size = ws_file_size(f);
    if (size < 64) { fprintf(stderr, "size %llu\n", (unsigned long long)size); return 1; }
    uint64_t sum = 0;
    uint8_t *buf = malloc(size);
    for (uint64_t off = 0; off < size; off += 4093) {   /* odd stride: unaligned reads */
        size_t n = size - off < 4093 ? (size_t)(size - off) : 4093;
        if (ws_file_pread(f, buf + off, n, off) != WS_OK) { fprintf(stderr, "read %llu: %s\n", (unsigned long long)off, ws_last_error()); return 1; }
    }
    for (uint64_t i = 0; i < size; i++) sum += buf[i];
    uint8_t b;
    int past = ws_file_pread(f, &b, 1, 1ull << 40);
    if (past == WS_OK) { fprintf(stderr, "read past the end succeeded\n"); return 1; }
    printf("%llu %llu\n", (unsigned long long)size, (unsigned long long)sum);
    free(buf);
    ws_file_close(f);
    return 0;
}
