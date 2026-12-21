#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "weightswarm.h"

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    ws_store *s = ws_store_open(argv[1]);
    if (!s) { fprintf(stderr, "open: %s\n", ws_last_error()); return 3; }
    ws_provider *p = ws_provider_open(s, argv[2], 0);
    if (!p) { fprintf(stderr, "provider: %s\n", ws_last_error()); return 4; }
    if (ws_tensor_count(p) != 1) return 5;
    char name[64];
    if (ws_tensor_name(p, 0, name, sizeof name) != WS_OK) return 6;
    ws_tensor_info info;
    if (ws_tensor_info_get(p, name, &info) != WS_OK) return 7;
    unsigned char *buf = malloc(info.byte_len);
    if (ws_tensor_read(p, name, buf, info.byte_len, WS_LANE_INFERENCE, 5000) != WS_OK) {
        fprintf(stderr, "read: %s\n", ws_last_error());
        return 8;
    }
    unsigned long long sum = 0;
    for (unsigned long long i = 0; i < info.byte_len; i++) sum += buf[i];
    printf("%s %s %llu %llu\n", name, info.dtype, (unsigned long long)info.byte_len, sum);
    free(buf);
    ws_provider_free(p);
    ws_store_free(s);
    return 0;
}
