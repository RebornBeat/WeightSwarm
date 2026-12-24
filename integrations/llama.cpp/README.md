# Using WeightSwarm with llama.cpp (and other file-based engines)

Three ways, from least to most invasive. All of them are measured side by side by `weightswarm matrix` (arms `…/ws-export`, `…/ws-mount`).

1. **Unmodified llama.cpp, FUSE mount** (Linux, macOS with macFUSE). `weightswarm mount <ref> /mnt/ws`, then
   `llama-server -m /mnt/ws/<file>.gguf`. Reads are verified, missing chunks come from the swarm, and nothing is copied.
2. **Unmodified llama.cpp, exported file.** `weightswarm export <ref> out/` writes verified files; then use them as usual.
3. **Patched loader** using `ws_file.h` here: replace the file primitives in `llama_file` (`src/llama-mmap.cpp`) —
   `fopen` → `ws_file_open`, `fread`/`seek` → `ws_file_pread`, `size` → `ws_file_size` — and disable mmap for that path
   (`use_mmap=false`), because the bytes are produced on demand rather than mapped. Link `-lweightswarm`.

`ws_file.c` has no dependencies beyond the C ABI. `test_ws_file.c` is the check that runs in CI (`crates/ws-ffi/tests/integrations.rs`).
