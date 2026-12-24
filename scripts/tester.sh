#!/usr/bin/env bash
# One command for testers: runs the engine matrix on this machine with whatever engines are installed, collects the hardware
# report, redacts both, and packs one archive to send back. Reads no secrets; nothing is uploaded; you review the archive first.
#
#   scripts/tester.sh --gguf MODEL.gguf [--hf-dir MODEL_DIR] [--reps 5] [--out DIR] [--ablation] [--skip-hardware-tests]
#                     [--bin path/to/weightswarm] [--drop-caches] [--only substr,substr]
#
# Needs: the weightswarm binary (cargo build --release -p ws-cli) and one model file. llama.cpp's `llama-server` on PATH adds the
# llama.cpp arms; vLLM / SGLang / MLX-LM / TGI / TensorRT-LLM / ExLlamaV2 add theirs when importable (see `weightswarm matrix --list-engines`).
set -u
BIN=""; GGUF=""; HF=""; REPS=5; OUT=""; EXTRA=(); HW=1
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN="$2"; shift 2;;
    --gguf) GGUF="$2"; shift 2;;
    --hf-dir) HF="$2"; shift 2;;
    --reps) REPS="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --ablation|--drop-caches|--no-mount) EXTRA+=("$1"); shift;;
    --only) EXTRA+=(--only "$2"); shift 2;;
    --skip-hardware-tests) HW=0; shift;;
    -h|--help) sed -n '2,12p' "$0"; exit 0;;
    *) echo "unknown option $1 (see --help)"; exit 2;;
  esac
done
[ -z "$BIN" ] && for c in target/release/weightswarm "$(command -v weightswarm 2>/dev/null)"; do [ -n "$c" ] && [ -x "$c" ] && BIN="$c" && break; done
[ -x "$BIN" ] || { echo "weightswarm binary not found: build it with 'cargo build --release -p ws-cli' or pass --bin"; exit 2; }
[ -z "$GGUF$HF" ] && { echo "give --gguf FILE and/or --hf-dir DIR"; exit 2; }
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
[ -z "$OUT" ] && OUT="weightswarm-test-$STAMP"
mkdir -p "$OUT" || exit 2
echo "== engines found on this machine"; "$BIN" matrix --list-engines
ARGS=(--out "$OUT/matrix" --reps "$REPS")
[ -n "$GGUF" ] && ARGS+=(--gguf "$GGUF")
[ -n "$HF" ] && ARGS+=(--hf-dir "$HF")
echo "== running the matrix (this takes a while: every arm starts a fresh engine $REPS times)"
"$BIN" matrix "${ARGS[@]}" "${EXTRA[@]}" 2>&1 | tee "$OUT/matrix-console.txt"
STATUS=${PIPESTATUS[0]}
if [ "$HW" = 1 ]; then
  echo "== hardware report (GPU drivers, doctor, device tests)"
  HWS="$(dirname "$0")/hardware_report.sh"
  if [ -x "$HWS" ]; then
    [ -f Cargo.toml ] || echo "(not in the source tree: the cargo test sections of the hardware report are skipped)"
    "$HWS" "$BIN" "$OUT/hardware-report.txt" >/dev/null 2>&1 || echo "hardware report finished with errors; what it collected is kept"
  else
    echo "hardware_report.sh not found next to this script; skipped"
  fi
fi
echo "== redacting"
FILES=("$OUT/matrix-console.txt"); [ -f "$OUT/hardware-report.txt" ] && FILES+=("$OUT/hardware-report.txt")
"$BIN" redact "${FILES[@]}" >/dev/null
SEND="$OUT/SEND-THIS"; rm -rf "$SEND"; mkdir -p "$SEND"
cp "$OUT/matrix/bundle/REPORT.md" "$OUT/matrix/bundle/results.json" "$SEND/" 2>/dev/null
[ -d "$OUT/matrix/bundle/logs" ] && cp -r "$OUT/matrix/bundle/logs" "$SEND/"
for f in "$OUT/matrix-console.txt.redacted" "$OUT/hardware-report.txt.redacted"; do [ -f "$f" ] && cp "$f" "$SEND/$(basename "${f%.redacted}")"; done
tar -czf "$OUT/weightswarm-test-$STAMP.tar.gz" -C "$OUT" SEND-THIS
echo
echo "Done (matrix exit status $STATUS)."
echo "Send this file back:   $OUT/weightswarm-test-$STAMP.tar.gz"
echo "Look inside first:     tar -tzf it; the files are in $SEND (tokens, your user name, home path, host name and IP addresses are removed)."
exit "$STATUS"
