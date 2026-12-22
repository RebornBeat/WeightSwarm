#!/usr/bin/env bash
# Collects everything needed to judge a WeightSwarm build on real hardware into ONE text file you can send back.
# Nothing secret is read: no environment dump, no tokens, no model files. It records the machine description,
# the weightswarm doctor output, the GPU/driver environment, and the results of the hardware tests.
#
#   scripts/hardware_report.sh [path/to/weightswarm] [out-file]
#
# Optional: MODEL=<store reference or file> to also time `run` on a real model (CPU, then GPU if present).
set -u
BIN="${1:-target/release/weightswarm}"
OUT="${2:-weightswarm-hardware-report-$(date -u +%Y%m%dT%H%M%SZ).txt}"
section() { printf '\n===== %s =====\n' "$1" >>"$OUT"; }
run() { section "$*"; { timeout "${T:-600}" "$@" 2>&1 || echo "[exit status $?]"; } >>"$OUT"; }

: >"$OUT"
section "report"
{ echo "generated (UTC): $(date -u +%FT%TZ)"; echo "binary: $BIN"; "$BIN" --version 2>&1; git rev-parse HEAD 2>/dev/null; } >>"$OUT"
run uname -a
run bash -c 'lscpu 2>/dev/null | head -30 || sysctl -a 2>/dev/null | grep -i cpu | head -30'
run bash -c 'free -h 2>/dev/null || vm_stat'
run bash -c 'nvidia-smi 2>&1 | head -30'
run bash -c 'rocm-smi --showproductname 2>&1 | head -20'
run bash -c 'vulkaninfo --summary 2>&1 | head -40'
run bash -c 'ls /usr/lib/x86_64-linux-gnu 2>/dev/null | grep -E "libcuda|libnvrtc|libamdhip64|libhiprtc|libcufile" | head'
run bash -c 'numactl --hardware 2>&1 | head -20; ls /sys/devices/system/node 2>&1'
run "$BIN" doctor
for backend in cuda rocm wgpu; do
  T=120 run "$BIN" --gpu --gpu-backend "$backend" doctor
done
if [ -f Cargo.toml ] && command -v cargo >/dev/null; then
  # the GPU kernels, the on-device self-test, and the whole GPU crate's tests; WEIGHTSWARM_REQUIRE_GPU makes a missing device a failure
  T=3000 run env WEIGHTSWARM_REQUIRE_GPU=1 cargo test -p ws-gpu --no-fail-fast -- --nocapture
  T=3000 run cargo test -p ws-runtime --test gpu --no-fail-fast -- --nocapture
fi
if [ -n "${MODEL:-}" ]; then
  T=1800 run "$BIN" run "$MODEL" --prompt "The capital of France is" --max-new 64 --threads "$(nproc 2>/dev/null || echo 4)"
  for backend in cuda rocm wgpu; do
    T=1800 run "$BIN" --gpu --gpu-backend "$backend" run "$MODEL" --prompt "The capital of France is" --max-new 64
  done
fi
section "end"
echo "wrote $OUT ($(wc -c <"$OUT") bytes). Review it, then send it back."
