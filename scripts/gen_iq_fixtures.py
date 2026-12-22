#!/usr/bin/env python3
"""Regenerates crates/ws-quant/tests/fixtures/iq_*.bin: random blocks of each IQ1/IQ2/IQ3 format with the
expected float output computed by the `gguf` Python package (an independent port of ggml's dequantisers).

File layout: u32 block count N, then N raw blocks, then N*256 little-endian f32.
Needs: pip install gguf numpy"""
import struct, sys, numpy as np
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as T

FORMATS = {"iq2_xxs": (T.IQ2_XXS, 66), "iq2_xs": (T.IQ2_XS, 74), "iq2_s": (T.IQ2_S, 82), "iq3_xxs": (T.IQ3_XXS, 98),
           "iq3_s": (T.IQ3_S, 110), "iq1_s": (T.IQ1_S, 50), "iq1_m": (T.IQ1_M, 56)}
N = 6
rng = np.random.default_rng(20261221)
out_dir = sys.argv[1] if len(sys.argv) > 1 else "crates/ws-quant/tests/fixtures"
half = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
for name, (t, bs) in FORMATS.items():
    raw = rng.integers(0, 256, size=(N, bs), dtype=np.uint8)
    if name == "iq1_m":
        bits = int(np.frombuffer(np.float16(0.01).tobytes(), dtype="<u2")[0])
        for blk in raw:
            for k in range(4):
                w = (int(blk[48 + 2 * k]) | int(blk[49 + 2 * k]) << 8) & 0x0FFF | ((bits >> (4 * k)) & 0xF) << 12
                blk[48 + 2 * k], blk[49 + 2 * k] = w & 0xFF, w >> 8
    else:
        raw[:, 0:2] = half
    want = dequantize(raw, t).astype("<f4")
    assert want.shape == (N, 256) and np.isfinite(want).all(), name
    with open(f"{out_dir}/{name}.bin", "wb") as f:
        f.write(struct.pack("<I", N)); f.write(raw.tobytes()); f.write(want.tobytes())
    print(name, "ok")
