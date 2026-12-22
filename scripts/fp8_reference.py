#!/usr/bin/env python3
"""Writes /tmp/fp8_in.bin and PyTorch's float8 encodings of it for crates/ws-quant/tests/fp8_ref.rs."""
import numpy as np, torch
x = torch.tensor(np.concatenate([np.random.RandomState(1).randn(100000) * 3, [0.001, 1.0625, 1.1875, 448, 500, 1e-4]]).astype(np.float32))
open('/tmp/fp8_in.bin', 'wb').write(x.numpy().tobytes())
for dt, mx in [(torch.float8_e4m3fn, 448), (torch.float8_e5m2, 57344)]:
    open(f'/tmp/fp8_{dt}.bin', 'wb').write(x.clamp(-mx, mx).to(dt).view(torch.uint8).numpy().tobytes())
