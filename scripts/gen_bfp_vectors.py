#!/usr/bin/env python3
"""Generate BFP pack/unpack test vectors from rapidtt's nn/weights.py.

Writes deterministic input matrices plus rapidtt's packed bytes and unpacked
FP32 output, for the Rust fitq crate's bit-exact conformance tests.
"""
import importlib.util
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAPIDTT = os.environ.get("RAPIDTT_DIR", os.path.join(REPO, "..", "rapidtt"))

spec = importlib.util.spec_from_file_location(
    "rapidtt_weights", os.path.join(RAPIDTT, "rapidtt", "nn", "weights.py")
)
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)

OUT = os.path.join(REPO, "crates", "fitq", "tests", "vectors", "bfp-inputs")
os.makedirs(OUT, exist_ok=True)

rng = np.random.RandomState(20261230)

SHAPES = [(32, 32), (70, 100), (33, 65), (5, 3), (64, 48), (1, 1), (16, 16), (32, 32)]
FORMATS = ["bfp2", "bfp4", "bfp8"]

cases = []
for idx, (rows, cols) in enumerate(SHAPES):
    if idx == 0:
        m = rng.standard_normal((rows, cols)).astype("f") * 100.0
        kind = "random"
    elif idx == 1:
        m = rng.standard_normal((rows, cols)).astype("f") * 0.001
        kind = "random-small"
    elif idx == 2:
        # Special values: zeros, -0.0, subnormals, large magnitudes, ties.
        m = rng.standard_normal((rows, cols)).astype("f")
        specials = np.array(
            [0.0, -0.0, 1e-40, -1e-40, 1e30, -1e30, 3.0, 2.5, 1.5, 0.5, -2.5, 16.0, 0.25, -0.25, 1e-10, 7.0],
            dtype="f",
        )
        m.reshape(-1)[:16] = specials
        kind = "specials"
    elif idx == 3:
        m = np.full((rows, cols), 1.5, dtype="f")
        kind = "constant"
    elif idx == 4:
        m = (rng.randint(-128, 128, size=(rows, cols)) / 8.0).astype("f")
        kind = "dyadic"  # exact rounding ties
    elif idx == 5:
        m = np.array([[0.75]], dtype="f")
        kind = "single"
    elif idx == 6:
        m = np.arange(rows * cols, dtype="f").reshape(rows, cols) / 16.0
        kind = "ramp"
    else:
        # Mixed exponents within groups: values spanning many scales.
        m = (rng.standard_normal((rows, cols)) * np.power(10.0, rng.randint(-20, 20, size=(rows, cols)))).astype("f")
        kind = "mixed-exponents"
    m = np.ascontiguousarray(m, dtype="f")
    name = f"{idx}_{kind}_{rows}x{cols}"
    m.tofile(os.path.join(OUT, name + ".in.bin"))
    for fmt in FORMATS:
        packed = w.pack(m, fmt)
        unpacked = w.unpack(packed, fmt, m.shape)
        packed.tofile(os.path.join(OUT, f"{name}.{fmt}.rapidtt.packed.bin"))
        np.ascontiguousarray(unpacked, dtype="f").tofile(
            os.path.join(OUT, f"{name}.{fmt}.rapidtt.unpacked.bin")
        )
        cases.append(
            {
                "name": name,
                "rows": rows,
                "cols": cols,
                "format": fmt,
                "input": name + ".in.bin",
                "packed": f"{name}.{fmt}.rapidtt.packed.bin",
                "unpacked": f"{name}.{fmt}.rapidtt.unpacked.bin",
            }
        )

with open(os.path.join(OUT, "meta.json"), "w") as f:
    json.dump(cases, f, indent=1)
print(f"wrote {len(cases)} rapidtt cases to {OUT}")
