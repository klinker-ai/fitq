#!/usr/bin/env python3
"""Write the performance graph: scripts/performance.py docs/performance.svg

The wall times are those measured on this host (Ampere-1a, aarch64, 128
threads) and recorded in docs/PERF.md; update PANELS after a new measurement.
"""
import math, sys
from svg_theme import STYLE

FONT = "ui-sans-serif,system-ui,Segoe UI,Helvetica,Arial,sans-serif"
TEAL, GREY = "accent", "muted"

# (title, start_decade, ticks, rows[(name, seconds, label, colour)])
PANELS = [
    (
        "Decode one tensor - Glimmer up_proj, 132.9M elements",
        -1,
        ["0.1 s", "1 s", "10 s"],
        [
            ("fitq scalar", 5.381, "5.38 s", "partial"),
            ("+ NEON FWHT", 4.250, "4.25 s", "partial"),
            ("+ NEON ring decode", 4.015, "4.02 s", "green"),
            ("128 threads, scalar", 0.404, "0.40 s", "accent"),
            ("128 threads, NEON", 0.378, "0.38 s", "green"),
        ],
    ),
    (
        "Decode all 1436 tensors - 111 GB of .npy",
        1,
        ["10 s", "100 s", "1000 s", "10000 s"],
        [
            ("reader2 NumPy", 2867.0, "2867 s", "bad"),
            ("fitq decode-all", 67.6, "67.6 s", "green"),
        ],
    ),
]

W, X0, DECADE, ROW, BAR, SIZE = 720, 168, 96, 26, 16, 13
out = []


def text(x, y, s, anchor="start", colour=GREY, weight=None, centred=False):
    w = f' font-weight="{weight}"' if weight else ""
    c = ' dominant-baseline="central"' if centred else ""
    out.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{SIZE}" class="fq-{colour}" text-anchor="{anchor}"{c}{w}>{s}</text>'
    )


y = 0
for title, start, ticks, rows in PANELS:
    text(10, y + 18, title, colour=TEAL, weight=600)
    top, bottom = y + 30, y + 30 + ROW * len(rows)
    for i, tick in enumerate(ticks):
        x = X0 + i * DECADE
        out.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{bottom}" class="fq-grid" stroke-width="1"/>')
        text(x, bottom + 17, tick, "middle")
    for n, (name, seconds, label, colour) in enumerate(rows):
        ry = top + n * ROW + (ROW - BAR) // 2
        width = (math.log10(seconds) - start) * DECADE
        text(X0 - 8, ry + BAR / 2, name, "end", centred=True)
        out.append(f'<rect x="{X0}" y="{ry}" width="{width:.1f}" height="{BAR}" rx="2" class="fq-{colour}"/>')
        text(X0 + width + 6, ry + BAR / 2, label, centred=True)
    y = bottom + 34
text(X0 + DECADE * 1.5, y + 4, "decode wall time, log scale", "middle")
H = y + 14
svg = (
    f'<svg xmlns="http://www.w3.org/2000/svg" class="fq-figure" width="1024" height="{round(H * 1024 / W)}" viewBox="0 0 {W} {H}" role="img" '
    f'aria-label="Decode wall time: fitq scalar and NEON kernels against reader2 NumPy, single tensor and full checkpoint.">\n{STYLE}\n'
    f'<rect width="{W}" height="{H}" fill="none"/>\n' + "\n".join(out) + "\n</svg>\n"
)
open(sys.argv[1], "w").write(svg)
