# Scripts

The figures under `docs/` are generated. Edit the source, then run the script
from the repository root:

```sh
scripts/performance.py docs/performance.svg
```

- `performance.py`: the decode performance graph in `docs/PERF.md`. The wall
  times are copied from [`docs/PERF.md`](../docs/PERF.md); update `PANELS`
  after a new measurement. All numbers on this host: Ampere-1a (aarch64,
  128 threads), release build.
- `svg_theme.py`: the light/dark palette, scoped to the figure's root so the
  same SVG works as an image and inlined in a page. The background stays
  transparent.

Both need only Python 3.
