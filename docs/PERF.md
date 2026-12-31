# Measured performance

All numbers on this host: Ampere-1a (aarch64, 128 CPUs; NEON, dotprod,
i8mm, bf16; no SVE, no GPU), rustc 1.101.0, release profile,
`-C target-cpu=native` (`.cargo/config.toml`). No numbers are estimated.

## FITQ decode (scalar kernels + rayon, pre-NEON)

Checkpoint: Muse Glimmer 1.5 FITQ2-3.8bpw (`felix86lee`), tensor
`model.language_model.layers.0.mlp.up_proj.weight` (packed, rotated,
132,907,008 elements). Best of 3 runs; outputs verified bit-identical
across thread counts (`examples/bench_decode.rs`).

| Threads | Wall | Throughput |
|---|---|---|
| 1 | 5.381 s | 24.7 M elements/s |
| 128 | 0.404 s | 329.0 M elements/s (13.3x) |

Context: the NumPy `reader2` decoded all 1436 tensors (111 GB FP32) of this
checkpoint in 2867 s (~9.7 M elements/s average, single process). The Rust
scalar kernel is ~2.5x that; 128 threads give ~34x the reader2 average.

NEON kernels (ring decode, FWHT, BFP pack) are not landed yet; numbers above
are the scalar+rayon baseline to beat.
