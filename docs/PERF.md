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
| 1 (scalar FWHT) | 5.381 s | 24.7 M elements/s |
| 1 (NEON FWHT) | 4.250 s | 31.3 M elements/s (1.27x) |
| 128 (scalar FWHT) | 0.404 s | 329.0 M elements/s (13.3x) |
| 128 (NEON FWHT) | 0.448 s | 296.9 M elements/s (bandwidth-bound) |

The NEON FWHT (f64x2 butterflies, `decode::fwht_stage_simd`) is bit-exact
against the scalar network (`fwht_simd_matches_scalar_bit_exactly`). At 128
threads the decode is memory-bandwidth-bound, so the single-thread gain does
not carry over.

Context: the NumPy `reader2` decoded all 1436 tensors (111 GB FP32) of this
checkpoint in 2867 s (~9.7 M elements/s average, single process). The Rust
scalar kernel is ~2.5x that; 128 threads give ~34x the reader2 average.

Ring-decode NEON kernels are not landed yet; the FWHT above is the only SIMD
kernel so far.
