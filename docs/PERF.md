# Measured performance

![Decode performance](performance.svg)

*Regenerate the figure with `scripts/performance.py docs/performance.svg`.*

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
| 1 (scalar) | 5.381 s | 24.7 M elements/s |
| 1 (+ NEON FWHT) | 4.250 s | 31.3 M elements/s (1.27x) |
| 1 (+ NEON FWHT + ring decode) | 4.015 s | 33.1 M elements/s (1.34x) |
| 128 (scalar) | 0.404 s | 329.0 M elements/s (13.3x) |
| 128 (NEON FWHT + ring decode) | 0.378 s | 351.5 M elements/s |

The NEON FWHT (f64x2 butterflies, `decode::fwht_stage_simd`) and the NEON
ring decode (`rings::decode_ring_neon`, four steps per vector) are bit-exact
against their scalar references (`fwht_simd_matches_scalar_bit_exactly`,
`neon_ring_matches_scalar_bit_exactly`). Ring window/fine extraction stays
scalar; at 128 threads the decode is memory-bandwidth-bound.

Context: the NumPy `reader2` decoded all 1436 tensors (111 GB FP32) of this
checkpoint in 2867 s (~9.7 M elements/s average, single process). The Rust
scalar kernel is ~2.5x that; 128 threads give ~34x the reader2 average.

BFP pack NEON kernels are not landed yet (the hardware group is branchless
and auto-vectorizes); ring window/fine extraction is still scalar.

## `fitq decode-all` (full checkpoint, CLI)

Checkpoint: the same Glimmer FITQ2-3.8bpw folder, all 1436 non-`signs`
tensors (29,776,626,688 elements, 111 GB of `.npy`), 128 threads, release
build (`examples` equivalent: `fitq decode-all`).

| Tool | Wall | Throughput |
|---|---|---|
| NumPy `reader2` (`decode_all.py`) | 2867 s | ~9.7 M elements/s |
| `fitq decode-all` | **67.6 s** | 440.7 M elements/s (42x) |

Output parity against the reader2 `.npy` files, all 1436 tensors: 99.9085%
of elements bit-exact; worst rowwise margin 0.4874 against the FORMAT.md
§7.4 limit of 1.0; no tensor outside the allowance. `fitq verify` on the
same checkpoint (full shard/tensor/source-file hashes) passes in 19.6 s.
