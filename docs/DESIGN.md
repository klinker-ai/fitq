# fitq-rs — crate design (draft)

Rust implementation of the **FITQ 2.0 format** (Fewest-Instruction Trellis
Quantization) plus **Blackhole BFP pack/unpack**, with aarch64 NEON/i8mm
optimizations. Third independent implementation after FITQ's Python `reader2`
and C99 reference decoder. Mirrors the theta-rs workspace layout.

Status: design draft only. No code written. Phase-2 Python pipeline is running;
implementation starts after it completes.

## Goals

1. **Bit-exact conformance** with FITQ 2.0 spec (`FORMAT.md`) and reader2:
   all `vectors_v2` vectors, the normative `weights_sha256` test vector, and
   bit-for-bit decode equality on real checkpoint tensors.
2. **Speed on this host** (Ampere Altra-class: NEON + i8mm + sdot/udot +
   bf16/fp16, **no SVE**): target 5–10x FITQ decode and 3–5x BFP pack/unpack
   vs NumPy reader2, via NEON + rayon multithreading.
3. **Drop-in integration** with the existing Python pipeline (PyO3 bindings or
   CLI), so `decode_all.py` / `make_overlay.py` swap implementations without
   changing outputs.

## Workspace layout (mirrors theta-rs)

```
fitq-rs/
  Cargo.toml                 # workspace: resolver "3", edition 2024,
                             # rust-version 1.101 (latest stable, 2026-12-22)
  rust-toolchain.toml        # channel = "1.101.0"
  .cargo/config.toml         # aarch64: -C target-cpu=native (see knobs below)
  crates/
    fitq-core/               # the codec: format, decode, BFP, aarch64 kernels
    fitq-cli/                # verify / decode / transcode / bench commands
    fitq-py/                 # optional PyO3 bindings (pipeline drop-in)
  docs/
    DESIGN.md                # this document
    PERF.md                  # measured numbers vs reader2 (filled at impl time)
    CONFORMANCE.md           # vectors, parity method, negative controls
  scripts/
    reader2_parity.py        # diff Rust decode vs reader2 on real tensors
    fetch_vectors.sh         # fetch vectors_v2 from Morrowmake/fitq
  tests/                     # conformance gates (see CONFORMANCE.md)
```

Workspace dependencies (shared, like theta-rs): `serde`, `serde_json`,
`safetensors`, `memmap2`, `half`, `anyhow`, plus `rayon` (multithreading) and
`criterion` (benches, dev-only). No Burn dependency — this is a format codec,
not a training stack.

## fitq-core modules

| Module | Contents |
| --- | --- |
| `manifest` | canonical JSON records, meta keys, layout-invariant float-free `weights_sha256` (normative test vector `a8b63ca0…`), signature/source_files verification |
| `codes` | 15-code ladder tables (`V`, `L`, `kS_c`, `f_bits`, `sc`, `delta`, `centre`, default `unit`), frozen hash constants `K0`/`K1` |
| `decode` | ring walk (wrapping `u32` multiplies, nibble extraction, vernier fine), `q_to_weight`, `tiles_to_matrix`, `packedrow`/`int8row`, sign masks |
| `unrotate` | Hadamard FWHT butterflies, f64 accumulate in reader2's operation order, single round to f32 |
| `bfp` | two grids: `RapidttGrid` (error-minimizing shared exponent, rint — rapidtt `nn/weights.py`) and `HardwareGrid` (BF16 truncate, max raw exponent, half-away-from-zero, clamp 127 — metalium `tt-layout/bfp.rs`); pack + unpack both |
| `aarch64` | NEON kernels via `std::arch` (`target_feature`), dotprod intrinsics (`vdotq_*` — verified stable on 1.101); i8mm NOT in std::arch (SVE `svmmla_*` only, unstable) — inline asm later; SVE/SVE2 intrinsics unstable |
| `safetensors_io` | mmap shards, 256 B alignment / 16 KiB padding checks, zero-copy part reads |

## Bit-exactness contract

- **Integer decode path**: wrapping `u32` arithmetic — identical on every
  platform and every implementation, by construction.
- **Unrotation**: f64 accumulate in reader2's exact operation order, single
  rounding to f32 at the end.
- **BFP**: `HardwareGrid` uses integer shifts only (hardware packer semantics);
  `RapidttGrid` uses f32 math — each has its own test vectors taken from the
  respective reference implementation.
- **Conformance gates** (docs/CONFORMANCE.md): all `vectors_v2` deterministic
  vectors (15 full tiles + 4 short rings), pad-bit and V=16 refusals, signed-i8
  factored-centre dot equivalence, block-128 A8 ties-to-even, the normative
  `weights_sha256` vector, sharded invariance, and the planted-fault negative
  control; plus `scripts/reader2_parity.py` bit-exact diff against reader2 on
  real `glimmer-fitq` tensors.

## Performance plan

- **Phase A — scalar + rayon**: correct first, multithreaded across
  tiles/tensors. Target: parity with reader2.
- **Phase B — NEON**: ring decode with 4 independent rings per `u32x4` lane,
  SIMD FWHT butterflies, SIMD BFP group-max/round. Target on this host:
  5–10x decode, 3–5x pack vs NumPy. Numbers recorded in docs/PERF.md.
- **Phase C — i8mm (later, separate milestone)**: fused decode + int8 GEMM
  path for direct-INT8 inference experiments — the "fewest-instruction"
  endgame FITQ was designed for. Out of scope for the transcoding pipeline.

## Integration with the current pipeline

- `fitq-py` bindings (or CLI fallback) replace the reader2 subprocess spawn in
  `decode_all.py` and the per-tensor work in `make_overlay.py`; outputs are the
  same `.npy` files, so `eval_phase2.py` / `compare.py` are unchanged.
- Runs **after** the phase-2 pipeline completes (no CPU contention); then
  accelerates the Qwen4-35B-A3B round and any re-runs.

## Licensing / attribution

- Our code: `MIT OR Apache-2.0` (theta-rs convention).
- FITQ format spec and code tables: CC BY 4.0 (Morrowmake) — include a NOTICE
  with attribution; FITQ reference code is Apache-2.0.

## Toolchain & performance knobs (verified on stable 1.101.0, 2026-12-22)

Verified by test-compiling on this host (aarch64, Ampere-1a):

- **Toolchain**: rust-version 1.101, edition 2024. NEON intrinsics stable
  since 1.59 (`neon_intrinsics`); SVE/SVE2 intrinsics still
  `#[unstable(stdarch_aarch64_sve)]`.
- **`.cargo/config.toml`** (supersedes theta-rs's `+fp16` flag — native
  enables every host feature for codegen and auto-vectorization):
  ```toml
  [target.'cfg(target_arch = "aarch64")']
  rustflags = ["-C", "target-cpu=native"]
  ```
- **`#[target_feature]` knobs**: intrinsics calls need the feature listed
  explicitly even with `target-cpu=native`, plus an unsafe block (edition
  2024). Verified: `#[target_feature(enable = "neon,dotprod")]` with
  `vdotq_s32` compiles on stable 1.101.
- **Not available in std::arch**: NEON i8mm (`vmmla_*`) — only SVE
  `svmmla_*` exists and is unstable; SVE/SVE2 wholesale unstable. i8mm stays
  an inline-asm or later-milestone item. BF16 conversions via the `half`
  crate (as theta-rs does).
- **Release profile knobs** for fitq-cli:
  ```toml
  [profile.release]
  lto = "fat"
  codegen-units = 1
  panic = "abort"
  ```

## Open questions

1. Crate name/location: new repo `~/Sources/fitq-rs`, or a crate inside an
   existing workspace? (theta-rs pattern suggests a new repo.)
2. ~~i8mm intrinsics stability~~ **resolved**: NEON i8mm is not in std::arch
   on stable 1.101 (only unstable SVE `svmmla_*`); dotprod `vdotq_*` is
   stable and verified. i8mm stays inline-asm/later-milestone.
3. PyO3 vs CLI-only for pipeline integration (PyO3 keeps the Python pipeline
   unchanged; CLI is simpler to ship).
