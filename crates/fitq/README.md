# fitq

FITQ 2.0 codec in Rust: a bit-exact checkpoint reader, trellis decode, and
BFP pack/unpack with aarch64 NEON kernels. Zero unsafe code outside the
SIMD modules; integer decode paths use wrapping `u32` arithmetic and are
bit-identical on every platform.

## What it reads

FITQ 2.0 checkpoints: standard Hugging Face sharded `safetensors` files plus
a `fitq_manifest.json` (container version 2, codes `fq0p5` .. `fq6`, all six
storage kinds: `packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`).
Opening verifies the manifest signature and the layout-invariant, float-free
`weights_sha256`; full verification also hashes every shard, tensor payload
and `meta.source_files` entry. Tensors decode on demand to original-basis
FP32 (FP64 Hadamard unrotation with a single rounding to FP32).

The `bfp` module packs and unpacks BFP2/BFP4/BFP8 tiles with two grids:
`Grid::Rapidtt` (error-minimizing shared exponent) and `Grid::Hardware` (the
card packer semantics), both bit-exact against their reference
implementations.

## Quick start

```rust
let cp = fitq::Checkpoint::open(
    std::path::Path::new("path/to/fitq-checkpoint"),
    fitq::OpenOptions::default(),
)?;
println!("{} tensors, weights_sha256 {}", cp.tensor_count(), cp.weights_sha256);
let decoded = cp.decode("model.layers.0.mlp.up_proj.weight")?;
let w = decoded.original_f32; // row-major FP32 in the tensor's shape
```

`aarch64` builds use NEON kernels (ring decode, FP64 FWHT) selected at
compile time; other platforms use the bit-identical scalar paths. Decode
row-chunks run in parallel with rayon.

## Conformance

- Official `vectors_v2` golden expectations (single- and sharded), rotated
  basis bit-exact; original basis bit-exact or within the FORMAT.md §7.4
  rowwise margin.
- Parity against the reference `reader2` on a real FITQ 2.0 checkpoint.
- BFP pack/unpack bit-exact against rapidtt `nn/weights.py` and metalium
  `tt-layout::bfp` on committed deterministic vectors.

Requires Rust 1.101 or newer. License: `MIT OR Apache-2.0`; the FITQ format
specification and code tables are CC BY 4.0 by Morrowmake — see `NOTICE`.
