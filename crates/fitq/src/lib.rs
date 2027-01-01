//! `fitq` — FITQ 2.0 codec: bit-exact checkpoint reader, trellis decode,
//! and BFP pack/unpack. See `docs/DESIGN.md` in the repository.
//!
//! The decode path is integer-exact (wrapping `u32` arithmetic) and therefore
//! bit-identical on every platform; unrotation accumulates in `f64` in the
//! reference operation order with a single rounding to `f32`.

pub mod bfp;
pub mod canon;
pub mod checkpoint;
pub mod codes;
pub mod decode;
pub mod dtype;
pub mod manifest;
pub mod nodup;
pub mod rings;
pub mod safetensors_io;

pub use checkpoint::{Checkpoint, Decoded, OpenOptions};
