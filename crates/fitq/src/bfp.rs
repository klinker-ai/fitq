//! Block-float (BFP) pack/unpack with two grids (spec: rapidtt `nn/weights.py`
//! and metalium `tt-layout/src/bfp.rs`).
//!
//! Both grids share the tile layout — 32×32 tiles of four 16×16 faces (top
//! left, top right, bottom left, bottom right), 64 groups of 16 consecutive
//! datums (a face row), one exponent byte per group followed by the packed
//! codes, first value in the low bits — and the unpack formula
//! `sign * (magnitude / 2^(bits-2)) * 2^(scale-127)`. They differ only in
//! pack semantics:
//!
//! - [`Grid::Rapidtt`]: the group exponent is `floor(log2(max))` or one more,
//!   whichever minimizes the squared error (NumPy pairwise summation order);
//!   magnitudes round to nearest, ties to even.
//! - [`Grid::Hardware`]: the card's packer — values are truncated to BF16,
//!   the group shares the largest raw exponent, magnitudes round half away
//!   from zero and clamp to 127; BFP4/BFP2 keep the magnitude's top bits;
//!   zero or subnormal values pack to zero, a zero magnitude drops its sign.

/// BFP storage widths (sign bit plus `bits-1` magnitude bits per value).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BfpFormat {
    Bfp2,
    Bfp4,
    Bfp8,
}

impl BfpFormat {
    pub fn bits(self) -> u32 {
        match self {
            BfpFormat::Bfp2 => 2,
            BfpFormat::Bfp4 => 4,
            BfpFormat::Bfp8 => 8,
        }
    }

    /// Bytes of one packed tile: 64 exponent bytes + 64 groups × 16 values.
    pub fn tile_bytes(self) -> usize {
        64 + 64 * 16 * self.bits() as usize / 8
    }

    pub fn name(self) -> &'static str {
        match self {
            BfpFormat::Bfp2 => "bfp2",
            BfpFormat::Bfp4 => "bfp4",
            BfpFormat::Bfp8 => "bfp8",
        }
    }

    pub fn parse(s: &str) -> Option<BfpFormat> {
        match s {
            "bfp2" => Some(BfpFormat::Bfp2),
            "bfp4" => Some(BfpFormat::Bfp4),
            "bfp8" => Some(BfpFormat::Bfp8),
            _ => None,
        }
    }

    /// Magnitude quantum divisor `2^(bits-2)`.
    fn unit(self) -> f32 {
        2f32.powi(self.bits() as i32 - 2)
    }
}

/// Which pack semantics to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grid {
    Rapidtt,
    Hardware,
}

/// Exact power-of-two scaling with one rounding to `f32` (`ldexpf`).
fn ldexp_f32(x: f32, e: i32) -> f32 {
    (x as f64 * 2f64.powi(e)) as f32
}

/// `frexp(max)[1] - 1` with NumPy semantics: `floor(log2(max))` for finite
/// nonzero `max`, `-1` for zero, infinity and NaN.
fn frexp_e0(max: f32) -> i32 {
    if max == 0.0 {
        return -1;
    }
    let bits = max.to_bits();
    let e = ((bits >> 23) & 0xff) as i32;
    if e == 0 {
        // Subnormal: highest set mantissa bit p gives floor(log2) = p - 149.
        let m = bits & 0x7f_ffff;
        let p = 23 - m.leading_zeros() as i32;
        p - 149
    } else if e == 255 {
        -1
    } else {
        e - 127
    }
}

/// NumPy's pairwise summation of 16 `f32` values (two 8-lane accumulators,
/// then the binary tree combine) — the squared-error sum rapidtt's pack
/// compares, which must match bit for bit.
fn numpy_sum16(a: &[f32; 16]) -> f32 {
    let mut r = [0f32; 8];
    for j in 0..8 {
        r[j] = a[j] + a[j + 8];
    }
    ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
}

/// rapidtt `pack()` of one group of 16 values: the scale byte and the 16
/// `bits`-wide codes (sign in the top bit, no negative zero).
fn pack_group_rapidtt(values: &[f32; 16], format: BfpFormat) -> (u8, [u8; 16]) {
    let bits = format.bits();
    let unit = format.unit();
    let max_code = (1u32 << (bits - 1)) - 1;
    let size: [f32; 16] = values.map(f32::abs);
    let max = size.iter().copied().fold(0f32, f32::max);
    let e0 = frexp_e0(max);

    let evaluate = |e: i32| -> ([u8; 16], f32) {
        let mut m = [0u8; 16];
        let mut offs = [0f32; 16];
        for i in 0..16 {
            let x = ldexp_f32(size[i], -e) * unit;
            let mi = x.round_ties_even().min(max_code as f32);
            m[i] = mi as u8;
            let rec = ldexp_f32(m[i] as f32 / unit, e);
            let d = rec - size[i];
            offs[i] = d * d;
        }
        (m, numpy_sum16(&offs))
    };

    let (mut best_m, best_off) = evaluate(e0);
    let mut best_e = e0;
    let (m1, off1) = evaluate(e0 + 1);
    if off1 < best_off {
        best_m = m1;
        best_e = e0 + 1;
    }

    // `live`: any code nonzero after the sign bit is ORed in; the sign is
    // only set where the magnitude code is nonzero, so this is any m != 0.
    let live = best_m.iter().any(|&m| m != 0);
    let scale = if live {
        (best_e + 127).clamp(0, 254) as u8
    } else {
        0
    };
    let mut codes = [0u8; 16];
    for i in 0..16 {
        let sign = (values[i] < 0.0 && best_m[i] > 0) as u8;
        codes[i] = best_m[i] | (sign << (bits - 1));
    }
    (scale, codes)
}

/// The card packer (`tt-layout::bfp::pack_group`) of one group of 16 raw F32
/// bit patterns: the shared raw exponent byte and the 16 `W`-bit datums.
fn pack_group_hardware(values: &[u32; 16], w: u32) -> (u8, [u32; 16]) {
    let exponent = |x: u32| ((x >> 23) & 0xff) as i32;
    let shared = values.iter().fold(0, |m, &x| m.max(exponent(x)));
    let mut datums = [0u32; 16];
    for i in 0..16 {
        let x = values[i];
        let e = exponent(x);
        // At a shift of 10 the 8-bit significand rounds to 0, as at any more.
        let shift = (shared - e + 1).min(10);
        let significand = (0x80 | (x >> 16) & 0x7f) as i32 as f32;
        // `significand / 2^shift`: exact, and a multiple of 2^-10.
        let scaled = significand * f32::from_bits(((127 - shift) as u32) << 23);
        // To the nearest integer, a tie up: 2^-11 more puts a tie above the
        // half; under 2^23 the F32 sum's low bits are the integer.
        let rounded = ((scaled + 1.0 / 2048.0) + 8_388_608.0).to_bits() & 0xff;
        let magnitude = rounded.min(127) >> (8 - w);
        let magnitude = magnitude & if e != 0 { u32::MAX } else { 0 };
        let sign = (x >> 31) << (w - 1);
        datums[i] = magnitude | (sign & if magnitude != 0 { u32::MAX } else { 0 });
    }
    (shared as u8, datums)
}

/// Tile/group geometry: group `g` of a tile is face `g/16` (top left, top
/// right, bottom left, bottom right), row `g%16` of that face; its 16 datums
/// are the face row's 16 columns. Returns the matrix row and the first
/// column of the group within the tile.
fn group_position(g: usize) -> (usize, usize) {
    let face = g / 16;
    let r = (face / 2) * 16 + (g % 16);
    let side = face % 2;
    (r, side * 16)
}

/// Pack a `[rows, cols]` FP32 matrix into BFP tiles (`tile_bytes` each).
/// Positions past the shape read as zero, as in both reference packers.
pub fn pack(matrix: &[f32], rows: usize, cols: usize, format: BfpFormat, grid: Grid) -> Vec<u8> {
    assert_eq!(matrix.len(), rows * cols);
    let ct = cols.div_ceil(32).max(1);
    let rt = rows.div_ceil(32);
    let tb = format.tile_bytes();
    let bits = format.bits();
    let per = (8 / bits) as usize;
    let mut out = vec![0u8; rt * ct * tb];
    for t in 0..rt * ct {
        let (ti, tj) = (t / ct, t % ct);
        let tile = &mut out[t * tb..(t + 1) * tb];
        for g in 0..64 {
            let (r, c0) = group_position(g);
            let row = ti * 32 + r;
            let col0 = tj * 32 + c0;
            let mut values = [0f32; 16];
            for (v, val) in values.iter_mut().enumerate() {
                let (rr, cc) = (row, col0 + v);
                if rr < rows && cc < cols {
                    *val = matrix[rr * cols + cc];
                }
            }
            let (scale, codes): (u8, [u32; 16]) = match grid {
                Grid::Rapidtt => {
                    let (scale, codes) = pack_group_rapidtt(&values, format);
                    (scale, codes.map(|c| c as u32))
                }
                Grid::Hardware => {
                    let (scale, codes) = pack_group_hardware(&values.map(f32::to_bits), bits);
                    (scale, codes)
                }
            };
            tile[g] = scale;
            for v in 0..16 {
                let i = g * 16 + v;
                tile[64 + i * bits as usize / 8] |= (codes[v] as u8) << ((i % per) * bits as usize);
            }
        }
    }
    out
}

/// Unpack BFP tiles back to a `[rows, cols]` FP32 matrix (the shared unpack
/// formula of both grids). Positions past the shape are dropped.
pub fn unpack(tiles: &[u8], format: BfpFormat, rows: usize, cols: usize) -> Vec<f32> {
    let ct = cols.div_ceil(32).max(1);
    let rt = rows.div_ceil(32);
    let tb = format.tile_bytes();
    let bits = format.bits();
    let per = (8 / bits) as usize;
    let unit = format.unit();
    let top = 1u8 << (bits - 1);
    let code_mask = u8::MAX >> (8 - bits);
    let mut out = vec![0f32; rows * cols];
    for t in 0..rt * ct {
        let (ti, tj) = (t / ct, t % ct);
        let tile = &tiles[t * tb..(t + 1) * tb];
        for g in 0..64 {
            let (r, c0) = group_position(g);
            let row = ti * 32 + r;
            let col0 = tj * 32 + c0;
            let scale = tile[g] as i32 - 127;
            for v in 0..16 {
                let (rr, cc) = (row, col0 + v);
                if rr >= rows || cc >= cols {
                    continue;
                }
                let i = g * 16 + v;
                let code =
                    (tile[64 + i * bits as usize / 8] >> ((i % per) * bits as usize)) & code_mask;
                let sign = if code & top != 0 { -1.0 } else { 1.0 };
                let magnitude = (code & (top - 1)) as f32 / unit;
                out[rr * cols + cc] = sign * ldexp_f32(magnitude, scale);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_bytes_match_both_references() {
        assert_eq!(BfpFormat::Bfp2.tile_bytes(), 320);
        assert_eq!(BfpFormat::Bfp4.tile_bytes(), 576);
        assert_eq!(BfpFormat::Bfp8.tile_bytes(), 1088);
    }

    #[test]
    fn group_position_covers_the_tile() {
        // Face order top left, top right, bottom left, bottom right; each
        // face contributes 16 row groups.
        assert_eq!(group_position(0), (0, 0)); // face 0, row 0
        assert_eq!(group_position(15), (15, 0));
        assert_eq!(group_position(16), (0, 16)); // face 1, row 0
        assert_eq!(group_position(32), (16, 0)); // face 2, row 0
        assert_eq!(group_position(48), (16, 16)); // face 3, row 0
        assert_eq!(group_position(63), (31, 16));
    }

    #[test]
    fn rapidtt_zero_group_packs_to_zero() {
        let (scale, codes) = pack_group_rapidtt(&[0.0; 16], BfpFormat::Bfp4);
        assert_eq!(scale, 0);
        assert_eq!(codes, [0; 16]);
        // Negative zero is not a sign.
        let (scale, codes) = pack_group_rapidtt(&[-0.0; 16], BfpFormat::Bfp4);
        assert_eq!(scale, 0);
        assert_eq!(codes, [0; 16]);
    }

    #[test]
    fn hardware_zero_and_subnormal_pack_to_zero() {
        let (scale, datums) = pack_group_hardware(&[0u32; 16], 4);
        assert_eq!(scale, 0);
        assert_eq!(datums, [0; 16]);
        // Smallest subnormal: exponent field 0 -> magnitude dropped.
        let (scale, datums) = pack_group_hardware(&[1u32; 16], 4);
        assert_eq!(scale, 0);
        assert_eq!(datums, [0; 16]);
    }

    #[test]
    fn hardware_sign_dropped_on_zero_magnitude() {
        // A negative value far below the group exponent rounds to magnitude 0.
        let mut values = [0u32; 16];
        values[0] = 0xbf80_0000; // -1.0
        for v in values.iter_mut().skip(1) {
            *v = 0x7f00_0000; // ~1.7e38, exponent 254
        }
        let (_, datums) = pack_group_hardware(&values, 8);
        assert_eq!(datums[0] & 0x80, 0, "zero magnitude drops the sign");
    }

    #[test]
    fn roundtrip_error_within_format_precision() {
        // Deterministic pseudo-random matrix; unpack(pack(x)) stays within
        // the format's relative precision for both grids.
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let (rows, cols) = (70, 100);
        let matrix: Vec<f32> = (0..rows * cols)
            .map(|_| f32::from_bits(0x3f80_0000 | (next() & 0x007f_ffff)))
            .collect();
        for format in [BfpFormat::Bfp2, BfpFormat::Bfp4, BfpFormat::Bfp8] {
            for grid in [Grid::Rapidtt, Grid::Hardware] {
                let tiles = pack(&matrix, rows, cols, format, grid);
                assert_eq!(tiles.len(), 3 * 4 * format.tile_bytes());
                let back = unpack(&tiles, format, rows, cols);
                let bits = format.bits();
                // Worst case: magnitude quantum 2^-(bits-2) of the group max.
                let tolerance = 2f32.powi(2 - bits as i32 + 1);
                for (&x, &y) in matrix.iter().zip(&back) {
                    let err = (x - y).abs() / x.abs().max(1e-30);
                    assert!(err <= tolerance, "{format:?} {grid:?}: {x} -> {y}");
                }
            }
        }
    }
}
