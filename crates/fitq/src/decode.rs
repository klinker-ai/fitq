//! Value decode and original-basis unrotation (spec §1.3, §2.2, §7):
//! `q_to_weight`, tile assembly, sign vectors, and the FP64 Hadamard path
//! with a single rounding to FP32.

/// `q` [rows, cols] code values -> rotated-basis FP32 weights:
/// `w = ((q - centre) * unit) * s_row[row]`, in FP32 operation order.
pub fn q_to_weight(q: &[u8], ct: &crate::codes::Code, unit: f32, srow: &[f32]) -> Vec<f32> {
    let cols = q.len() / srow.len();
    q.iter()
        .enumerate()
        .map(|(i, &qv)| ((qv as f32 - ct.centre) * unit) * srow[i / cols])
        .collect()
}

/// Assemble row-major 256-value tiles `[(rows/16)*(K/16), 256]` into the
/// `[rows, K]` matrix (spec §3 input-major tile order is handled by the
/// caller; tiles here are row-major).
pub fn tiles_to_matrix(q: &[u8], rows: usize, k: usize) -> Vec<u8> {
    let kt = k / 16;
    let mut out = vec![0u8; rows * k];
    for tile in 0..(rows / 16) * kt {
        let tile_row = tile / kt;
        let tile_col = tile % kt;
        for r in 0..16 {
            for c in 0..16 {
                out[(tile_row * 16 + r) * k + tile_col * 16 + c] = q[tile * 256 + r * 16 + c];
            }
        }
    }
    out
}

/// Sign vector from LSB-first packed bits: bit `i` of word `i/32`,
/// `1` means multiply by `-1` (spec §1.3 `signs`).
pub fn sign_bits(raw: &[u32], n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| ((raw[i / 32] >> (i % 32)) & 1) as u8)
        .collect()
}

/// In-place Sylvester FWHT of one block of `b` values, normalized by
/// `1/sqrt(b)` at the end (reader2 `_fwht`, FP64).
fn fwht_block(x: &mut [f64]) {
    let b = x.len();
    let mut h = 1;
    while h < b {
        fwht_stage(x, h);
        h *= 2;
    }
    let scale = 1.0 / (b as f64).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// One butterfly stage with sub-block half-width `h`. Each element keeps
/// exactly the scalar operation order, so the SIMD and scalar paths are
/// bit-identical.
fn fwht_stage(x: &mut [f64], h: usize) {
    if h == 1 {
        // Adjacent pairs; left as scalar (one stage out of log2(b)).
        for i in (0..x.len()).step_by(2) {
            let a = x[i];
            let c = x[i + 1];
            x[i] = a + c;
            x[i + 1] = a - c;
        }
    } else {
        // Safety: NEON is baseline on aarch64. The loop ranges keep every
        // load/store inside `x`: j + 2 <= h and i + 2*h <= b.
        unsafe { fwht_stage_simd(x, h) };
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fwht_stage_simd(x: &mut [f64], h: usize) {
    use std::arch::aarch64::*;
    let b = x.len();
    let ptr = x.as_mut_ptr();
    for i in (0..b).step_by(2 * h) {
        for j in (0..h).step_by(2) {
            let a = unsafe { vld1q_f64(ptr.add(i + j)) };
            let c = unsafe { vld1q_f64(ptr.add(i + h + j)) };
            unsafe {
                vst1q_f64(ptr.add(i + j), vaddq_f64(a, c));
                vst1q_f64(ptr.add(i + h + j), vsubq_f64(a, c));
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn fwht_stage_simd(x: &mut [f64], h: usize) {
    let b = x.len();
    for i in (0..b).step_by(2 * h) {
        for j in 0..h {
            let a = x[i + j];
            let c = x[i + h + j];
            x[i + j] = a + c;
            x[i + h + j] = a - c;
        }
    }
}

/// Original-basis unrotation:
/// `W = diag(s_out) blockdiag(H_out/sqrt) W~ blockdiag(H_in/sqrt) diag(s_in)`
/// accumulated in FP64, rounded once to FP32 (spec §1.3).
///
/// `wt` is the rotated-basis FP32 matrix `[rows, cols]`; `sig_in` has `cols`
/// entries and `sig_out` has `rows` entries. Blocks of `b_in`/`b_out` are
/// transformed independently; `b == 1` skips the transform.
pub fn unrotate(
    wt: &[f32],
    rows: usize,
    cols: usize,
    sig_in: Option<&[u8]>,
    b_in: usize,
    sig_out: Option<&[u8]>,
    b_out: usize,
) -> Vec<f32> {
    let mut x: Vec<f64> = wt.iter().map(|&v| v as f64).collect();
    if b_in > 1 {
        for row in x.chunks_exact_mut(cols) {
            for block in row.chunks_exact_mut(b_in) {
                fwht_block(block);
            }
        }
        let sig = sig_in.expect("sign_in required when rot_in > 1");
        for (i, v) in x.iter_mut().enumerate() {
            if sig[i % cols] != 0 {
                *v = -*v;
            }
        }
    }
    if b_out > 1 {
        // Transform along rows: one FWHT per column per row block.
        for block_rows in x.chunks_exact_mut(b_out * cols) {
            for c in 0..cols {
                let mut col = vec![0f64; b_out];
                for r in 0..b_out {
                    col[r] = block_rows[r * cols + c];
                }
                fwht_block(&mut col);
                for r in 0..b_out {
                    block_rows[r * cols + c] = col[r];
                }
            }
        }
        let sig = sig_out.expect("out_signs required when rot_out > 1");
        for r in 0..rows {
            if sig[r] != 0 {
                for v in &mut x[r * cols..(r + 1) * cols] {
                    *v = -*v;
                }
            }
        }
    }
    x.into_iter().map(|v| v as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scalar reference of the butterfly network, for the SIMD parity test.
    fn fwht_scalar_reference(x: &mut [f64]) {
        let b = x.len();
        let mut h = 1;
        while h < b {
            for i in (0..b).step_by(2 * h) {
                for j in 0..h {
                    let a = x[i + j];
                    let c = x[i + h + j];
                    x[i + j] = a + c;
                    x[i + h + j] = a - c;
                }
            }
            h *= 2;
        }
        let scale = 1.0 / (b as f64).sqrt();
        for v in x.iter_mut() {
            *v *= scale;
        }
    }

    #[test]
    fn fwht_simd_matches_scalar_bit_exactly() {
        let mut state = 0x9e37_79b9u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for b in [2usize, 4, 8, 16, 32, 64, 128, 256, 1024] {
            for _ in 0..8 {
                // Finite values in [-2, -1] u [1, 2) with random mantissas.
                let original: Vec<f64> = (0..b)
                    .map(|_| {
                        f64::from_bits((next() & 0x800f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000)
                    })
                    .collect();
                let mut reference = original.clone();
                fwht_scalar_reference(&mut reference);
                let mut got = original;
                fwht_block(&mut got);
                for (i, (&a, &r)) in got.iter().zip(&reference).enumerate() {
                    assert_eq!(a.to_bits(), r.to_bits(), "b={b} element {i}");
                }
            }
        }
    }

    #[test]
    fn fwht_matches_sylvester_h4() {
        // H4 * [1,2,3,4] / sqrt(4) = [5, -1, -2, 0].
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        fwht_block(&mut x);
        assert_eq!(x, vec![5.0, -1.0, -2.0, 0.0]);
    }

    #[test]
    fn sign_bits_lsb_first() {
        let raw = [0b1011, !0u32];
        assert_eq!(sign_bits(&raw, 40)[..4], [1, 1, 0, 1]);
        assert_eq!(sign_bits(&raw, 40)[32..36], [1, 1, 1, 1]);
    }

    #[test]
    fn tiles_to_matrix_32x16() {
        // Two row-major tiles of a 32x16 matrix: tile 0 = rows 0..16,
        // tile 1 = rows 16..32, each 16x16 row-major.
        let q: Vec<u8> = (0..512).map(|i| (i % 256) as u8).collect();
        let m = tiles_to_matrix(&q, 32, 16);
        assert_eq!(m.len(), 512);
        assert_eq!(m[0], q[0]);
        assert_eq!(m[16 * 16], q[256]); // row 16 starts at tile 1
        assert_eq!(m[15 * 16 + 15], q[255]);
        assert_eq!(m[31 * 16 + 15], q[511]);
    }

    #[test]
    fn unrotate_identity_when_unrotated() {
        let wt = vec![1.0f32, -2.0, 0.5, 3.0];
        let out = unrotate(&wt, 2, 2, None, 1, None, 1);
        assert_eq!(out, wt);
    }

    #[test]
    fn unrotate_sign_only() {
        // rot_in = 1, rot_out = 2 with signs: only diag(s_out) applied.
        let wt = vec![1.0f32, 2.0, 3.0, 4.0];
        let sig_out = [0u8, 1u8];
        // b_out = 2 performs a length-2 FWHT per column: (a+b, a-b)/sqrt(2).
        let out = unrotate(&wt, 2, 2, None, 1, Some(&sig_out), 2);
        // column 0: rows [1,3] -> [(1+3)/sqrt2, (1-3)/sqrt2] = [2*sqrt2, -sqrt2]
        // then row 1 negated: [2*sqrt2, sqrt2]
        let s2 = std::f64::consts::SQRT_2 as f32;
        assert!((out[0] - 2.0 * s2).abs() < 1e-6);
        assert!((out[2] - s2).abs() < 1e-6);
        // column 1: rows [2,4] -> [6/sqrt2, -2/sqrt2], row 1 negated
        assert!((out[1] - 3.0 * s2).abs() < 1e-6);
        assert!((out[3] - s2).abs() < 1e-6);
    }
}
