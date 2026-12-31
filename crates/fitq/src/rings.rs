//! Ring decode (spec §2.1, §3): circular coarse windows, planar fine words,
//! and the per-family 4-byte packed-word extraction. All arithmetic is
//! wrapping `u32`, identical on every platform.

use crate::codes::{Code, Family, K0, K1};

/// `(W_c, W_f)` word counts for a ring of `ns` steps (spec §3).
pub fn ring_word_counts(ns: u32, ct: &Code) -> Result<(usize, usize), String> {
    let wc = (ns * ct.ks_c + 31) / 32;
    let wf = match ct.f_bits {
        0 => 0,
        1 => (ns + 7) / 8,
        2 => ns / 4,
        3 => (3 * ns + 7) / 8,
        4 => ns / 2,
        f => return Err(format!("{}: unsupported f_bits={f}", ct.name)),
    };
    Ok((wc as usize, wf as usize))
}

/// L-bit MSB-first tail-biting windows for steps `0..ns` from the coarse
/// words. Window `t` ends at bit `(t+1)*kS` (mod `B = ns*kS`).
fn extract_windows(words: &[u32], ns: u32, ks: u32, l: u32) -> Vec<u32> {
    let b = ns * ks;
    let nw = words.len() as u32;
    let mask = (1u64 << l) - 1;
    let mut out = Vec::with_capacity(ns as usize);
    if b == 32 * nw {
        // Full-word case: 64-bit combine of word j and word j+1 (the ring
        // wraps, so word nw is word 0).
        for t in 0..ns {
            let s0 = ((t as i64 + 1) * ks as i64 - l as i64).rem_euclid(b as i64) as u32;
            let j = (s0 / 32) as usize;
            let off = s0 % 32;
            let w1 = words[(j + 1) % words.len()];
            let comb = ((words[j] as u64) << 32) | w1 as u64;
            out.push(((comb >> (64 - off - l)) & mask) as u32);
        }
    } else {
        // General padded case: gather bits one by one, MSB first.
        let bit = |p: u32| -> u32 { (words[(p / 32) as usize] >> (31 - p % 32)) & 1 };
        for t in 0..ns {
            let s0 = ((t as i64 + 1) * ks as i64 - l as i64).rem_euclid(b as i64) as u32;
            let mut s = 0u32;
            for i in 0..l {
                s = (s << 1) | bit((s0 + i) % b);
            }
            out.push(s);
        }
    }
    out
}

/// Planar fine words: 4-lane `u32` per step `t` (spec §3).
fn extract_fine_words(wf: &[u32], ns: u32, f_bits: u32) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(ns as usize);
    for t in 0..ns {
        let w = match f_bits {
            1 => (wf[(t >> 3) as usize] >> (t & 7)) & 0x0101_0101,
            2 => (wf[(t >> 2) as usize] >> (2 * (t & 3))) & 0x0303_0303,
            4 => (wf[(t >> 1) as usize] >> (4 * (t & 1))) & 0x0F0F_0F0F,
            3 => {
                let g = (t >> 3) as usize * 3;
                match t & 7 {
                    0 => wf[g] & 0x0707_0707,
                    1 => (wf[g] >> 3) & 0x0707_0707,
                    2 => wf[g + 1] & 0x0707_0707,
                    3 => (wf[g + 1] >> 3) & 0x0707_0707,
                    4 => wf[g + 2] & 0x0707_0707,
                    5 => (wf[g + 2] >> 3) & 0x0707_0707,
                    6 => ((wf[g] >> 6) & 0x0303_0303) | ((wf[g + 1] >> 4) & 0x0404_0404),
                    _ => ((wf[g + 1] >> 7) & 0x0101_0101) | ((wf[g + 2] >> 5) & 0x0606_0606),
                }
            }
            f => return Err(format!("unsupported f_bits={f}")),
        };
        out.push(w);
    }
    Ok(out)
}

/// Decode `nvals` values from one ring's words into code values `q`.
/// `words` holds `W_c` coarse words followed by `W_f` fine words.
///
/// On aarch64 the per-step arithmetic runs as NEON vectors across four
/// steps at a time; the window and fine extraction stay scalar. Both paths
/// perform the same wrapping `u32` operations per element.
pub fn decode_ring(words: &[u32], nvals: u32, ct: &Code) -> Result<Vec<u8>, String> {
    let (state, fine, ns) = prepare(words, nvals, ct)?;
    let mut out = vec![0u8; nvals as usize];
    if ns % 4 == 0 {
        // Safety: NEON is baseline on aarch64; `ns % 4 == 0` keeps every
        // four-step load and store inside `state`/`fine`/`out`.
        unsafe { decode_ring_neon(&state, fine.as_deref(), ns, ct, &mut out) };
    } else {
        decode_ring_scalar_into(&state, fine.as_deref(), ns, ct, &mut out);
    }
    Ok(out)
}

/// Validation plus the scalar window/fine extraction shared by both paths.
fn prepare(
    words: &[u32],
    nvals: u32,
    ct: &Code,
) -> Result<(Vec<u32>, Option<Vec<u32>>, u32), String> {
    let ns = nvals / ct.v;
    let (wc, wf) = ring_word_counts(ns, ct)?;
    if words.len() != wc + wf {
        return Err(format!(
            "{}: ring of {nvals} values expects {} + {} words, got {}",
            ct.name,
            wc,
            wf,
            words.len()
        ));
    }
    let state = extract_windows(&words[..wc], ns, ct.ks_c, ct.l);
    let fine = if ct.f_bits > 0 {
        Some(extract_fine_words(&words[wc..], ns, ct.f_bits)?)
    } else {
        None
    };
    Ok((state, fine, ns))
}

/// Scalar reference core; also the fallback off aarch64 and for rings whose
/// step count is not a multiple of four.
fn decode_ring_scalar_into(
    state: &[u32],
    fine: Option<&[u32]>,
    ns: u32,
    ct: &Code,
    out: &mut [u8],
) {
    for t in 0..ns as usize {
        let a = state[t].wrapping_mul(K0[t & 3]);
        let b = state[t].wrapping_mul(K1[t & 3]);
        for qi in 0..(ct.v / 4) as usize {
            let cw = match ct.family {
                Family::V16Lin => (a >> (2 * qi)) & 0x0303_0303,
                Family::V16Tern => {
                    let s = a.wrapping_sub((a >> 1) & 0x5555_5555);
                    (s >> (2 * qi)) & 0x0303_0303
                }
                Family::U4V8 => {
                    if qi == 0 {
                        a & 0x0F0F_0F0F
                    } else {
                        (a >> 4) & 0x0F0F_0F0F
                    }
                }
                Family::Q2 => {
                    let x = if qi == 0 { a } else { b };
                    x.wrapping_sub(15u32.wrapping_mul((x >> 4) & 0x0F0F_0F0F))
                }
                Family::Q3 => a
                    .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                    .wrapping_add(b & 0x0F0F_0F0F),
                Family::Q4 => a
                    .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                    .wrapping_add(b.wrapping_sub(15u32.wrapping_mul((b >> 4) & 0x0F0F_0F0F))),
            };
            for e in 0..4 {
                let cv = (cw >> (8 * e)) & 0xFF;
                let qv = match fine {
                    Some(f) => {
                        let fv = (f[t] >> (8 * e)) & 0xFF;
                        ct.sc * cv + ct.delta * fv
                    }
                    None => cv,
                };
                out[t * ct.v as usize + 4 * qi + e] = qv as u8;
            }
        }
    }
}

/// Scalar reference of the whole ring decode, for the SIMD parity test.
#[cfg(test)]
fn decode_ring_scalar(words: &[u32], nvals: u32, ct: &Code) -> Vec<u8> {
    let (state, fine, ns) = prepare(words, nvals, ct).unwrap();
    let mut out = vec![0u8; nvals as usize];
    decode_ring_scalar_into(&state, fine.as_deref(), ns, ct, &mut out);
    out
}

/// NEON ring decode: four steps per vector. Each vector lane is one step,
/// so the wrapping multiplies and the family extraction are lane-wise; the
/// four coarse values of a quad are then packed back into one word per step
/// (`qv0 | qv1<<8 | qv2<<16 | qv3<<24`) and stored contiguously.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn decode_ring_neon(
    state: &[u32],
    fine: Option<&[u32]>,
    ns: u32,
    ct: &Code,
    out: &mut [u8],
) {
    use std::arch::aarch64::*;
    let k0 = unsafe { vld1q_u32(K0.as_ptr()) };
    let k1 = unsafe { vld1q_u32(K1.as_ptr()) };
    let mask0f = vdupq_n_u32(0x0F0F_0F0F);
    let mask03 = vdupq_n_u32(0x0303_0303);
    let mask55 = vdupq_n_u32(0x5555_5555);
    let maskff = vdupq_n_u32(0xFF);
    let nq = (ct.v / 4) as usize;
    let v = ct.v as usize;
    for t in (0..ns as usize).step_by(4) {
        let states = unsafe { vld1q_u32(state.as_ptr().add(t)) };
        let a = vmulq_u32(states, k0);
        let b = vmulq_u32(states, k1);
        let fvec = match fine {
            Some(f) => unsafe { vld1q_u32(f.as_ptr().add(t)) },
            None => vdupq_n_u32(0),
        };
        let mut words: [uint32x4_t; 4] = [vdupq_n_u32(0); 4];
        for qi in 0..nq {
            let cw = match ct.family {
                Family::V16Lin => {
                    let shifted = match qi {
                        0 => a,
                        1 => vshrq_n_u32(a, 2),
                        2 => vshrq_n_u32(a, 4),
                        _ => vshrq_n_u32(a, 6),
                    };
                    vandq_u32(shifted, mask03)
                }
                Family::V16Tern => {
                    let s = vsubq_u32(a, vandq_u32(vshrq_n_u32(a, 1), mask55));
                    let shifted = match qi {
                        0 => s,
                        1 => vshrq_n_u32(s, 2),
                        2 => vshrq_n_u32(s, 4),
                        _ => vshrq_n_u32(s, 6),
                    };
                    vandq_u32(shifted, mask03)
                }
                Family::U4V8 => {
                    if qi == 0 {
                        vandq_u32(a, mask0f)
                    } else {
                        vandq_u32(vshrq_n_u32(a, 4), mask0f)
                    }
                }
                Family::Q2 => {
                    let x = if qi == 0 { a } else { b };
                    let nibbles = vandq_u32(vshrq_n_u32(x, 4), mask0f);
                    vsubq_u32(x, vmulq_n_u32(nibbles, 15))
                }
                Family::Q3 => {
                    let nibbles = vandq_u32(vshrq_n_u32(a, 4), mask0f);
                    let coarse = vsubq_u32(a, vmulq_n_u32(nibbles, 15));
                    vaddq_u32(coarse, vandq_u32(b, mask0f))
                }
                Family::Q4 => {
                    let na = vandq_u32(vshrq_n_u32(a, 4), mask0f);
                    let nb = vandq_u32(vshrq_n_u32(b, 4), mask0f);
                    let coarse_a = vsubq_u32(a, vmulq_n_u32(na, 15));
                    let coarse_b = vsubq_u32(b, vmulq_n_u32(nb, 15));
                    vaddq_u32(coarse_a, coarse_b)
                }
            };
            macro_rules! combine {
                ($cv:expr, $fv:expr) => {{
                    let cv = $cv;
                    if ct.f_bits > 0 {
                        let fv = $fv;
                        vaddq_u32(vmulq_n_u32(cv, ct.sc), vmulq_n_u32(fv, ct.delta))
                    } else {
                        cv
                    }
                }};
            }
            let qv = [
                combine!(vandq_u32(cw, maskff), vandq_u32(fvec, maskff)),
                combine!(
                    vandq_u32(vshrq_n_u32::<8>(cw), maskff),
                    vandq_u32(vshrq_n_u32::<8>(fvec), maskff)
                ),
                combine!(
                    vandq_u32(vshrq_n_u32::<16>(cw), maskff),
                    vandq_u32(vshrq_n_u32::<16>(fvec), maskff)
                ),
                combine!(
                    vandq_u32(vshrq_n_u32::<24>(cw), maskff),
                    vandq_u32(vshrq_n_u32::<24>(fvec), maskff)
                ),
            ];
            // One word per step: byte e holds coarse value e.
            let mut word = qv[0];
            word = vorrq_u32(word, vshlq_n_u32(qv[1], 8));
            word = vorrq_u32(word, vshlq_n_u32(qv[2], 16));
            word = vorrq_u32(word, vshlq_n_u32(qv[3], 24));
            words[qi] = word;
        }
        let ptr = unsafe { out.as_mut_ptr().add(t * v) };
        match v {
            4 => unsafe { vst1q_u32(ptr as *mut u32, words[0]) },
            8 => {
                // Two quads per step: widen lane pairs to u64 and place the
                // second quad's word in the high half.
                let lo0 = vmovl_u32(vget_low_u32(words[0]));
                let lo1 = vmovl_u32(vget_low_u32(words[1]));
                let hi0 = vmovl_u32(vget_high_u32(words[0]));
                let hi1 = vmovl_u32(vget_high_u32(words[1]));
                let lo = vorrq_u64(lo0, vshlq_n_u64(lo1, 32));
                let hi = vorrq_u64(hi0, vshlq_n_u64(hi1, 32));
                unsafe {
                    vst1q_u64(ptr as *mut u64, lo);
                    vst1q_u64(ptr.add(16) as *mut u64, hi);
                }
            }
            16 => {
                // Four quads per step: two u64 halves per lane pair, then
                // zip the halves so each step's 16 bytes are contiguous.
                for half in 0..2 {
                    let (w0, w1, w2, w3) = if half == 0 {
                        (
                            vmovl_u32(vget_low_u32(words[0])),
                            vmovl_u32(vget_low_u32(words[1])),
                            vmovl_u32(vget_low_u32(words[2])),
                            vmovl_u32(vget_low_u32(words[3])),
                        )
                    } else {
                        (
                            vmovl_u32(vget_high_u32(words[0])),
                            vmovl_u32(vget_high_u32(words[1])),
                            vmovl_u32(vget_high_u32(words[2])),
                            vmovl_u32(vget_high_u32(words[3])),
                        )
                    };
                    let lo = vorrq_u64(w0, vshlq_n_u64(w1, 32));
                    let hi = vorrq_u64(w2, vshlq_n_u64(w3, 32));
                    // ZIP1/ZIP2 interleave the low/high element pairs:
                    // one step's 16 bytes each.
                    let even = vzip1q_u64(lo, hi);
                    let odd = vzip2q_u64(lo, hi);
                    unsafe {
                        vst1q_u64(ptr.add(half * 32) as *mut u64, even);
                        vst1q_u64(ptr.add(half * 32 + 16) as *mut u64, odd);
                    }
                }
            }
            _ => unreachable!("V is 4, 8 or 16"),
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn decode_ring_neon(
    state: &[u32],
    fine: Option<&[u32]>,
    ns: u32,
    ct: &Code,
    out: &mut [u8],
) {
    decode_ring_scalar_into(state, fine, ns, ct, out);
}

/// True iff `nvals` is valid for `ct` and every coarse/fine pad bit is zero
/// (spec §3 pad-bit rules).
pub fn check_ring_pad_bits(words: &[u32], nvals: u32, ct: &Code) -> bool {
    if nvals == 0 || nvals > 256 || (nvals & 31) != 0 {
        return false;
    }
    if ct.v == 16 && (nvals % 64) != 0 {
        return false;
    }
    let ns = nvals / ct.v;
    if ns * ct.ks_c < ct.l || (ns % 4) != 0 {
        return false;
    }
    let (wc, wf) = match ring_word_counts(ns, ct) {
        Ok(x) => x,
        Err(_) => return false,
    };
    if words.len() != wc + wf {
        return false;
    }
    let cpad = 32 * wc as u32 - ns * ct.ks_c;
    if cpad > 0 && words[wc - 1] & ((1u32 << cpad) - 1) != 0 {
        return false;
    }
    if ct.f_bits == 1 && (ns % 8) == 4 {
        if words[wc + wf - 1] & 0xF0F0_F0F0 != 0 {
            return false;
        }
    } else if ct.f_bits == 3 && (ns % 8) == 4 {
        if (words[wc + wf - 2] | words[wc + wf - 1]) & 0xC0C0_C0C0 != 0 {
            return false;
        }
    }
    true
}

/// Words per table row of width `d` (spec §3 `packedrow` rules).
pub fn row_words(d: u32, ct: &Code) -> Result<usize, String> {
    let nfull = d / 256;
    let r = d % 256;
    if r == 0 {
        return Ok(nfull as usize * ct.words);
    }
    let (wc, wf) = ring_word_counts(r / ct.v, ct)?;
    Ok(nfull as usize * ct.words + wc + wf)
}

/// Decode one `packedrow` row of width `d`: `floor(d/256)` full 256-value
/// pieces of `W` words, then the tail ring.
pub fn packed_row_q(words: &[u32], d: u32, ct: &Code) -> Result<Vec<u8>, String> {
    let nfull = (d / 256) as usize;
    let r = d % 256;
    let mut q = Vec::with_capacity(d as usize);
    for i in 0..nfull {
        let piece = decode_ring(&words[i * ct.words..(i + 1) * ct.words], 256, ct)?;
        q.extend_from_slice(&piece);
    }
    if r > 0 {
        let tail = decode_ring(&words[nfull * ct.words..], r, ct)?;
        q.extend_from_slice(&tail);
    }
    Ok(q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codes::CODES;

    /// The NEON ring decode must produce exactly the scalar reference for
    /// every code and every valid ring geometry.
    #[test]
    fn neon_ring_matches_scalar_bit_exactly() {
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for ct in &CODES {
            for nvals in (32..=256).step_by(32) {
                if nvals % ct.v != 0 {
                    continue;
                }
                let ns = nvals / ct.v;
                if ns % 4 != 0 || ns * ct.ks_c < ct.l {
                    continue;
                }
                if ct.v == 16 && nvals % 64 != 0 {
                    continue;
                }
                let (wc, wf) = ring_word_counts(ns, ct).unwrap();
                let words: Vec<u32> = (0..wc + wf).map(|_| next()).collect();
                let scalar = decode_ring_scalar(&words, nvals, ct);
                let simd = decode_ring(&words, nvals, ct).unwrap();
                assert_eq!(scalar, simd, "{} nvals={nvals}", ct.name);
            }
        }
    }
}
