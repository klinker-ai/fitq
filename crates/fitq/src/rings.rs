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
pub fn decode_ring(words: &[u32], nvals: u32, ct: &Code) -> Result<Vec<u8>, String> {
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
    let mut q = Vec::with_capacity(nvals as usize);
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
                    .wrapping_add(
                        b.wrapping_sub(15u32.wrapping_mul((b >> 4) & 0x0F0F_0F0F)),
                    ),
            };
            for e in 0..4 {
                let cv = (cw >> (8 * e)) & 0xFF;
                let qv = match &fine {
                    Some(f) => {
                        let fv = (f[t] >> (8 * e)) & 0xFF;
                        ct.sc * cv + ct.delta * fv
                    }
                    None => cv,
                };
                q.push(qv as u8);
            }
        }
    }
    debug_assert_eq!(q.len(), nvals as usize);
    Ok(q)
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
