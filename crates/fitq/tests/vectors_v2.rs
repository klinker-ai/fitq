//! Conformance gate against the official `vectors_v2` checkpoints and their
//! `fitq-golden/1` expectations (single- and multi-shard).
//!
//! Set `FITQ_VECTORS` to the `vectors_v2` directory (single/, sharded/ and
//! EXPECTED.json inside). Rotated-basis values must match bit-exactly; the
//! original basis follows FORMAT.md §7.4: bit-exact when the digest matches,
//! otherwise the rowwise `2^-22 * max|ref row|` margin against the stored
//! base64 reference.

use std::path::{Path, PathBuf};

use fitq::{Checkpoint, OpenOptions};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn vectors_dir() -> PathBuf {
    // Committed synthetic checkpoints; FITQ_VECTORS overrides the location.
    std::env::var_os("FITQ_VECTORS")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors_v2"))
}

fn f32_sha256(v: &[f32]) -> String {
    let mut h = Sha256::new();
    for &x in v {
        h.update(x.to_le_bytes());
    }
    hex::encode(h.finalize())
}

/// Parse a `jnum` value (number or "nan"/"inf"/"-inf") to f32 bits.
fn jnum_bits(v: &Value) -> u32 {
    match v {
        Value::String(s) => match s.as_str() {
            "nan" => f32::NAN.to_bits(),
            "inf" => f32::INFINITY.to_bits(),
            "-inf" => f32::NEG_INFINITY.to_bits(),
            other => panic!("bad jnum string {other}"),
        },
        Value::Number(n) => (n.as_f64().unwrap() as f32).to_bits(),
        other => panic!("bad jnum value {other}"),
    }
}

fn same_bits(expected: &Value, actual: &[f32]) -> bool {
    let exp = expected.as_array().unwrap();
    exp.len() <= actual.len()
        && exp.iter().zip(actual.iter()).all(|(e, &a)| {
            let ev = f32::from_bits(jnum_bits(e));
            ev.to_bits() == a.to_bits() || (ev.is_nan() && a.is_nan())
        })
}

/// FORMAT.md §7.4 rowwise rule: per row, max|a-ref| <= 2^-22 * max|ref|;
/// an all-zero reference row must match exactly. All values finite.
fn rowwise_ok(a: &[f32], ref_: &[f32], rows: usize, cols: usize) -> Result<bool, String> {
    if a.len() != rows * cols || ref_.len() != rows * cols {
        return Err("shape mismatch".to_string());
    }
    if !a.iter().all(|v| v.is_finite()) || !ref_.iter().all(|v| v.is_finite()) {
        return Ok(false);
    }
    for r in 0..rows {
        let (ar, rr) = (
            &a[r * cols..(r + 1) * cols],
            &ref_[r * cols..(r + 1) * cols],
        );
        let d = ar
            .iter()
            .zip(rr)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let m = rr.iter().fold(0f32, |acc, &v| acc.max(v.abs()));
        if m == 0.0 {
            if d > 0.0 {
                return Ok(false);
            }
        } else if d > 2f32.powi(-22) * m {
            return Ok(false);
        }
    }
    Ok(true)
}

fn b64_decode(s: &str) -> Vec<u8> {
    // Minimal base64 decoder (standard alphabet, with padding).
    fn val(b: u8) -> u32 {
        match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a') as u32 + 26,
            b'0'..=b'9' => (b - b'0') as u32 + 52,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    }
    let bytes: Vec<u8> = s.bytes().filter(|&b| b != b'=').collect();
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks(4) {
        let mut acc = 0u32;
        for &b in chunk {
            acc = (acc << 6) | val(b);
        }
        acc <<= 6 * (4 - chunk.len());
        out.push((acc >> 16) as u8);
        if chunk.len() > 2 {
            out.push((acc >> 8) as u8);
        }
        if chunk.len() > 3 {
            out.push(acc as u8);
        }
    }
    out
}

fn check_folder(dir: &Path, entry: &Value) {
    let cp = Checkpoint::open(dir, OpenOptions::default())
        .unwrap_or_else(|e| panic!("{}: open failed: {e}", dir.display()));
    assert_eq!(
        cp.weights_sha256,
        entry["weights_sha256"].as_str().unwrap(),
        "{}: weights_sha256",
        dir.display()
    );

    // Shard descriptors from the golden file.
    for shard in entry["shards"].as_array().unwrap() {
        let path = dir.join(shard["file"].as_str().unwrap());
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(
            bytes.len() as u64,
            shard["bytes"].as_u64().unwrap(),
            "shard size"
        );
        assert_eq!(
            hex::encode(Sha256::digest(&bytes)),
            shard["sha256"].as_str().unwrap(),
            "shard sha256"
        );
    }

    let tensors = entry["tensors"].as_object().unwrap();
    assert_eq!(cp.tensor_count(), tensors.len(), "tensor count");
    for (name, golden) in tensors {
        let dec = cp
            .decode(name)
            .unwrap_or_else(|e| panic!("{name}: decode failed: {e}"));
        let kind = golden["kind"].as_str().unwrap();
        assert_eq!(dec.kind, kind, "{name}: kind");
        match kind {
            "packed" | "plain8" => {
                assert_eq!(
                    dec.shape,
                    golden["shape"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|d| d.as_u64().unwrap() as usize)
                        .collect::<Vec<_>>(),
                    "{name}: shape"
                );
                // Rotated basis: bit-exact.
                assert_eq!(
                    f32_sha256(&dec.rotated_f32),
                    golden["rotated_f32_sha256"].as_str().unwrap(),
                    "{name}: rotated_f32_sha256"
                );
                assert!(
                    same_bits(&golden["first16_rotated"], &dec.rotated_f32),
                    "{name}: first16_rotated"
                );
                // Original basis: bit-exact, else rowwise margin vs base64.
                let orig_sha = f32_sha256(&dec.original_f32);
                if orig_sha == golden["orig_f32_sha256"].as_str().unwrap() {
                    assert!(
                        same_bits(&golden["first16_orig"], &dec.original_f32),
                        "{name}: first16_orig"
                    );
                } else {
                    let raw = b64_decode(golden["orig_f32_b64"].as_str().unwrap());
                    let exp: Vec<f32> = raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let (rows, cols) = (dec.shape[0], dec.shape[1]);
                    assert!(
                        rowwise_ok(&dec.original_f32, &exp, rows, cols).unwrap(),
                        "{name}: original basis outside the 2^-22 rowwise margin"
                    );
                }
            }
            "int8row" | "packedrow" => {
                assert_eq!(
                    golden["code"].as_str(),
                    cp.record(name).unwrap()["code"].as_str(),
                    "{name}: code"
                );
                assert_eq!(
                    f32_sha256(&dec.rotated_f32),
                    golden["values_f32_sha256"].as_str().unwrap(),
                    "{name}: values_f32_sha256"
                );
                assert!(
                    same_bits(&golden["first16"], &dec.rotated_f32),
                    "{name}: first16"
                );
            }
            "exact" => {
                assert_eq!(
                    hex::encode(Sha256::digest(&dec.stored)),
                    golden["raw_sha256"].as_str().unwrap(),
                    "{name}: raw_sha256"
                );
                // Block-scaled exact tensors (§1.3.1) also carry the decoded
                // logical-matrix digest and first values.
                if golden.get("values_f32_sha256").is_some() {
                    let rec = cp.record(name).unwrap();
                    let stored_shape = golden["shape"].as_array().unwrap();
                    let n = stored_shape[0].as_u64().unwrap() as usize;
                    let s = stored_shape[1].as_u64().unwrap() as usize;
                    let fp4 = rec["block_float"]["format"].as_str() == Some("fp4");
                    let k = if fp4 { 2 * s } else { s };
                    assert_eq!(dec.shape, vec![n, k], "{name}: logical shape");
                    assert_eq!(
                        f32_sha256(&dec.original_f32),
                        golden["values_f32_sha256"].as_str().unwrap(),
                        "{name}: values_f32_sha256"
                    );
                    assert!(
                        same_bits(&golden["first16"], &dec.original_f32),
                        "{name}: first16"
                    );
                }
            }
            "signs" => {
                assert_eq!(
                    hex::encode(Sha256::digest(&dec.stored)),
                    golden["neg_sha256"].as_str().unwrap(),
                    "{name}: neg_sha256"
                );
                let first16: Vec<f32> = dec.stored.iter().take(16).map(|&b| b as f32).collect();
                assert!(
                    same_bits(&golden["first16_neg"], &first16),
                    "{name}: first16_neg"
                );
                assert_eq!(golden["n"].as_u64().unwrap() as usize, dec.stored.len());
            }
            other => panic!("{name}: unexpected golden kind {other}"),
        }
    }
}

#[test]
fn vectors_v2_single_and_sharded() {
    let dir = vectors_dir();
    let expected: Value = serde_json::from_slice(
        &std::fs::read(dir.join("EXPECTED.json")).expect("read EXPECTED.json"),
    )
    .expect("parse EXPECTED.json");
    let files = expected["files"].as_object().unwrap();
    check_folder(&dir.join("single"), &files["single"]);
    check_folder(&dir.join("sharded"), &files["sharded"]);
    check_folder(&dir.join("block_float"), &files["block_float"]);
    // Layout invariance: identical logical tensors and digest.
    assert_eq!(
        files["single"]["weights_sha256"],
        files["sharded"]["weights_sha256"]
    );
}
