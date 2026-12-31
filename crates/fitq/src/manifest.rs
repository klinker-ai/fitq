//! `fitq_manifest.json` records and the layout-invariant, float-free v2
//! `weights_sha256` (spec §1.2).

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::canon::canon;

/// Layout-invariant digest over `{"tensor_sha256": ..., "tensors": ...}`.
///
/// Physical layout keys `parts` and `shard` are dropped from every tensor
/// record; a numeric `unit` becomes the 8-character lowercase big-endian
/// IEEE-754 binary32 hex string of its f32 rounding. Re-sharding a checkpoint
/// therefore preserves the digest.
pub fn logical_weights_sha256_v2(tensor_sha256: &Value, tensors: &Value) -> Result<String, String> {
    let tensors = tensors.as_object().ok_or("tensors is not an object")?;
    let mut logical = Map::new();
    for (name, rec) in tensors {
        let rec = rec.as_object().ok_or("tensor record is not an object")?;
        let mut ent = Map::new();
        for (k, v) in rec {
            if k == "parts" || k == "shard" {
                continue;
            }
            if k == "unit" && v.is_number() {
                let fv = v.as_f64().ok_or("unit is not a number")?;
                if !fv.is_finite() {
                    return Err(format!("non-finite unit: {fv}"));
                }
                ent.insert(
                    k.clone(),
                    Value::String(format!("{:08x}", (fv as f32).to_bits())),
                );
            } else {
                ent.insert(k.clone(), v.clone());
            }
        }
        logical.insert(name.clone(), Value::Object(ent));
    }
    let mut preimage = Map::new();
    preimage.insert("tensor_sha256".to_string(), tensor_sha256.clone());
    preimage.insert("tensors".to_string(), Value::Object(logical));
    let text = canon(&Value::Object(preimage))?;
    Ok(hex::encode(Sha256::digest(text.as_bytes())))
}

/// SHA-256 of the stored canonical manifest bytes with the 64 hex characters
/// of `meta.signature` replaced by ASCII `'0'` (spec §1.2).
pub fn manifest_signature(manifest_bytes: &[u8]) -> Result<String, String> {
    let text = std::str::from_utf8(manifest_bytes)
        .map_err(|_| "manifest is not UTF-8")?
        .to_string();
    let marker = "\"signature\":\"";
    let start = text.find(marker).ok_or("manifest has no meta.signature")? + marker.len();
    let hex = &text[start..];
    if hex.len() < 64
        || !hex[..64]
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        || hex.as_bytes()[64] != b'"'
    {
        return Err("meta.signature is not 64 lowercase hex digits".to_string());
    }
    let mut zeroed = text.into_bytes();
    zeroed[start..start + 64].fill(b'0');
    Ok(hex::encode(Sha256::digest(&zeroed)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Normative v2 weights_sha256 test vector (spec §1.2).
    #[test]
    fn normative_weights_sha256_vector() {
        let tensor_sha256 = json!({
            "L0.in.q": "11".repeat(32),
            "model.layers.0.self_attn.q_proj.weight": "22".repeat(32),
        });
        let tensors = json!({
            "L0.in.q": {
                "kind": "signs", "layer": 0, "role": "signs",
                "shape": [16], "n": 16, "block": 16,
            },
            "model.layers.0.self_attn.q_proj.weight": {
                "kind": "packed", "layer": 0, "role": "attn",
                "shape": [16, 16], "code": "fq0p5", "effort": "1x",
                "rot_in": 16, "rot_out": 1, "sign_in": "L0.in.q",
                "tile_order": "input_major",
                "unit": 0.7529288530349731f64,
            },
        });
        let got = logical_weights_sha256_v2(&tensor_sha256, &tensors).unwrap();
        assert_eq!(
            got,
            "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"
        );
    }

    /// Physical layout keys do not change the digest (re-sharding invariance).
    #[test]
    fn layout_keys_are_ignored() {
        let ts = json!({"t": "11".repeat(32)});
        let plain = json!({"t": {"kind": "signs", "n": 16, "block": 16, "shape": [16], "layer": 0, "role": "signs"}});
        let physical = json!({"t": {
            "kind": "signs", "n": 16, "block": 16, "shape": [16], "layer": 0, "role": "signs",
            "parts": {"bits": "t.signs"}, "shard": 0,
        }});
        assert_eq!(
            logical_weights_sha256_v2(&ts, &plain).unwrap(),
            logical_weights_sha256_v2(&ts, &physical).unwrap()
        );
    }

    #[test]
    fn signature_zeroing() {
        let manifest = format!(
            r#"{{"format":"FITQ","meta":{{"signature":"{}"}},"version":2}}"#,
            "ab".repeat(32)
        );
        let zeroed = manifest.replace(&"ab".repeat(32), &"0".repeat(64));
        let expected = hex::encode(Sha256::digest(zeroed.as_bytes()));
        assert_eq!(manifest_signature(manifest.as_bytes()).unwrap(), expected);
    }
}
