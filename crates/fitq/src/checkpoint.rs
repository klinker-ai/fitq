//! FITQ 2.0 checkpoint: open a sharded safetensors folder, verify the
//! container (signature, `weights_sha256`, shard/tensor/source-file hashes),
//! and decode tensors to original-basis FP32.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::codes;
use crate::decode;
use crate::dtype::{DType, FP4_E2M1, exact_to_f32, f8e8m0_to_f32};
use crate::manifest;
use crate::nodup::from_slice_no_dup;
use crate::rings;
use crate::safetensors_io::Shard;

#[derive(Debug, Clone, Copy)]
pub struct OpenOptions {
    /// Verify shard, per-tensor and `meta.source_files` SHA-256 digests.
    /// The manifest signature and `weights_sha256` are always verified.
    pub verify_hashes: bool,
    pub allow_partial: bool,
    pub allow_trim: bool,
}

impl Default for OpenOptions {
    fn default() -> Self {
        OpenOptions {
            verify_hashes: true,
            allow_partial: false,
            allow_trim: false,
        }
    }
}

/// Whole-tensor decode result.
pub struct Decoded {
    pub kind: String,
    pub shape: Vec<usize>,
    /// Stored values: `q` code bytes for quantized kinds, raw bytes for
    /// `exact`, sign bits (0/1) for `signs`.
    pub stored: Vec<u8>,
    /// Rotated-basis FP32 (equal to `original_f32` for unrotated kinds).
    pub rotated_f32: Vec<f32>,
    /// Original-basis FP32, row-major in `shape`.
    pub original_f32: Vec<f32>,
}

/// Block-scaled exact tensor parameters (FORMAT.md §1.3.1 `block_float`).
#[derive(Debug, Clone, PartialEq)]
pub struct BlockFloat {
    /// `true` for `"fp4"` (two E2M1 elements per byte), `false` for `"fp8"`.
    pub fp4: bool,
    /// `[block_rows, block_cols]` in logical elements.
    pub block: [usize; 2],
    /// Name of the plain `exact` record holding the per-block scales.
    pub scale: String,
}

/// Parse and structurally check the `block_float` object of a record.
/// `Ok(None)` when the record has no `block_float` key.
fn block_float_of(rec: &Value) -> Result<Option<BlockFloat>, String> {
    let bf = match rec.get("block_float") {
        None => return Ok(None),
        Some(v) => v,
    };
    let obj = bf.as_object().ok_or("block_float is not an object")?;
    if obj.len() != 3
        || !obj.contains_key("format")
        || !obj.contains_key("block")
        || !obj.contains_key("scale")
    {
        return Err("block_float must have exactly the keys format/block/scale".to_string());
    }
    let fp4 = match obj["format"].as_str() {
        Some("fp8") => false,
        Some("fp4") => true,
        _ => return Err("block_float.format must be \"fp8\" or \"fp4\"".to_string()),
    };
    let dims = obj["block"]
        .as_array()
        .ok_or("block_float.block is not an array")?;
    if dims.len() != 2 {
        return Err("block_float.block must be [rows, cols]".to_string());
    }
    let mut block = [0usize; 2];
    for (i, d) in dims.iter().enumerate() {
        let v = d
            .as_u64()
            .ok_or("block_float.block dim is not an integer")? as usize;
        if v == 0 {
            return Err("block_float.block dims must be positive".to_string());
        }
        block[i] = v;
    }
    let scale = obj["scale"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("block_float.scale must be a non-empty tensor name")?
        .to_string();
    Ok(Some(BlockFloat { fp4, block, scale }))
}

pub struct Checkpoint {
    folder: PathBuf,
    root: Value,
    names: Vec<String>,
    shards: Vec<Shard>,
    pub weights_sha256: String,
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}

impl Checkpoint {
    pub fn open(folder: &Path, opts: OpenOptions) -> Result<Checkpoint, String> {
        let manifest_path = folder.join("fitq_manifest.json");
        let manifest_bytes = std::fs::read(&manifest_path)
            .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
        let root: Value = from_slice_no_dup(&manifest_bytes)
            .map_err(|e| format!("{}: invalid JSON: {e}", manifest_path.display()))?;
        if root["format"].as_str() != Some("FITQ") {
            return Err("manifest format is not \"FITQ\"".to_string());
        }
        if root["version"].as_u64() != Some(2) {
            return Err("manifest version is not 2 (legacy FITQ 1.0 is refused)".to_string());
        }
        let meta = &root["meta"];
        if meta.is_null() {
            return Err("manifest has no meta object".to_string());
        }
        if !meta["trim"].is_null() && !opts.allow_trim {
            return Err("meta.trim is not null: not a complete model (refused)".to_string());
        }
        if !meta["partial"].is_null() && !opts.allow_partial {
            return Err("meta.partial is not null: not a complete model (refused)".to_string());
        }
        if !meta["required_features"].is_null() && !meta["required_features"].is_array() {
            return Err("meta.required_features is not an array".to_string());
        }
        if let Some(features) = meta["required_features"].as_array() {
            for f in features {
                if f.as_str() != Some("exact_block_float") {
                    return Err(format!(
                        "meta.required_features asks for unknown feature {f}"
                    ));
                }
            }
        }
        for forbidden in ["sizes", "stats"] {
            if meta.get(forbidden).is_some() {
                return Err(format!("meta.{forbidden} is forbidden in container v2"));
            }
        }
        if let Some(a8) = meta.get("a8_block_size") {
            if !a8.is_null() {
                let v = a8
                    .as_u64()
                    .ok_or("meta.a8_block_size is not an integer or null")?;
                if v < 16 || !v.is_power_of_two() {
                    return Err("meta.a8_block_size must be null or a power of 2 >= 16".to_string());
                }
            }
        }

        // Manifest signature and layout-invariant digest are always checked.
        let signature = manifest::manifest_signature(&manifest_bytes)?;
        if meta["signature"].as_str() != Some(signature.as_str()) {
            return Err(format!(
                "meta.signature mismatch: stored {} != computed {signature}",
                meta["signature"]
            ));
        }
        let weights_sha256 =
            manifest::logical_weights_sha256_v2(&meta["tensor_sha256"], &root["tensors"])?;
        if meta["weights_sha256"].as_str() != Some(weights_sha256.as_str()) {
            return Err(format!(
                "meta.weights_sha256 mismatch: stored {} != computed {weights_sha256}",
                meta["weights_sha256"]
            ));
        }

        // Shards.
        let shard_descs = meta["shards"]
            .as_array()
            .ok_or("meta.shards is not an array")?;
        let mut shards = Vec::with_capacity(shard_descs.len());
        for (i, desc) in shard_descs.iter().enumerate() {
            let file = desc["file"]
                .as_str()
                .ok_or("meta.shards entry has no file")?;
            let path = folder.join(file);
            if opts.verify_hashes {
                let bytes = desc["bytes"]
                    .as_u64()
                    .ok_or("shard bytes is not an integer")?;
                let actual = std::fs::metadata(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?
                    .len();
                if actual != bytes {
                    return Err(format!("shard {file}: size {actual} != {bytes}"));
                }
                let got = sha256_file(&path)?;
                if desc["sha256"].as_str() != Some(got.as_str()) {
                    return Err(format!("shard {file}: sha256 mismatch ({got})"));
                }
            }
            shards.push(Shard::open(&path).map_err(|e| format!("shard #{i}: {e}"))?);
        }

        let mut cp = Checkpoint {
            folder: folder.to_path_buf(),
            root,
            names: Vec::new(),
            shards,
            weights_sha256,
        };
        cp.validate_records()?;
        if opts.verify_hashes {
            cp.verify_tensor_hashes()?;
            cp.verify_source_files()?;
        }
        Ok(cp)
    }

    /// Structural validation of every tensor record (spec §1.3 schemas).
    fn validate_records(&mut self) -> Result<(), String> {
        let tensors = self.root["tensors"]
            .as_object()
            .ok_or("manifest tensors is not an object")?;
        let mut names: Vec<String> = tensors.keys().cloned().collect();
        names.sort();
        for name in &names {
            let rec = &tensors[name];
            let kind = rec["kind"].as_str().ok_or("tensor record has no kind")?;
            if kind != "exact" && rec.get("block_float").is_some() {
                return Err(format!(
                    "tensor {name}: block_float is only valid on exact records"
                ));
            }
            let shape = rec["shape"]
                .as_array()
                .ok_or("tensor record has no shape")?
                .iter()
                .map(|d| {
                    d.as_u64()
                        .map(|d| d as usize)
                        .ok_or("shape dim is not an integer")
                })
                .collect::<Result<Vec<_>, _>>()?;
            for key in ["layer", "parts", "role", "shard"] {
                if rec.get(key).is_none() {
                    return Err(format!("tensor {name}: missing key {key}"));
                }
            }
            let parts = rec["parts"].as_object().ok_or("parts is not an object")?;
            match kind {
                "packed" | "plain8" => {
                    if shape.len() != 2 || shape[0] % 16 != 0 || shape[1] % 16 != 0 {
                        return Err(format!(
                            "tensor {name}: {kind} shape must be [N, K] multiples of 16"
                        ));
                    }
                    let rot_in = rec["rot_in"].as_u64().ok_or("rot_in missing")?;
                    let rot_out = rec["rot_out"].as_u64().ok_or("rot_out missing")?;
                    if !rot_in.is_power_of_two() || !rot_out.is_power_of_two() {
                        return Err(format!("tensor {name}: rot_in/rot_out must be powers of 2"));
                    }
                    if (rot_in > 1) != rec["sign_in"].is_string() {
                        return Err(format!(
                            "tensor {name}: sign_in must be non-null iff rot_in > 1"
                        ));
                    }
                    if !parts.contains_key("s_row")
                        || !parts.contains_key(if kind == "packed" { "streams" } else { "u8" })
                    {
                        return Err(format!("tensor {name}: missing s_row or data part"));
                    }
                    if (rot_out > 1) != parts.contains_key("out_signs") {
                        return Err(format!(
                            "tensor {name}: out_signs part must exist iff rot_out > 1"
                        ));
                    }
                    if kind == "packed" {
                        let code = rec["code"].as_str().ok_or("packed record has no code")?;
                        codes::by_name(code).ok_or_else(|| {
                            format!("tensor {name}: code {code} is not in the v2 fq ladder")
                        })?;
                        if rec["tile_order"].as_str() != Some("input_major") {
                            return Err(format!("tensor {name}: tile_order must be input_major"));
                        }
                        if rec.get("unit").is_none() {
                            return Err(format!("tensor {name}: packed record has no unit"));
                        }
                        if shape[1] as u64 % rot_in != 0 || shape[0] as u64 % rot_out != 0 {
                            return Err(format!(
                                "tensor {name}: rotation does not divide the shape"
                            ));
                        }
                    }
                }
                "int8row" => {
                    if shape.len() != 2 || !parts.contains_key("scale") || !parts.contains_key("u8")
                    {
                        return Err(format!("tensor {name}: bad int8row record"));
                    }
                }
                "packedrow" => {
                    if shape.len() != 2 || shape[1] % 32 != 0 {
                        return Err(format!(
                            "tensor {name}: packedrow d must be a multiple of 32"
                        ));
                    }
                    let code = rec["code"].as_str().ok_or("packedrow record has no code")?;
                    let ct = codes::by_name(code).ok_or_else(|| {
                        format!("tensor {name}: code {code} is not in the v2 fq ladder")
                    })?;
                    if ct.v == 16 && shape[1] % 64 != 0 {
                        return Err(format!(
                            "tensor {name}: V=16 packedrow d must be a multiple of 64"
                        ));
                    }
                    if !parts.contains_key("scale") || !parts.contains_key("streams") {
                        return Err(format!(
                            "tensor {name}: packedrow missing scale/streams parts"
                        ));
                    }
                }
                "exact" => {
                    let dtype: DType = rec["dtype"]
                        .as_str()
                        .ok_or("exact record has no dtype")?
                        .parse()?;
                    if !parts.contains_key("data") {
                        return Err(format!("tensor {name}: exact record has no data part"));
                    }
                    if let Some(bf) =
                        block_float_of(rec).map_err(|e| format!("tensor {name}: {e}"))?
                    {
                        if shape.len() != 2 {
                            return Err(format!(
                                "tensor {name}: block_float weight must be 2-D [N, S]"
                            ));
                        }
                        match (bf.fp4, dtype) {
                            (false, DType::F8E4M3 | DType::F8E5M2) => {}
                            (true, DType::U8 | DType::I8) => {}
                            _ => {
                                return Err(format!(
                                    "tensor {name}: block_float format/dtype combination not allowed"
                                ));
                            }
                        }
                    }
                }
                "signs" => {
                    let n = rec["n"].as_u64().ok_or("signs record has no n")?;
                    let block = rec["block"].as_u64().ok_or("signs record has no block")?;
                    if n == 0 || !block.is_power_of_two() || n % block != 0 {
                        return Err(format!("tensor {name}: bad signs n/block"));
                    }
                    if shape.as_slice() != [n as usize] || !parts.contains_key("bits") {
                        return Err(format!("tensor {name}: bad signs shape/parts"));
                    }
                }
                other => return Err(format!("tensor {name}: retired/unknown kind {other}")),
            }
        }
        // §1.3.1 cross-record rules for block_float.
        let has_block_float = names
            .iter()
            .any(|n| tensors[n].get("block_float").is_some());
        let feature_declared = self.root["meta"]["required_features"]
            .as_array()
            .is_some_and(|fs| fs.iter().any(|f| f.as_str() == Some("exact_block_float")));
        if feature_declared != has_block_float {
            return Err(
                "meta.required_features must list \"exact_block_float\" iff a record has block_float"
                    .to_string(),
            );
        }
        let mut scale_users: HashMap<String, &str> = HashMap::new();
        for name in &names {
            let rec = &tensors[name];
            let Some(bf) = block_float_of(rec)? else {
                continue;
            };
            let srec = tensors
                .get(bf.scale.as_str())
                .ok_or_else(|| format!("tensor {name}: scale record {} not found", bf.scale))?;
            if srec["kind"].as_str() != Some("exact") || srec.get("block_float").is_some() {
                return Err(format!(
                    "tensor {name}: scale {} must be a plain exact record",
                    bf.scale
                ));
            }
            let sdtype: DType = srec["dtype"]
                .as_str()
                .ok_or("scale record has no dtype")?
                .parse()?;
            if !matches!(
                sdtype,
                DType::F8E8M0 | DType::U8 | DType::F32 | DType::F16 | DType::Bf16
            ) {
                return Err(format!(
                    "tensor {name}: scale {} has disallowed dtype {}",
                    bf.scale, srec["dtype"]
                ));
            }
            if srec["role"] != rec["role"] || srec["layer"] != rec["layer"] {
                return Err(format!(
                    "tensor {name}: scale {} must have the same role and layer",
                    bf.scale
                ));
            }
            let shape = rec["shape"].as_array().unwrap();
            let n = shape[0].as_u64().unwrap() as usize;
            let s = shape[1].as_u64().unwrap() as usize;
            let k = if bf.fp4 { 2 * s } else { s };
            let grid = n.div_ceil(bf.block[0]) * k.div_ceil(bf.block[1]);
            let scount: usize = srec["shape"]
                .as_array()
                .ok_or("scale record has no shape")?
                .iter()
                .map(|d| {
                    d.as_u64()
                        .map(|d| d as usize)
                        .ok_or("scale shape dim is not an integer")
                })
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .product();
            if scount != grid {
                return Err(format!(
                    "tensor {name}: scale {} has {scount} elements, expected {grid}",
                    bf.scale
                ));
            }
            if let Some(prev) = scale_users.insert(bf.scale.clone(), name) {
                return Err(format!(
                    "tensor {name}: scale {} is shared with tensor {prev}",
                    bf.scale
                ));
            }
        }
        self.names = names;
        Ok(())
    }

    /// The raw manifest record of a tensor.
    pub fn record(&self, name: &str) -> Result<&Value, String> {
        self.root["tensors"]
            .get(name)
            .ok_or_else(|| format!("unknown tensor {name}"))
    }

    fn shard_of(&self, rec: &Value) -> Result<&Shard, String> {
        let shard = rec["shard"]
            .as_u64()
            .ok_or("record shard is not an integer")? as usize;
        self.shards
            .get(shard)
            .ok_or_else(|| "shard index out of range".to_string())
    }

    fn part_bytes(&self, rec: &Value, pn: &str) -> Result<&[u8], String> {
        let st_name = rec["parts"][pn]
            .as_str()
            .ok_or_else(|| format!("part {pn} missing"))?;
        self.shard_of(rec)?.bytes(st_name)
    }

    fn part_u32s(&self, rec: &Value, pn: &str) -> Result<Vec<u32>, String> {
        let st_name = rec["parts"][pn].as_str().ok_or("part missing")?;
        self.shard_of(rec)?.u32s(st_name)
    }

    fn part_u8s(&self, rec: &Value, pn: &str) -> Result<Vec<u8>, String> {
        Ok(self.part_bytes(rec, pn)?.to_vec())
    }

    fn part_f32s(&self, rec: &Value, pn: &str) -> Result<Vec<f32>, String> {
        let st_name = rec["parts"][pn].as_str().ok_or("part missing")?;
        self.shard_of(rec)?.f32s(st_name)
    }

    fn part_f16s_f32(&self, rec: &Value, pn: &str) -> Result<Vec<f32>, String> {
        let st_name = rec["parts"][pn].as_str().ok_or("part missing")?;
        self.shard_of(rec)?.f16s_f32(st_name)
    }

    /// Sign vector of a `signs` tensor, by tensor name.
    fn signs_of(&self, name: &str) -> Result<Vec<u8>, String> {
        let rec = self.record(name)?;
        if rec["kind"].as_str() != Some("signs") {
            return Err(format!("{name} is not a signs tensor"));
        }
        let bits = self.part_u32s(rec, "bits")?;
        let n = rec["n"].as_u64().ok_or("signs record has no n")? as usize;
        let signs = decode::sign_bits(&bits, n);
        // Unused high bits must be zero.
        if n % 32 != 0 && bits.last().unwrap() >> (n % 32) != 0 {
            return Err(format!("tensor {name}: non-zero unused sign bits"));
        }
        Ok(signs)
    }

    fn verify_tensor_hashes(&self) -> Result<(), String> {
        let expected = self.root["meta"]["tensor_sha256"]
            .as_object()
            .ok_or("meta.tensor_sha256 is not an object")?;
        let tensors = self.root["tensors"].as_object().unwrap();
        if expected.len() != tensors.len() {
            return Err("meta.tensor_sha256 does not cover exactly the tensors".to_string());
        }
        for (name, rec) in tensors {
            let parts = rec["parts"].as_object().unwrap();
            let mut logical: Vec<&String> = parts.keys().collect();
            logical.sort();
            let mut h = Sha256::new();
            for pn in logical {
                h.update(self.part_bytes(rec, pn)?);
            }
            let got = hex::encode(h.finalize());
            let want = expected[name].as_str().unwrap_or("");
            if got != want {
                return Err(format!(
                    "tensor {name}: tensor_sha256 mismatch ({got} != {want})"
                ));
            }
        }
        Ok(())
    }

    fn verify_source_files(&self) -> Result<(), String> {
        let source_files = match self.root["meta"]["source_files"].as_object() {
            Some(sf) => sf,
            None => return Ok(()),
        };
        for (name, ent) in source_files {
            let valid_name = !name.is_empty()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
                && name != "."
                && name != ".."
                && name != "fitq_manifest.json"
                && !name.ends_with(".safetensors")
                && !name.ends_with(".safetensors.index.json")
                && !name.ends_with(".fitq");
            if !valid_name {
                return Err(format!("meta.source_files: illegal filename {name}"));
            }
            let path = self.folder.join(name);
            let bytes = std::fs::metadata(&path)
                .map_err(|e| format!("source file {name}: {e}"))?
                .len();
            if ent["bytes"].as_u64() != Some(bytes) {
                return Err(format!("source file {name}: size mismatch"));
            }
            let got = sha256_file(&path)?;
            if ent["sha256"].as_str() != Some(got.as_str()) {
                return Err(format!("source file {name}: sha256 mismatch"));
            }
        }
        Ok(())
    }

    pub fn tensor_count(&self) -> usize {
        self.names.len()
    }

    /// Tensor names, sorted.
    pub fn tensor_names(&self) -> &[String] {
        &self.names
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>, String> {
        let rec = self.record(name)?;
        Ok(rec["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap() as usize)
            .collect())
    }

    /// Decode one tensor: stored values, rotated-basis and original-basis FP32.
    pub fn decode(&self, name: &str) -> Result<Decoded, String> {
        let rec = self.record(name)?;
        let kind = rec["kind"].as_str().unwrap().to_string();
        let shape = self.shape(name)?;
        match kind.as_str() {
            "exact" => {
                let raw = self.part_bytes(rec, "data")?.to_vec();
                let dtype: DType = rec["dtype"].as_str().unwrap().parse()?;
                if let Some(bf) = block_float_of(rec)? {
                    return self.decode_block_float(rec, raw, dtype, bf, kind);
                }
                let v = exact_to_f32(dtype, &raw)?;
                Ok(Decoded {
                    kind,
                    shape,
                    stored: raw,
                    rotated_f32: v.clone(),
                    original_f32: v,
                })
            }
            "signs" => {
                let s = self.signs_of(name)?;
                let v: Vec<f32> = s.iter().map(|&b| if b != 0 { -1.0 } else { 1.0 }).collect();
                Ok(Decoded {
                    kind,
                    shape,
                    stored: s,
                    rotated_f32: v.clone(),
                    original_f32: v,
                })
            }
            "packed" | "plain8" => {
                let (rows, cols) = (shape[0], shape[1]);
                let rot_in = rec["rot_in"].as_u64().unwrap() as usize;
                let rot_out = rec["rot_out"].as_u64().unwrap() as usize;
                let srow = self.part_f32s(rec, "s_row")?;
                let sig_in = if rot_in > 1 {
                    Some(self.signs_of(rec["sign_in"].as_str().unwrap())?)
                } else {
                    None
                };
                let sig_out = if rot_out > 1 {
                    let raw = self.part_u32s(rec, "out_signs")?;
                    let bits = decode::sign_bits(&raw, rows);
                    if rows % 32 != 0 && raw.last().unwrap() >> (rows % 32) != 0 {
                        return Err(format!("tensor {name}: non-zero unused out_signs bits"));
                    }
                    Some(bits)
                } else {
                    None
                };
                // Decode in row chunks aligned to 16 rows and `rot_out` (as
                // reader2 does). Chunks are independent and no Hadamard block
                // crosses a chunk boundary, so parallel and sequential
                // results are bit-identical.
                let m = 16.max(rot_out);
                let rows_per = (1usize << 22) / cols.max(1);
                let step = m.max(rows_per / m * m);
                let ct = if kind == "packed" {
                    Some(codes::by_name(rec["code"].as_str().unwrap()).unwrap())
                } else {
                    None
                };
                let unit = if kind == "packed" {
                    Some(rec["unit"].as_f64().ok_or("unit is not a number")? as f32)
                } else {
                    None
                };
                let streams = if kind == "packed" {
                    Some(self.part_u32s(rec, "streams")?)
                } else {
                    None
                };
                let q_u8 = if kind == "plain8" {
                    Some(self.part_u8s(rec, "u8")?)
                } else {
                    None
                };
                let rt = rows / 16;
                let ct_cols = cols / 16;
                let chunks: Vec<(usize, usize)> = (0..rows)
                    .step_by(step)
                    .map(|lo| (lo, (lo + step).min(rows)))
                    .collect();
                let parts: Vec<(Vec<u8>, Vec<f32>, Vec<f32>)> = chunks
                    .par_iter()
                    .map(
                        |&(lo, hi)| -> Result<(Vec<u8>, Vec<f32>, Vec<f32>), String> {
                            let nrows = hi - lo;
                            let (q, rot) = match ct {
                                Some(ct) => {
                                    let w = ct.words;
                                    let streams = streams.as_ref().unwrap();
                                    // Input-major [K/16, N/16, W] on disk ->
                                    // row-major tiles of this chunk.
                                    let mut q_tiles = Vec::with_capacity(nrows * cols);
                                    for tr in lo / 16..hi / 16 {
                                        for tc in 0..ct_cols {
                                            let base = (tc * rt + tr) * w;
                                            q_tiles.extend_from_slice(&rings::decode_ring(
                                                &streams[base..base + w],
                                                256,
                                                ct,
                                            )?);
                                        }
                                    }
                                    let q = decode::tiles_to_matrix(&q_tiles, nrows, cols);
                                    let rot =
                                        decode::q_to_weight(&q, ct, unit.unwrap(), &srow[lo..hi]);
                                    (q, rot)
                                }
                                None => {
                                    let all = q_u8.as_ref().unwrap();
                                    let q = all[lo * cols..hi * cols].to_vec();
                                    let rot: Vec<f32> = q
                                        .iter()
                                        .enumerate()
                                        .map(|(i, &qv)| (qv as f32 - 128.0) * srow[lo + i / cols])
                                        .collect();
                                    (q, rot)
                                }
                            };
                            let original = decode::unrotate(
                                &rot,
                                nrows,
                                cols,
                                sig_in.as_deref(),
                                rot_in,
                                sig_out.as_ref().map(|s| &s[lo..hi]),
                                rot_out,
                            );
                            Ok((q, rot, original))
                        },
                    )
                    .collect::<Result<_, String>>()?;
                let mut q_all = Vec::with_capacity(rows * cols);
                let mut rot_all = Vec::with_capacity(rows * cols);
                let mut orig_all = Vec::with_capacity(rows * cols);
                for (q, rot, orig) in parts {
                    q_all.extend_from_slice(&q);
                    rot_all.extend_from_slice(&rot);
                    orig_all.extend_from_slice(&orig);
                }
                Ok(Decoded {
                    kind,
                    shape,
                    stored: q_all,
                    rotated_f32: rot_all,
                    original_f32: orig_all,
                })
            }
            "int8row" => {
                let (rows, cols) = (shape[0], shape[1]);
                let scale = self.part_f16s_f32(rec, "scale")?;
                let q = self.part_u8s(rec, "u8")?;
                let step = ((1usize << 22) / cols.max(1)).max(1);
                let chunks: Vec<(usize, usize)> = (0..rows)
                    .step_by(step)
                    .map(|lo| (lo, (lo + step).min(rows)))
                    .collect();
                let parts: Vec<(Vec<u8>, Vec<f32>)> = chunks
                    .par_iter()
                    .map(|&(lo, hi)| {
                        let qq = q[lo * cols..hi * cols].to_vec();
                        let v: Vec<f32> = qq
                            .iter()
                            .enumerate()
                            .map(|(i, &qv)| (qv as f32 - 128.0) * scale[lo + i / cols])
                            .collect();
                        (qq, v)
                    })
                    .collect();
                let mut q_all = Vec::with_capacity(rows * cols);
                let mut v_all = Vec::with_capacity(rows * cols);
                for (qq, v) in parts {
                    q_all.extend_from_slice(&qq);
                    v_all.extend_from_slice(&v);
                }
                Ok(Decoded {
                    kind,
                    shape,
                    stored: q_all,
                    rotated_f32: v_all.clone(),
                    original_f32: v_all,
                })
            }
            "packedrow" => {
                let (rows, d) = (shape[0], shape[1] as u32);
                let ct = codes::by_name(rec["code"].as_str().unwrap()).unwrap();
                let unit = rec["unit"].as_f64().ok_or("unit is not a number")? as f32;
                let scale = self.part_f16s_f32(rec, "scale")?;
                let streams = self.part_u32s(rec, "streams")?;
                let rw = rings::row_words(d, ct)?;
                if streams.len() != rows * rw {
                    return Err(format!(
                        "tensor {name}: streams has {} words, expected {}",
                        streams.len(),
                        rows * rw
                    ));
                }
                let step = ((1usize << 22) / d as usize).max(1);
                let chunks: Vec<(usize, usize)> = (0..rows)
                    .step_by(step)
                    .map(|lo| (lo, (lo + step).min(rows)))
                    .collect();
                let parts: Vec<(Vec<u8>, Vec<f32>)> = chunks
                    .par_iter()
                    .map(|&(lo, hi)| -> Result<(Vec<u8>, Vec<f32>), String> {
                        let mut q = Vec::with_capacity((hi - lo) * d as usize);
                        for r in lo..hi {
                            q.extend_from_slice(&rings::packed_row_q(
                                &streams[r * rw..(r + 1) * rw],
                                d,
                                ct,
                            )?);
                        }
                        let v = decode::q_to_weight(&q, ct, unit, &scale[lo..hi]);
                        Ok((q, v))
                    })
                    .collect::<Result<_, String>>()?;
                let mut q_all = Vec::with_capacity(rows * d as usize);
                let mut v_all = Vec::with_capacity(rows * d as usize);
                for (q, v) in parts {
                    q_all.extend_from_slice(&q);
                    v_all.extend_from_slice(&v);
                }
                Ok(Decoded {
                    kind,
                    shape,
                    stored: q_all,
                    rotated_f32: v_all.clone(),
                    original_f32: v_all,
                })
            }
            other => Err(format!("tensor {name}: cannot decode kind {other}")),
        }
    }

    /// Decode a block-scaled exact tensor (FORMAT.md §1.3.1):
    /// `w[r,c] = fp32(element[r,c]) * fp32(scale[r/br, c/bc])`, one FP32
    /// multiplication; non-finite elements, scales or products are refused.
    fn decode_block_float(
        &self,
        rec: &Value,
        raw: Vec<u8>,
        dtype: DType,
        bf: BlockFloat,
        kind: String,
    ) -> Result<Decoded, String> {
        let name = rec["parts"]["data"].as_str().unwrap_or("?");
        let shape = rec["shape"].as_array().unwrap();
        let (n, s) = (
            shape[0].as_u64().unwrap() as usize,
            shape[1].as_u64().unwrap() as usize,
        );
        let k = if bf.fp4 { 2 * s } else { s };
        if raw.len() != n * s {
            return Err(format!("tensor {name}: stored byte length mismatch"));
        }
        // Elements to FP32; fp4 expands two E2M1 nibbles per byte, the even
        // (left) column in the LOW nibble.
        let elems: Vec<f32> = if bf.fp4 {
            let mut e = Vec::with_capacity(n * k);
            for &b in &raw {
                e.push(FP4_E2M1[(b & 15) as usize]);
                e.push(FP4_E2M1[(b >> 4) as usize]);
            }
            e
        } else {
            exact_to_f32(dtype, &raw)?
        };
        if elems.iter().any(|e| !e.is_finite()) {
            return Err(format!("tensor {name}: non-finite block_float element"));
        }
        // Scales: F8_E8M0 and U8 bytes both mean 2^(b-127) (255 is NaN and
        // refused below); other dtypes decode as plain exact values.
        let srec = self.record(&bf.scale)?;
        let sraw = self.part_bytes(srec, "data")?;
        let sdtype: DType = srec["dtype"].as_str().unwrap().parse()?;
        let scales: Vec<f32> = if matches!(sdtype, DType::F8E8M0 | DType::U8) {
            sraw.iter().map(|&b| f8e8m0_to_f32(b)).collect()
        } else {
            exact_to_f32(sdtype, sraw)?
        };
        if scales.iter().any(|s| !s.is_finite()) {
            return Err(format!("tensor {name}: non-finite block_float scale"));
        }
        let grid_c = k.div_ceil(bf.block[1]);
        if scales.len() != n.div_ceil(bf.block[0]) * grid_c {
            return Err(format!("tensor {name}: scale element count mismatch"));
        }
        // Compose in row chunks (independent, so parallel is bit-identical).
        let rows_per = ((1usize << 22) / k.max(1)).max(1);
        let chunks: Vec<(usize, usize)> = (0..n)
            .step_by(rows_per)
            .map(|lo| (lo, (lo + rows_per).min(n)))
            .collect();
        let parts: Vec<Vec<f32>> = chunks
            .par_iter()
            .map(|&(lo, hi)| -> Result<Vec<f32>, String> {
                let mut v = vec![0f32; (hi - lo) * k];
                for r in lo..hi {
                    let srow = (r / bf.block[0]) * grid_c;
                    for c in 0..k {
                        let p = elems[r * k + c] * scales[srow + c / bf.block[1]];
                        if !p.is_finite() {
                            return Err(format!(
                                "tensor {name}: non-finite block_float product at [{r},{c}]"
                            ));
                        }
                        v[(r - lo) * k + c] = p;
                    }
                }
                Ok(v)
            })
            .collect::<Result<_, String>>()?;
        let mut v = Vec::with_capacity(n * k);
        for part in parts {
            v.extend_from_slice(&part);
        }
        Ok(Decoded {
            kind,
            shape: vec![n, k],
            stored: raw,
            rotated_f32: v.clone(),
            original_f32: v,
        })
    }
}
