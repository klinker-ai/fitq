//! Negative tests for FORMAT.md §1.3.1 (`block_float`) and duplicate-key
//! rejection (#213): modified copies of the committed synthetic checkpoints,
//! re-signed so that only the rule under test can fail.

use std::path::{Path, PathBuf};

use fitq::safetensors_io::Shard;
use fitq::{Checkpoint, OpenOptions};
use serde_json::Value;

fn vectors_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors_v2")
}

fn copy_folder(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), dst.join(entry.file_name())).unwrap();
    }
}

fn temp_copy(folder: &str, name: &str) -> PathBuf {
    let dst = std::env::temp_dir().join(format!("fitq-bf-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dst);
    copy_folder(&vectors_dir().join(folder), &dst);
    dst
}

/// Apply `mutate` to the manifest, recompute `weights_sha256` and re-sign, so
/// that container-level checks pass and only the rule under test can fail.
fn mutate_and_resign(dir: &Path, mutate: impl FnOnce(&mut Value)) {
    let path = dir.join("fitq_manifest.json");
    let mut root: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    mutate(&mut root);
    let ws =
        fitq::manifest::logical_weights_sha256_v2(&root["meta"]["tensor_sha256"], &root["tensors"])
            .unwrap();
    root["meta"]["weights_sha256"] = Value::String(ws);
    root["meta"]["signature"] = Value::String("0".repeat(64));
    let sig = fitq::manifest::manifest_signature(&serde_json::to_vec(&root).unwrap()).unwrap();
    root["meta"]["signature"] = Value::String(sig);
    std::fs::write(&path, serde_json::to_vec(&root).unwrap()).unwrap();
}

fn open_err(dir: &Path) -> String {
    match Checkpoint::open(dir, OpenOptions::default()) {
        Ok(_) => panic!("{}: open unexpectedly succeeded", dir.display()),
        Err(e) => e,
    }
}

#[test]
fn duplicate_manifest_key_refused() {
    let dir = temp_copy("block_float", "dup-manifest");
    let path = dir.join("fitq_manifest.json");
    let text = std::fs::read_to_string(&path).unwrap();
    // A second "format" key at the top level, before signature verification.
    let dup = text.replacen('{', "{\"format\":\"FITQ\",", 1);
    std::fs::write(&path, dup).unwrap();
    let err = open_err(&dir);
    assert!(err.contains("duplicate key"), "unexpected error: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn duplicate_shard_tensor_name_refused() {
    let header = br#"{"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;
    let dir = std::env::temp_dir().join(format!("fitq-bf-{}-dup-shard", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("dup.safetensors");
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[1u8, 2u8]);
    std::fs::write(&path, bytes).unwrap();
    let err = match Shard::open(&path) {
        Ok(_) => panic!("duplicate shard tensor name unexpectedly accepted"),
        Err(e) => e,
    };
    assert!(err.contains("duplicate key"), "unexpected error: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn missing_required_feature_refused() {
    let dir = temp_copy("block_float", "no-feature");
    mutate_and_resign(&dir, |root| {
        root["meta"]
            .as_object_mut()
            .unwrap()
            .remove("required_features");
    });
    let err = open_err(&dir);
    assert!(err.contains("required_features"), "unexpected error: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unknown_required_feature_refused() {
    let dir = temp_copy("single", "unknown-feature");
    mutate_and_resign(&dir, |root| {
        root["meta"]["required_features"] = serde_json::json!(["nvfp4"]);
    });
    let err = open_err(&dir);
    assert!(err.contains("unknown feature"), "unexpected error: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn feature_without_block_float_refused() {
    let dir = temp_copy("single", "feature-without-bf");
    mutate_and_resign(&dir, |root| {
        root["meta"]["required_features"] = serde_json::json!(["exact_block_float"]);
    });
    let err = open_err(&dir);
    assert!(err.contains("iff"), "unexpected error: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scale_grid_mismatch_refused() {
    let dir = temp_copy("block_float", "grid-mismatch");
    mutate_and_resign(&dir, |root| {
        root["tensors"]["model.layers.0.a.weight"]["block_float"]["block"] =
            serde_json::json!([1, 1]);
    });
    let err = open_err(&dir);
    assert!(err.contains("expected"), "unexpected error: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_format_dtype_combo_refused() {
    let dir = temp_copy("block_float", "bad-combo");
    mutate_and_resign(&dir, |root| {
        root["tensors"]["model.layers.0.a.weight"]["dtype"] = Value::String("F32".to_string());
    });
    let err = open_err(&dir);
    assert!(err.contains("format/dtype"), "unexpected error: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shared_scale_refused() {
    let dir = temp_copy("block_float", "shared-scale");
    mutate_and_resign(&dir, |root| {
        let rec = root["tensors"]["model.layers.0.a.weight"].clone();
        root["tensors"]
            .as_object_mut()
            .unwrap()
            .insert("copy.weight".to_string(), rec);
        let hash = root["meta"]["tensor_sha256"]["model.layers.0.a.weight"].clone();
        root["meta"]["tensor_sha256"]
            .as_object_mut()
            .unwrap()
            .insert("copy.weight".to_string(), hash);
    });
    let err = open_err(&dir);
    assert!(err.contains("shared with"), "unexpected error: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Overwrite the first data byte of a tensor in the shard of a copied folder.
fn corrupt_first_byte(dir: &Path, shard_file: &str, tensor: &str, byte: u8) {
    let path = dir.join(shard_file);
    let mut bytes = std::fs::read(&path).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
    let start = header[tensor]["data_offsets"][0].as_u64().unwrap() as usize;
    bytes[8 + header_len + start] = byte;
    std::fs::write(&path, bytes).unwrap();
}

#[test]
fn non_finite_element_refused_at_decode() {
    let dir = temp_copy("block_float", "nan-element");
    // 0x7F is NaN in F8_E4M3.
    corrupt_first_byte(&dir, "model.safetensors", "model.layers.0.a.weight", 0x7F);
    let opts = OpenOptions {
        verify_hashes: false,
        ..OpenOptions::default()
    };
    let cp = Checkpoint::open(&dir, opts).unwrap();
    let err = match cp.decode("model.layers.0.a.weight") {
        Ok(_) => panic!("non-finite element unexpectedly decoded"),
        Err(e) => e,
    };
    assert!(err.contains("non-finite"), "unexpected error: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn non_finite_scale_refused_at_decode() {
    let dir = temp_copy("block_float", "nan-scale");
    // 255 is the refused E8M0 scale byte (NaN).
    corrupt_first_byte(&dir, "model.safetensors", "mtp.0.attn.wq.scale", 255);
    let opts = OpenOptions {
        verify_hashes: false,
        ..OpenOptions::default()
    };
    let cp = Checkpoint::open(&dir, opts).unwrap();
    let err = match cp.decode("mtp.0.attn.wq.weight") {
        Ok(_) => panic!("non-finite scale unexpectedly decoded"),
        Err(e) => e,
    };
    assert!(err.contains("non-finite"), "unexpected error: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}
