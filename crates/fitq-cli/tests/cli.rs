//! CLI integration tests against the committed synthetic vectors_v2
//! checkpoints. The binary is run as a subprocess (`CARGO_BIN_EXE_fitq`).

use std::path::{Path, PathBuf};
use std::process::Command;

use fitq::Checkpoint;
use fitq_cli::npy::read_npy_f32;

fn vectors_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../fitq/tests/vectors_v2")
        .canonicalize()
        .unwrap()
}

fn fitq() -> Command {
    Command::new(env!("CARGO_BIN_EXE_fitq"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fitq-cli-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn verify_passes_on_both_layouts() {
    for layout in ["single", "sharded"] {
        let out = fitq()
            .arg("verify")
            .arg(vectors_dir().join(layout))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "verify {layout} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("all checks passed"), "{stdout}");
        assert!(stdout.contains("weights_sha256: 7fdcae7b"), "{stdout}");
    }
}

#[test]
fn verify_refuses_a_non_fitq_folder() {
    let empty = temp_dir("empty");
    let out = fitq().arg("verify").arg(&empty).output().unwrap();
    assert!(!out.status.success(), "verify of an empty folder must fail");
}

#[test]
fn decode_all_writes_numpy_readable_files() {
    let single = vectors_dir().join("single");
    let out_dir = temp_dir("decode-all");
    let out = fitq()
        .arg("decode-all")
        .arg(&single)
        .arg(&out_dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "decode-all failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let cp = Checkpoint::open(&single, Default::default()).unwrap();
    let expected: Vec<String> = cp
        .tensor_names()
        .iter()
        .filter(|name| cp.record(name).unwrap()["kind"].as_str() != Some("signs"))
        .cloned()
        .collect();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&out_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    assert_eq!(files.len(), expected.len(), "npy file count");

    for name in &expected {
        let path = out_dir.join(format!("{name}.npy"));
        let bytes = std::fs::read(&path).unwrap();
        let (shape, values) = read_npy_f32(&bytes).unwrap();
        let dec = cp.decode(name).unwrap();
        assert_eq!(shape, dec.shape, "{name}: shape");
        assert_eq!(values.len(), dec.original_f32.len(), "{name}: length");
        for (i, (&a, &b)) in values.iter().zip(&dec.original_f32).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{name}: element {i}");
        }
    }
}

#[test]
fn decode_all_single_and_sharded_agree() {
    let single_out = temp_dir("single");
    let sharded_out = temp_dir("sharded");
    for (layout, out_dir) in [("single", &single_out), ("sharded", &sharded_out)] {
        let out = fitq()
            .arg("decode-all")
            .arg(vectors_dir().join(layout))
            .arg(out_dir)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "decode-all {layout}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let mut a: Vec<PathBuf> = std::fs::read_dir(&single_out)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    a.sort();
    let mut b: Vec<PathBuf> = std::fs::read_dir(&sharded_out)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    b.sort();
    assert_eq!(a.len(), b.len());
    for (pa, pb) in a.iter().zip(&b) {
        assert_eq!(pa.file_name(), pb.file_name(), "layout file mismatch");
        assert_eq!(
            std::fs::read(pa).unwrap(),
            std::fs::read(pb).unwrap(),
            "{}: single and sharded npy differ",
            pa.display()
        );
    }
}

#[test]
fn decode_writes_one_tensor() {
    let single = vectors_dir().join("single");
    let cp = Checkpoint::open(&single, Default::default()).unwrap();
    let name = cp
        .tensor_names()
        .iter()
        .find(|n| cp.record(n).unwrap()["kind"].as_str() == Some("packed"))
        .unwrap()
        .clone();
    let out_path = temp_dir("decode").join("one.npy");
    let out = fitq()
        .arg("decode")
        .arg(&single)
        .arg(&name)
        .arg("--out")
        .arg(&out_path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "decode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = std::fs::read(&out_path).unwrap();
    let (shape, values) = read_npy_f32(&bytes).unwrap();
    let dec = cp.decode(&name).unwrap();
    assert_eq!(shape, dec.shape);
    assert_eq!(values, dec.original_f32);
}
