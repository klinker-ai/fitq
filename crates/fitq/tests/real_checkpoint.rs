//! Parity gate against reader2 on a real FITQ 2.0 checkpoint.
//!
//! Environment:
//! - `FITQ_CHECKPOINT`: folder of a FITQ 2.0 checkpoint
//! - `FITQ_DECODED`: directory of reader2-decoded `<tensor>.npy` FP32 files
//!
//! Samples tensors (every 23rd, capped at 100M elements) and compares the
//! Rust decode against the reference `.npy`: bit-exact element count plus the
//! FORMAT.md §7.4 rowwise margin for the original basis.

use std::path::PathBuf;

use fitq::{Checkpoint, OpenOptions};

/// Minimal `.npy` v1/v2 reader for little-endian f4 C-order arrays.
fn load_npy_f32(path: &PathBuf) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(path).expect("read npy");
    assert_eq!(&bytes[..6], b"\x93NUMPY", "npy magic");
    let (major, header_len) = match bytes[6] {
        1 => (1, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        2 | 3 => (
            2,
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
        ),
        v => panic!("unsupported npy version {v}"),
    };
    let header_start = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&bytes[header_start..header_start + header_len]).unwrap();
    assert!(header.contains("'descr': '<f4'"), "npy dtype: {header}");
    assert!(
        header.contains("'fortran_order': False"),
        "npy order: {header}"
    );
    let shape_part = header.split("'shape':").nth(1).unwrap();
    let shape_str = shape_part.split(')').next().unwrap();
    let inner = shape_str.trim().trim_start_matches('(');
    let shape: Vec<usize> = inner
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let data = &bytes[header_start + header_len..];
    assert_eq!(data.len() % 4, 0);
    let values: Vec<f32> = data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (shape, values)
}

/// Returns (bit-exact elements, worst rowwise margin, ok).
fn compare(ours: &[f32], reference: &[f32], rows: usize, cols: usize) -> (usize, f64, bool) {
    assert_eq!(ours.len(), reference.len(), "length mismatch");
    let mut exact = 0;
    let mut worst = 0f64;
    let mut finite = true;
    for r in 0..rows.max(1) {
        let (a, b) = if rows <= 1 {
            (ours, reference)
        } else {
            (
                &ours[r * cols..(r + 1) * cols],
                &reference[r * cols..(r + 1) * cols],
            )
        };
        let mut d = 0f32;
        let mut m = 0f32;
        for (&x, &y) in a.iter().zip(b) {
            if x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()) {
                exact += 1;
            }
            if !x.is_finite() || !y.is_finite() {
                finite = false;
            }
            d = d.max((x - y).abs());
            m = m.max(y.abs());
        }
        let margin = if m == 0.0 {
            if d == 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            (d as f64) / (2f64.powi(-22) * m as f64)
        };
        worst = worst.max(margin);
    }
    (exact, worst, finite && worst <= 1.0)
}

#[test]
fn real_checkpoint_parity() {
    let checkpoint = std::env::var_os("FITQ_CHECKPOINT")
        .map(PathBuf::from)
        .expect("set FITQ_CHECKPOINT");
    let decoded = std::env::var_os("FITQ_DECODED")
        .map(PathBuf::from)
        .expect("set FITQ_DECODED");

    let cp = Checkpoint::open(
        &checkpoint,
        OpenOptions {
            verify_hashes: false,
            ..Default::default()
        },
    )
    .expect("open checkpoint");
    println!(
        "checkpoint tensors: {} (weights_sha256 {})",
        cp.tensor_count(),
        cp.weights_sha256
    );

    let mut files: Vec<PathBuf> = std::fs::read_dir(&decoded)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "npy"))
        .collect();
    files.sort();

    let mut checked = 0;
    let mut total_exact = 0usize;
    let mut total_elements = 0usize;
    let mut worst_margin = 0f64;
    for (i, path) in files.iter().enumerate() {
        if i % 23 != 0 {
            continue;
        }
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let (shape, reference) = load_npy_f32(path);
        if reference.len() > 100_000_000 {
            println!(
                "skip {name}: {} elements (above sample cap)",
                reference.len()
            );
            continue;
        }
        let dec = cp.decode(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(dec.shape, shape, "{name}: shape");
        let rows = if dec.shape.len() == 2 {
            dec.shape[0]
        } else {
            1
        };
        let cols = dec.shape.last().copied().unwrap_or(1);
        let (exact, margin, ok) = compare(&dec.original_f32, &reference, rows, cols);
        total_exact += exact;
        total_elements += reference.len();
        worst_margin = worst_margin.max(margin);
        checked += 1;
        if !ok {
            panic!("{name}: outside rowwise margin ({margin})");
        }
    }
    println!(
        "checked {checked} tensors: {total_exact}/{total_elements} elements bit-exact ({:.4}%), worst rowwise margin {worst_margin:.3}",
        100.0 * total_exact as f64 / total_elements as f64
    );
}
