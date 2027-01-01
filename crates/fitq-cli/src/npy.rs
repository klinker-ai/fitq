//! Minimal `.npy` v1.0 support for little-endian f4 C-order arrays: just
//! enough to write decoder output that NumPy reads back bit-exactly (the
//! same files the Python pipeline's `decode_all.py` produces).

use std::path::Path;

use anyhow::{Context, Result, bail};

/// Write `values` with `shape` as a .npy v1.0 file (`descr: <f4`, C order).
pub fn write_npy_f32(path: &Path, shape: &[usize], values: &[f32]) -> Result<()> {
    let count: usize = shape.iter().product();
    if count != values.len() {
        bail!("shape product {count} != {} values", values.len());
    }
    let shape_str = match shape {
        [n] => format!("({n},)"),
        dims => format!(
            "({})",
            dims.iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    // v1.0: magic(6) + version(2) + header_len(2), then the header padded
    // with spaces and terminated by '\n' so the total is a multiple of 64.
    let base = 10usize;
    let mut header = dict.into_bytes();
    while (base + header.len() + 1) % 64 != 0 {
        header.push(b' ');
    }
    header.push(b'\n');
    let header_len: u16 = header
        .len()
        .try_into()
        .context("npy header too long for v1.0")?;
    let mut out = Vec::with_capacity(base + header.len() + values.len() * 4);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, out).with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

/// Read a .npy v1/v2 file of little-endian f4 C-order values.
pub fn read_npy_f32(bytes: &[u8]) -> Result<(Vec<usize>, Vec<f32>)> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        bail!("not a .npy file");
    }
    let (header_start, header_len) = match bytes[6] {
        1 => (10, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        2 | 3 => (
            12,
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
        ),
        v => bail!("unsupported .npy version {v}"),
    };
    let header = std::str::from_utf8(&bytes[header_start..header_start + header_len])
        .context("invalid .npy header")?;
    if !header.contains("'descr': '<f4'") {
        bail!("only <f4 .npy files are supported: {header}");
    }
    if !header.contains("'fortran_order': False") {
        bail!("only C-order .npy files are supported: {header}");
    }
    let shape_part = header
        .split("'shape':")
        .nth(1)
        .context(".npy header has no shape")?;
    let inner = shape_part
        .split(')')
        .next()
        .unwrap()
        .trim()
        .trim_start_matches('(');
    let shape: Vec<usize> = inner
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let data = &bytes[header_start + header_len..];
    if data.len() % 4 != 0 {
        bail!(".npy data length is not a multiple of 4");
    }
    let values: Vec<f32> = data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Ok((shape, values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_2d_and_1d() {
        let dir = std::env::temp_dir();
        for (shape, values) in [
            (vec![2, 3], vec![1.0f32, -2.5, 0.0, 3.25, 1e-30, -0.0]),
            (vec![5], vec![0.5, 1.5, 2.5, 3.5, 4.5]),
        ] {
            let path = dir.join("fitq-npy-roundtrip.npy");
            write_npy_f32(&path, &shape, &values).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(
                (10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize) % 64,
                0
            );
            let (got_shape, got_values) = read_npy_f32(&bytes).unwrap();
            assert_eq!(got_shape, shape);
            for (&a, &b) in got_values.iter().zip(&values) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}
