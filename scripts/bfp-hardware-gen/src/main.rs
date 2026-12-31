use tt_layout::bfp::{pack_tiles, BfpFormat};

fn main() {
    // Run from the fitq repo root: cargo run --manifest-path scripts/bfp-hardware-gen/Cargo.toml
    // Optional args: <inputs dir> <out dir>; METALIUM layout crate is a path dependency.
    let args: Vec<String> = std::env::args().collect();
    let inputs = args.get(1).cloned().unwrap_or_else(|| "crates/fitq/tests/vectors/bfp-inputs".into());
    let out_dir = args.get(2).cloned().unwrap_or_else(|| "crates/fitq/tests/vectors/bfp-hardware".into());
    std::fs::create_dir_all(&out_dir).unwrap();
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(format!("{inputs}/meta.json")).unwrap()).unwrap();
    let mut out_cases = Vec::new();
    for case in meta.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let rows = case["rows"].as_u64().unwrap() as usize;
        let cols = case["cols"].as_u64().unwrap() as usize;
        let format = match case["format"].as_str().unwrap() {
            "bfp2" => BfpFormat::Bfp2,
            "bfp4" => BfpFormat::Bfp4,
            "bfp8" => BfpFormat::Bfp8,
            other => panic!("{other}"),
        };
        let raw = std::fs::read(format!("{inputs}/{}", case["input"].as_str().unwrap())).unwrap();
        let input: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(input.len(), rows * cols);
        let tiles = rows.div_ceil(32) * cols.div_ceil(32).max(1);
        let image = format.image();
        let bytes = image.total_bytes() - image.header_bytes();
        let mut out = vec![0u8; tiles * bytes];
        pack_tiles(
            |r| &input[r * cols..][..cols],
            rows,
            cols,
            0..tiles,
            format,
            &mut out,
            bytes,
        );
        let file = format!("{name}.{}.hardware.packed.bin", case["format"].as_str().unwrap());
        std::fs::write(format!("{out_dir}/{file}"), &out).unwrap();
        println!("{name} {} bytes/tile (ours expects {})", bytes, match case["format"].as_str().unwrap() {
            "bfp2" => 320, "bfp4" => 576, _ => 1088,
        });
        out_cases.push(serde_json::json!({
            "name": name, "rows": rows, "cols": cols,
            "format": case["format"].as_str().unwrap(),
            "input": case["input"].as_str().unwrap(),
            "packed": file,
        }));
    }
    std::fs::write(
        format!("{out_dir}/meta.json"),
        serde_json::to_string_pretty(&out_cases).unwrap(),
    )
    .unwrap();
    println!("wrote {} hardware cases", out_cases.len());
}
