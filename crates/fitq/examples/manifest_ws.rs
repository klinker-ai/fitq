//! Recompute the layout-invariant v2 `weights_sha256` of a `fitq_manifest.json`
//! and compare it with the stored value.
//!
//! ```bash
//! cargo run --example manifest_ws -- /path/to/fitq_manifest.json
//! ```

use fitq::manifest::logical_weights_sha256_v2;

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: manifest_ws <fitq_manifest.json>");
    let bytes = std::fs::read(&path).expect("read manifest");
    let manifest: serde_json::Value = serde_json::from_slice(&bytes).expect("parse manifest");
    let meta = &manifest["meta"];
    let got = logical_weights_sha256_v2(&meta["tensor_sha256"], &manifest["tensors"])
        .expect("compute weights_sha256");
    let stored = meta["weights_sha256"]
        .as_str()
        .expect("stored weights_sha256");
    println!("file      {path}");
    println!("stored    {stored}");
    println!("computed  {got}");
    if got == stored {
        println!("MATCH");
    } else {
        println!("MISMATCH");
        std::process::exit(1);
    }
}
