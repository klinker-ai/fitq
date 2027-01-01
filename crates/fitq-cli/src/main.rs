//! `fitq` command-line tools for FITQ 2.0 checkpoints.
//!
//! ```text
//! fitq verify <checkpoint-folder>
//! fitq decode <checkpoint-folder> <tensor> [--out <file.npy>]
//! fitq decode-all <checkpoint-folder> <out-dir> [--workers N] [--include-signs]
//! fitq bench <checkpoint-folder> <tensor> [reps]
//! ```
//!
//! `decode-all` writes one `<tensor>.npy` per tensor (except `signs`, which
//! the Python pipeline stores separately), matching the files `decode_all.py`
//! produces so the rest of the pipeline is unchanged.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use fitq::{Checkpoint, OpenOptions};
use fitq_cli::npy;
use rayon::prelude::*;

fn usage() {
    eprintln!(
        "usage:
  fitq verify <checkpoint-folder>
  fitq decode <checkpoint-folder> <tensor> [--out <file.npy>]
  fitq decode-all <checkpoint-folder> <out-dir> [--workers N] [--include-signs]
  fitq bench <checkpoint-folder> <tensor> [reps]"
    );
}

fn open_fast(folder: &str) -> Result<Checkpoint> {
    Checkpoint::open(
        Path::new(folder),
        OpenOptions {
            verify_hashes: false,
            ..Default::default()
        },
    )
    .map_err(|e| anyhow::anyhow!("{folder}: {e}"))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let Some(cmd) = args.get(1) else {
        usage();
        bail!("missing command");
    };
    match cmd.as_str() {
        "verify" => cmd_verify(&args),
        "decode" => cmd_decode(&args),
        "decode-all" => cmd_decode_all(&args),
        "bench" => cmd_bench(&args),
        "help" | "--help" | "-h" => {
            usage();
            Ok(())
        }
        other => {
            usage();
            bail!("unknown command {other}");
        }
    }
}

fn cmd_verify(args: &[String]) -> Result<()> {
    let folder = args
        .get(2)
        .context("usage: fitq verify <checkpoint-folder>")?;
    let start = Instant::now();
    let cp = Checkpoint::open(Path::new(folder), OpenOptions::default())
        .map_err(|e| anyhow::anyhow!("verify failed: {e}"))?;
    println!("checkpoint: {folder}");
    println!("tensors: {}", cp.tensor_count());
    println!("weights_sha256: {}", cp.weights_sha256);
    println!("all checks passed ({:.2?} verify)", start.elapsed());
    Ok(())
}

fn cmd_decode(args: &[String]) -> Result<()> {
    let folder = args
        .get(2)
        .context("usage: fitq decode <folder> <tensor> [--out <file.npy>]")?;
    let name = args
        .get(3)
        .context("usage: fitq decode <folder> <tensor> [--out <file.npy>]")?;
    let out = args
        .iter()
        .position(|a| a == "--out")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from);
    let cp = open_fast(folder)?;
    let dec = cp
        .decode(name)
        .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
    println!("tensor: {name}");
    println!("kind: {}", dec.kind);
    println!("shape: {:?}", dec.shape);
    println!("stored values: {}", dec.stored.len());
    let first: Vec<f32> = dec.original_f32.iter().take(8).copied().collect();
    println!("first original values: {first:?}");
    if let Some(path) = out {
        npy::write_npy_f32(&path, &dec.shape, &dec.original_f32)?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

fn cmd_decode_all(args: &[String]) -> Result<()> {
    let folder = args.get(2).context(
        "usage: fitq decode-all <checkpoint-folder> <out-dir> [--workers N] [--include-signs]",
    )?;
    let out_dir = args.get(3).context(
        "usage: fitq decode-all <checkpoint-folder> <out-dir> [--workers N] [--include-signs]",
    )?;
    let workers = args
        .iter()
        .position(|a| a == "--workers")
        .and_then(|i| args.get(i + 1))
        .and_then(|w| w.parse::<usize>().ok());
    let include_signs = args.iter().any(|a| a == "--include-signs");

    let cp = open_fast(folder)?;
    let out_dir = PathBuf::from(out_dir);
    std::fs::create_dir_all(&out_dir).with_context(|| format!("create {}", out_dir.display()))?;

    let names: Vec<String> = cp
        .tensor_names()
        .iter()
        .filter(|name| {
            include_signs
                || cp
                    .record(name)
                    .is_ok_and(|rec| rec["kind"].as_str() != Some("signs"))
        })
        .cloned()
        .collect();
    let workers = workers
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .context("build thread pool")?;

    let start = Instant::now();
    let mut elements = 0usize;
    pool.install(|| {
        names
            .par_iter()
            .map(|name| -> Result<usize> {
                let dec = cp
                    .decode(name)
                    .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
                let path = out_dir.join(format!("{name}.npy"));
                npy::write_npy_f32(&path, &dec.shape, &dec.original_f32)?;
                Ok(dec.original_f32.len())
            })
            .collect::<Result<Vec<_>>>()
    })?
    .into_iter()
    .for_each(|n| elements += n);

    let wall = start.elapsed().as_secs_f64();
    println!(
        "decoded {} tensors, {elements} elements to {} in {wall:.1}s ({:.1} M elements/s, {workers} threads)",
        names.len(),
        out_dir.display(),
        elements as f64 / wall / 1e6
    );
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<()> {
    let folder = args
        .get(2)
        .context("usage: fitq bench <folder> <tensor> [reps]")?;
    let name = args
        .get(3)
        .context("usage: fitq bench <folder> <tensor> [reps]")?;
    let reps: usize = args.get(4).and_then(|r| r.parse().ok()).unwrap_or(3);
    let cp = open_fast(folder)?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mut reference: Option<Vec<f32>> = None;
    for n in [1, threads] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .context("build thread pool")?;
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let start = Instant::now();
            let dec = pool
                .install(|| cp.decode(name))
                .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
            best = best.min(start.elapsed().as_secs_f64());
            match &reference {
                None => reference = Some(dec.original_f32.clone()),
                Some(reference) => {
                    if *reference != dec.original_f32 {
                        bail!("output differs between thread counts");
                    }
                }
            }
        }
        let elements = reference.as_ref().unwrap().len();
        println!(
            "{n} threads: best {best:.3}s for {elements} elements ({:.1} M elements/s)",
            elements as f64 / best / 1e6
        );
    }
    Ok(())
}
