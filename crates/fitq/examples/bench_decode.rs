//! Decode benchmark: one tensor, one or more rayon thread counts.
//!
//! ```bash
//! cargo run --release --example bench_decode -- \
//!   /path/to/fitq-checkpoint <tensor-name> [reps]
//! ```
//!
//! Prints wall-clock per decode for 1 thread and for the available
//! parallelism, and checks the outputs are bit-identical across pools.

use std::time::Instant;

use fitq::{Checkpoint, OpenOptions};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let folder = args
        .get(1)
        .expect("usage: bench_decode <checkpoint> <tensor> [reps]");
    let name = args
        .get(2)
        .expect("usage: bench_decode <checkpoint> <tensor> [reps]");
    let reps: usize = args.get(3).and_then(|r| r.parse().ok()).unwrap_or(3);

    let cp = Checkpoint::open(
        std::path::Path::new(folder),
        OpenOptions {
            verify_hashes: false,
            ..Default::default()
        },
    )
    .expect("open checkpoint");
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mut reference: Option<Vec<f32>> = None;
    for n in [1, threads] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("thread pool");
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let start = Instant::now();
            let dec = pool.install(|| cp.decode(name)).expect("decode");
            let wall = start.elapsed().as_secs_f64();
            best = best.min(wall);
            match &reference {
                None => reference = Some(dec.original_f32.clone()),
                Some(reference) => assert_eq!(
                    *reference, dec.original_f32,
                    "output differs between thread counts"
                ),
            }
            println!("  {n} threads: {wall:.3}s");
        }
        let elements = reference.as_ref().unwrap().len();
        println!(
            "{n} threads: best {best:.3}s for {elements} elements ({:.1} M elements/s)",
            elements as f64 / best / 1e6
        );
    }
}
