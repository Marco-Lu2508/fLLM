//! FP32 GEMM rate probe: times one real mmproj projection (F16 weights, fast_cpu on,
//! as the tower uses) over a batch of rows. Prints GFLOP/s (2*rows*cols*batch).
use fllm_engine::compute::Linear;
use fllm_gguf_probe::MappedGguf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    // args: gguf tensor rows cols batch [reps]
    let rows: usize = args[3].parse()?;
    let cols: usize = args[4].parse()?;
    let batch: usize = args[5].parse()?;
    let reps: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(3);
    let mapping = MappedGguf::open(&args[1])?;
    let mut linear = Linear::load(&mapping, &args[2], rows, cols)?;
    linear.enable_fast_cpu();
    let x: Vec<f32> = (0..batch * cols).map(|i| ((i % 97) as f32) * 0.01).collect();
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        let y = linear.forward(&x)?;
        best = best.min(t.elapsed().as_secs_f64());
        std::hint::black_box(y);
    }
    let flops = 2.0 * rows as f64 * cols as f64 * batch as f64;
    println!("{:.1} GFLOP/s over {:.3}s", flops / best / 1e9, best);
    Ok(())
}
