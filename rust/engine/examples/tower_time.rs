//! Per-stage timing of one tower encode: patchify pixels, patch embedding, each block
//! (its linears vs attention), merger. Uses the stage tap plus timed re-entry through
//! encode_patches on prebuilt patches.
use fllm_engine::vision::qwen_vl::QwenVlEncoder;
use fllm_engine::vision::{preprocess, MultimodalEncoder};
use fllm_gguf_probe::MappedGguf;
use std::fs;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    // args: gguf image [reps]
    let reps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
    let image = fs::read(&args[2])?;
    let mapping = MappedGguf::open(&args[1])?;
    let encoder = QwenVlEncoder::from_clip(&mapping, 248056, Some(248057), 8, "cpu")?;
    let decoded = preprocess::decode_image(&image)?;
    let mut best_total = f64::MAX;
    let mut agg: Vec<f64> = Vec::new();
    for _ in 0..reps {
        encoder.set_stage_tap();
        let t = Instant::now();
        let media = encoder.encode_image(&image)?;
        best_total = best_total.min(t.elapsed().as_secs_f64());
        let _ = media;
        let stages = encoder.take_stage_tap();
        agg.push(stages.len() as f64);
    }
    println!("total {:.3}s sub_blocks_seen {}", best_total, agg[0] as usize);
    // Prebuilt patches: time encode_patches alone (tower without decode/resize).
    let (h, w) = preprocess::smart_resize(decoded.height() as usize, decoded.width() as usize, 32, 3136, 1003520)?;
    let resized = preprocess::resize(&decoded, w as u32, h as u32);
    let (patches, grid) = preprocess::qwen_patches(&[resized], 16, 2, 2, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])?;
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        let _ = encoder.encode_patches(&patches, grid)?;
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("encode_patches {:.3}s grid {:?}", best, grid);
    Ok(())
}
