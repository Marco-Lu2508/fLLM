//! Time of one picture through a Qwen vision tower: the whole `encode_image`, the tower alone, and resizing with patch
//! extraction. Arguments: mmproj file, picture, repetitions (2), threads (4). `FLLM_MAX_IMAGE_PIXELS` sets the size limit.
use fllm_engine::vision::qwen_vl::QwenVlEncoder;
use fllm_engine::vision::{preprocess, MultimodalEncoder};
use fllm_gguf_probe::MappedGguf;
use std::fs;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    // args: gguf image [reps] [threads]
    let reps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
    let threads: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(4);
    let image = fs::read(&args[2])?;
    let mapping = MappedGguf::open(&args[1])?;
    let encoder = QwenVlEncoder::from_clip(&mapping, 248056, Some(248057), threads, "cpu")?;
    let decoded = preprocess::decode_image(&image)?;
    let (cfg_min, cfg_max) = (65536usize, 16_777_216usize);
    let limit = preprocess::MediaLimits::get().max_image_pixels;
    let max = cfg_max.min(limit).max(32 * 32);
    let (h, w) = preprocess::smart_resize(decoded.height() as usize, decoded.width() as usize, 32, cfg_min.min(max), max)?;
    let t_patchify = Instant::now();
    let resized = preprocess::resize(&decoded, w as u32, h as u32);
    let (patches, grid) = preprocess::qwen_patches(&[resized], 16, 2, 2, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])?;
    let patchify_s = t_patchify.elapsed().as_secs_f64();
    let mut best_total = f64::MAX;
    let mut best_patches = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        let _ = encoder.encode_image(&image)?;
        best_total = best_total.min(t.elapsed().as_secs_f64());
        let t2 = Instant::now();
        let _ = encoder.encode_patches(&patches, grid)?;
        best_patches = best_patches.min(t2.elapsed().as_secs_f64());
    }
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    println!(
        "total {:.3}s encode_patches {:.3}s patchify {:.3}s grid {:?} threads {} load {}",
        best_total,
        best_patches,
        patchify_s,
        grid,
        threads,
        load.trim()
    );
    Ok(())
}
