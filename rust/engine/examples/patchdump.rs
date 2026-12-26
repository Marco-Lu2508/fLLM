//! Dumps the flattened patches of one image (after resize + patchify) as JSON, for
//! comparison with a transformers processor run.
use fllm_engine::vision::preprocess;
use serde_json::json;
use std::fs;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    // args: image out.json [mean std]  (defaults 0.5/0.5, the mmproj values)
    let image = preprocess::decode_image(&fs::read(&args[1])?)?;
    let (h, w) = preprocess::smart_resize(image.height() as usize, image.width() as usize, 32, 65536, 16777216)?;
    let resized = preprocess::resize(&image, w as u32, h as u32);
    let (patches, grid) = preprocess::qwen_patches(&[resized], 16, 2, 2, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])?;
    fs::write(&args[2], serde_json::to_string(&json!({"patches": patches, "grid": grid, "resized": [w, h]}))?)?;
    Ok(())
}
