//! Prints mmproj tower embeddings for one image (for comparison with transformers).
use fllm_engine::vision;
use serde_json::json;
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    // args: mmproj image [image_token_id video_token_id]
    let image_id: i64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(248056);
    let video_id: Option<i64> = args.get(4).and_then(|s| s.parse().ok()).or(Some(248057));
    let encoder = vision::load_mmproj(&args[1], image_id, video_id, 4, "cpu")?;
    let media = encoder.encode_image(&fs::read(&args[2])?)?;
    let flat: Vec<f32> = media.embeddings.iter().flatten().copied().collect();
    println!("{}", json!({"emb": flat, "grid": media.grid, "n": media.embeddings.len(), "family": encoder.family()}));
    Ok(())
}
