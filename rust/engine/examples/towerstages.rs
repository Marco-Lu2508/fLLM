//! Stage-by-stage tower dump for one image: each block's output (patch embedding first),
 //! plus the final embeddings (for comparison with a transformers run).
use fllm_engine::vision::qwen_vl::QwenVlEncoder;
use fllm_engine::vision::MultimodalEncoder;
use fllm_gguf_probe::MappedGguf;
use serde_json::json;
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    // args: gguf image out.json   (gguf is an fllm.vision model file, or a qwen3vl_merger mmproj)
    let image = fs::read(&args[2])?;
    let mapping = MappedGguf::open(&args[1])?;
    let projector = mapping.index().metadata.get("clip.projector_type").and_then(|v| v.as_str()).unwrap_or("");
    let encoder = if projector == "qwen3vl_merger" {
        QwenVlEncoder::from_clip(&mapping, 248056, Some(248057), 8, "cpu")?
    } else {
        let arc = fllm_engine::vision::load_from_model(&mapping, 8, "cpu")?.ok_or("the file has no vision tower")?;
        // the in-model tower is a QwenVlEncoder for these families
        let media = arc.encode_image(&image)?;
        let flat: Vec<f32> = media.embeddings.iter().flatten().copied().collect();
        let out = json!({"emb": flat, "grid": media.grid, "n": media.embeddings.len(), "family": arc.family(), "stages": []});
        fs::write(&args[3], serde_json::to_string(&out)?)?;
        return Ok(());
    };
    encoder.set_stage_tap();
    let media = encoder.encode_image(&image)?;
    let flat: Vec<f32> = media.embeddings.iter().flatten().copied().collect();
    let out = json!({"emb": flat, "grid": media.grid, "n": media.embeddings.len(), "family": encoder.family(), "stages": encoder.take_stage_tap()});
    fs::write(&args[3], serde_json::to_string(&out)?)?;
    Ok(())
}
