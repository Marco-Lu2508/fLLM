//! Parity check of the Qwen3-ASR tower against the transformers reference
//! outputs. The fixture is committed under `tests/fixtures/asr-parity/`
//! (tiny seeded checkpoint, mel inputs, reference embeddings), so CI always
//! runs this test; `FLLM_ASR_FIXTURE` may point at a regenerated copy. The
//! long case has more than one attention window and a remainder chunk.
use fllm_engine::vision::load_from_model;
use fllm_gguf_probe::MappedGguf;
use std::path::PathBuf;

fn fixture() -> PathBuf {
    if let Some(dir) = std::env::var_os("FLLM_ASR_FIXTURE") {
        let dir = PathBuf::from(dir);
        if dir.join("tiny.gguf").is_file() && dir.join("ref.json").is_file() {
            return dir;
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/asr-parity")
}

fn read_f32(path: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn spread_stats(got: &[f32], want: &[f32]) -> (f32, f32, f32) {
    assert_eq!(got.len(), want.len(), "length mismatch {} vs {}", got.len(), want.len());
    let mean = want.iter().sum::<f32>() / want.len().max(1) as f32;
    let var = want.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / want.len().max(1) as f32;
    let spread = var.sqrt();
    let max_abs = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    (max_abs, spread, if spread > 0.0 { max_abs / spread } else { 0.0 })
}

#[test]
fn tower_embeddings_match_transformers() {
    let dir = fixture();
    let gguf = dir.join("tiny.gguf");
    let mapping = MappedGguf::open(&gguf).unwrap();
    let tower_arc = load_from_model(&mapping, 4, "cpu").unwrap().expect("qwen3_asr tower in the converted file");
    assert_eq!(tower_arc.family(), "qwen3_asr");
    let tower = tower_arc.as_qwen3_asr().expect("tower is the Qwen3-ASR encoder");
    let ref_json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("ref.json")).unwrap()).unwrap();
    for case in ["short", "long"] {
        let flat = read_f32(&dir.join(format!("mel_{case}.bin")));
        let frames = flat.len() / 128;
        let mel: Vec<Vec<f32>> = (0..128).map(|m| flat[m * frames..(m + 1) * frames].to_vec()).collect();
        let got = tower.encode_mel(&mel).unwrap();
        let want: Vec<f32> = ref_json[case]["embeddings"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32))
            .collect();
        let got_flat: Vec<f32> = got.iter().flatten().copied().collect();
        let (max_abs, spread, ratio) = spread_stats(&got_flat, &want);
        eprintln!("{case}: {} rows, max abs diff {max_abs:.3e}, spread {spread:.3e}, error/spread {ratio:.3e}", got.len());
        assert!(ratio < 1e-3, "{case}: error/spread {ratio:.3e} >= 1e-3 (max abs {max_abs:.3e}, spread {spread:.3e})");
    }
    // Negative control: shuffled mel frames must change the embeddings well
    // beyond rounding (the reference outputs themselves are ~1e-2 in size).
    let flat = read_f32(&dir.join("mel_short.bin"));
    let frames = flat.len() / 128;
    let mut mel: Vec<Vec<f32>> = (0..128).map(|m| flat[m * frames..(m + 1) * frames].to_vec()).collect();
    for row in &mut mel {
        row.reverse();
    }
    let shuffled = tower.encode_mel(&mel).unwrap();
    let base: Vec<Vec<f32>> = {
        let mel2: Vec<Vec<f32>> = (0..128).map(|m| flat[m * frames..(m + 1) * frames].to_vec()).collect();
        tower.encode_mel(&mel2).unwrap()
    };
    let diff: f32 = shuffled.iter().flatten().zip(base.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(diff > 1e-7, "shuffled mel must change the embeddings (diff {diff})");
}
