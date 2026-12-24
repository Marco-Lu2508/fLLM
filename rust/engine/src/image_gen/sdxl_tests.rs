//! Stable Diffusion XL against the values of `diffusers` in `testdata/sdxl_tiny` (`scripts/generate_sdxl_fixtures.py`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use fllm_checkpoint::safetensors;
use serde_json::Value;

use crate::backend::cpu::CpuBackend;
use crate::backend::Backend;

use super::loader::{read_json, tensor_to_f32};
use super::lora::{LoraFamily, LoraSet, LoraSpec};
use super::ops::{BackendSession, DeviceState, DeviceTracker};
use super::scheduler::DiscreteSchedule;
use super::sdxl::{SdxlParts, SdxlPipeline};
use super::tokenizer::DiffusersTokenizer;
use super::{open_pipeline_dir, ImagePipeline, ImageRequest, WeightQuant};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/sdxl_tiny")
}

fn tensors(path: &Path) -> BTreeMap<String, Vec<f32>> {
    safetensors::read_file(path).unwrap().into_iter().map(|t| (t.name.clone(), tensor_to_f32(&t).unwrap())).collect()
}

fn meta() -> Value {
    read_json(&dir().join("meta.json")).unwrap()
}

/// Root of the squared error over root of the squares of `want`.
fn error(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let sum = |f: &dyn Fn(usize) -> f64| (0..want.len()).map(f).sum::<f64>();
    (sum(&|i| f64::from(got[i] - want[i]).powi(2)) / sum(&|i| f64::from(want[i]).powi(2))).sqrt()
}

fn request(refs: &BTreeMap<String, Vec<f32>>) -> ImageRequest {
    let m = meta();
    let size = m["size"].as_u64().unwrap() as u32;
    ImageRequest {
        prompt: m["prompt"].as_str().unwrap().to_owned(),
        width: size,
        height: size,
        steps: m["steps"].as_u64().unwrap() as u32,
        initial_latents: Some(refs["start"].clone()),
        ..ImageRequest::default()
    }
}

fn from_checkpoint(quant: WeightQuant) -> SdxlPipeline {
    let tokenizer = || DiffusersTokenizer::load(&dir().join("tokenizer")).unwrap();
    SdxlPipeline::load_file(
        &dir().join("checkpoint.safetensors"),
        "checkpoint",
        &SdxlParts::default(),
        [tokenizer(), tokenizer().padded_with(0)],
        quant,
        false,
        Vec::new(),
    )
    .expect("checkpoint")
}

#[test]
fn every_stage_is_that_of_diffusers() {
    let refs = tensors(&dir().join("refs.safetensors"));
    let pipe = SdxlPipeline::load(&dir(), WeightQuant::F32).expect("load");
    let m = meta();
    let len = pipe.text_encoders[0].config.max_position_embeddings;
    let mut state = DeviceState::open(Arc::new(CpuBackend::new()), "cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let mut s = BackendSession::new(&mut state, &tracker);
    let mut hidden = Vec::new();
    let mut pooled = Vec::new();
    for (i, key) in ["text_encoder", "text_encoder_2"].into_iter().enumerate() {
        let ids = pipe.tokenizers[i].encode_clip(m["prompt"].as_str().unwrap(), len).unwrap();
        let want: Vec<u32> = m["ids"][i].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(ids, want, "{key}");
        let on_device = pipe.text_encoders[i].encode_sdxl_with_session(&ids, 0, key, Some(&mut s)).unwrap();
        let on_host = pipe.text_encoders[i].encode_sdxl_with_session(&ids, 0, key, None).unwrap();
        assert!(error(&on_device.0, &on_host.0) < 1e-5 && error(&on_device.1, &on_host.1) < 1e-5);
        hidden.push(on_device.0);
        pooled = on_device.1;
    }
    let half = hidden[0].len() / len;
    let embeds: Vec<f32> = (0..len).flat_map(|r| hidden.iter().flat_map(move |h| h[r * half..][..half].to_vec())).collect();
    let err = error(&embeds, &refs["embeds"]);
    assert!(err < 1e-5, "hidden states {err:.1e}");
    let err = error(&pooled, &refs["pooled"]);
    assert!(err < 1e-5, "pooled {err:.1e}");

    let side = m["size"].as_u64().unwrap() as usize / 2;
    let size = (2 * side) as f32;
    // two prompts at two time steps: every result has to be the one of its own prompt and step
    let other: (Vec<f32>, Vec<f32>) = (refs["embeds"].iter().map(|v| -v).collect(), vec![0.0; refs["pooled"].len()]);
    let ids = [size, size, 0.0, 0.0, size, size];
    let own = (&refs["embeds"][..], &refs["pooled"][..]);
    let cond = pipe.unet.condition(&[(&other.0, &other.1), own], len, &ids, &[7.0, 501.0], &mut s).unwrap();
    let alone = pipe.unet.condition(&[own], len, &ids, &[501.0], &mut s).unwrap();
    let x = s.upload_new(&refs["start"]).unwrap();
    let n = refs["start"].len();
    let mut out = s.alloc_buf(2 * n).unwrap();
    let mut single = s.alloc_buf(n).unwrap();
    // twice: the second pass finds the buffers of the first one
    for _ in 0..2 {
        pipe.unet.forward(&x, (side, side), 1, &cond, &mut out, &mut s).unwrap();
        pipe.unet.forward(&x, (side, side), 0, &alone, &mut single, &mut s).unwrap();
        let both = s.download_f32(&out, 2 * n).unwrap();
        for got in [&both[n..], &s.download_f32(&single, n).unwrap()] {
            let err = error(got, &refs["unet_out"]);
            assert!(err < 1e-5, "UNet {err:.1e}");
        }
        assert!(error(&both[..n], &refs["unet_out"]) > 1e-2);
    }
    assert!(tracker.lock().unwrap().cpu_fallbacks.is_empty());
}

#[test]
fn the_picture_is_that_of_diffusers_from_the_folder_and_from_one_file() {
    let refs = tensors(&dir().join("refs.safetensors"));
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let m = meta();
    for pipe in [SdxlPipeline::load(&dir(), WeightQuant::F32).unwrap(), from_checkpoint(WeightQuant::F32)] {
        let base = request(&refs);
        let long = m["prompt"].as_str().unwrap().to_owned() + " ";
        for (name, req) in [
            ("empty_negative", ImageRequest { cfg_scale: 5.0, ..base.clone() }),
            ("empty_negative", base.clone()),
            ("negative", ImageRequest { cfg_scale: 5.0, negative_prompt: m["negative"].as_str().unwrap().to_owned(), ..base.clone() }),
            ("no_guidance", ImageRequest { cfg_scale: 1.0, ..base.clone() }),
            ("long_prompt", ImageRequest { cfg_scale: 1.0, prompt: long.repeat(20), ..base.clone() }),
        ] {
            for device in [Some(&backend), None] {
                let (w, h, pixels, _, fallbacks, _) = pipe.generate_pixels_detailed(&req, device, "cpu").unwrap();
                let err = error(&pixels, &refs[name]);
                assert!(err < 1e-4, "{name}: {err:.1e}");
                assert_eq!((w, h, fallbacks.len()), (req.width, req.height, 0));
            }
        }
    }
}

#[test]
fn schedules_are_those_of_diffusers() {
    let refs = tensors(&dir().join("refs.safetensors"));
    let m = meta();
    for (name, case) in m["schedules"].as_object().unwrap() {
        let schedule = DiscreteSchedule::from_json(&case["config"]).unwrap();
        let (start, steps) = schedule.plan(case["steps"].as_u64().unwrap() as usize).unwrap();
        let mut x: Vec<f32> = refs["start"].iter().map(|v| v * start).collect();
        for s in steps {
            // the "model" of the reference
            x.iter_mut().for_each(|v| *v = s.keep * *v + s.add * (s.input * *v + s.t / 1000.0).sin());
        }
        let err = error(&x, &refs[&format!("schedule.{name}")]);
        assert!(err < 2e-4, "{name}: {err:.1e}");
    }
    assert!(DiscreteSchedule::sdxl().plan(0).is_err());
    // (`set_alpha_to_one` is only read for DDIM)
    let given = DiscreteSchedule::from_json(&m["schedules"]["euler"]["config"]).unwrap();
    assert_eq!(DiscreteSchedule { set_alpha_to_one: false, ..given }, DiscreteSchedule::sdxl());
}

#[test]
fn a_lora_in_the_names_of_kohya_reaches_its_layers() {
    let refs = tensors(&dir().join("refs.safetensors"));
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let pipe = SdxlPipeline::load(&dir(), WeightQuant::F32).unwrap();
    let spec = LoraSpec { path: dir().join("lora_kohya.safetensors").display().to_string(), strength: meta()["lora_strength"].as_f64().unwrap() as f32 };
    let (set, report) = LoraSet::from_specs_validated(&[spec], LoraFamily::Sdxl, &pipe.linear_layers()).unwrap();
    // five linear layers, one of them kept in two halves, and six convolutions
    assert_eq!((report.applied, report.skipped.len()), (12, 0), "{report:?}");
    let req = ImageRequest { cfg_scale: 1.0, ..request(&refs) };
    let picture = |set| super::lora::with_active_loras(set, || pipe.generate_pixels_detailed(&req, Some(&backend), "cpu").unwrap().2);
    let err = error(&picture(set), &refs["lora"]);
    assert!(err < 1e-4, "with LoRA: {err:.1e}");
    let err = error(&picture(None), &refs["no_guidance"]);
    assert!(err < 1e-4, "without it afterwards: {err:.1e}");
    assert!(error(&refs["lora"], &refs["no_guidance"]) > 1e-2);
}

#[test]
fn quantized_weights_and_an_evicted_text_encoder_draw_nearly_the_same() {
    let refs = tensors(&dir().join("refs.safetensors"));
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let req = ImageRequest { cfg_scale: 1.0, ..request(&refs) };
    for (quant, limit) in [(WeightQuant::BF16, 0.05), (WeightQuant::Q8_0, 0.1)] {
        for keep in [false, true] {
            let pipe = SdxlPipeline::load_with_offload(&dir(), quant, true).unwrap();
            pipe.set_keep_image_model(keep);
            let first = pipe.generate_pixels_detailed(&req, Some(&backend), "cpu").unwrap().2;
            let held = pipe.device_bytes_held();
            let again = pipe.generate_pixels_detailed(&req, Some(&backend), "cpu").unwrap().2;
            assert_eq!(first, again);
            assert_eq!(held, pipe.device_bytes_held(), "device memory grows");
            let err = error(&first, &refs["no_guidance"]);
            assert!(err < limit, "{quant:?}: {err:.1e}");
        }
    }
}

#[test]
fn wrong_requests_and_files_are_named() {
    let refs = tensors(&dir().join("refs.safetensors"));
    let pipe = open_pipeline_dir(&dir(), WeightQuant::F32).unwrap();
    assert_eq!(pipe.family(), "sdxl");
    let fails = |req: ImageRequest| pipe.generate(&req, None, "cpu").err().unwrap();
    let base = request(&refs);
    assert!(fails(ImageRequest { width: 18, ..base.clone() }).contains("multiples of 4"));
    assert!(fails(ImageRequest { step_cache: Some(0.1), ..base.clone() }).contains("step_cache"));
    assert!(fails(ImageRequest { initial_latents: Some(vec![0.0; 3]), ..base.clone() }).contains("initial_latents"));

    // one unknown tensor, and one missing
    let tmp = std::env::temp_dir().join(format!("fllm_sdxl_{}.safetensors", std::process::id()));
    let raw = std::fs::read(dir().join("checkpoint.safetensors")).unwrap();
    let len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&raw[8..8 + len]).unwrap();
    for (from, to, want) in [
        ("model.diffusion_model.out.2.bias", "model.diffusion_model.out.2.bios", "out.2.b"),
        ("conditioner.embedders.1.model.ln_final.bias", "conditioner.embedders.1.model.ln_final.bios", "ln_final.b"),
        ("first_stage_model.post_quant_conv.bias", "first_stage_model.post_quant_conv.bios", "post_quant_conv.b"),
    ] {
        assert!(header.contains(from));
        let mut changed = raw[..8].to_vec();
        changed.extend(header.replace(from, to).into_bytes());
        changed.extend(&raw[8 + len..]);
        std::fs::write(&tmp, changed).unwrap();
        let tokenizer = || DiffusersTokenizer::load(&dir().join("tokenizer")).unwrap();
        let err = SdxlPipeline::load_file(&tmp, "x", &SdxlParts::default(), [tokenizer(), tokenizer()], WeightQuant::F32, false, Vec::new()).err().unwrap();
        assert!(err.contains(want), "{err}");
    }
    let _ = std::fs::remove_file(&tmp);
}

/// The tokenizers of the published model against the ids of `transformers`: `FLLM_SDXL_TOKENIZERS` holds `tokenizer`, `tokenizer_2` and `ids.json`
/// (`[[text, ids, ids of the second], ..]`).
#[test]
#[ignore = "needs the tokenizers of the published SDXL"]
fn sdxl_real_tokenizers_match_transformers() {
    let dir = PathBuf::from(std::env::var("FLLM_SDXL_TOKENIZERS").expect("FLLM_SDXL_TOKENIZERS"));
    let tokenizers = ["tokenizer", "tokenizer_2"].map(|t| DiffusersTokenizer::load(&dir.join(t)).unwrap());
    for case in read_json(&dir.join("ids.json")).unwrap().as_array().unwrap() {
        for (i, tokenizer) in tokenizers.iter().enumerate() {
            let want: Vec<u32> = case[i + 1].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            assert_eq!(tokenizer.encode_clip(case[0].as_str().unwrap(), 77).unwrap(), want, "{}", case[0]);
        }
    }
}

/// Every stage of the published SDXL base model on a GPU: `FLLM_SDXL_MODEL` is its folder or checkpoint, `FLLM_SDXL_REF` the file that
/// `scripts/generate_sdxl_real_refs.py` wrote. The limits only catch a wrong computation, not a rounding.
#[test]
#[ignore = "needs the published SDXL, its reference and a GPU"]
fn sdxl_real_model_stages() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let refs = tensors(Path::new(&var("FLLM_SDXL_REF")));
    let quant = std::env::var("FLLM_SDXL_QUANT").map_or(WeightQuant::BF16, |q| WeightQuant::parse(Some(&q)).unwrap());
    let device = std::env::var("FLLM_SDXL_DEVICE").unwrap_or_else(|_| "cuda".to_owned());
    let pipe = SdxlPipeline::load(Path::new(&var("FLLM_SDXL_MODEL")), quant).expect("load");
    let (label, backend) = super::ImageEngineCache::from_runtime_backend(None).resolve_backend(Some(&device)).unwrap().expect("device");
    let mut state = DeviceState::open(backend, &label).unwrap();
    let tracker = Mutex::new(DeviceTracker::new(&label));
    let mut s = BackendSession::new(&mut state, &tracker);
    let mut bad = Vec::new();
    let mut check = |stage: &str, got: &[f32], want: &[f32]| {
        let err = error(got, want);
        println!("{stage:10} relative error {err:.2e}");
        if err.is_nan() || err > 0.05 {
            bad.push(stage.to_owned());
        }
    };
    // (the second half of the batch of `diffusers` is the prompt, the first the negative prompt)
    let second = |name: &str| refs[name][refs[name].len() / 2..].to_vec();
    let prompt = "A red fox in a snowy forest, golden hour";
    let ids = [0, 1].map(|i| pipe.tokenizers[i].encode_clip(prompt, 77).unwrap());
    let (a, _) = pipe.text_encoders[0].encode_sdxl_with_session(&ids[0], 0, "text_encoder", Some(&mut s)).unwrap();
    let (b, pooled) = pipe.text_encoders[1].encode_sdxl_with_session(&ids[1], 0, "text_encoder_2", Some(&mut s)).unwrap();
    let embeds: Vec<f32> = a.chunks(768).zip(b.chunks(1280)).flat_map(|(a, b)| a.iter().chain(b)).copied().collect();
    check("embeds", &embeds, &second("ctx"));
    check("pooled", &pooled, &second("pooled"));
    s.release_prefix("text_encoder");

    let half = |name: &str, i: usize| refs[name][i * refs[name].len() / 2..(i + 1) * refs[name].len() / 2].to_vec();
    let prompts = [0, 1].map(|i| (half("ctx", i), half("pooled", i)));
    let prompts = prompts.each_ref().map(|(text, pooled)| (&text[..], &pooled[..]));
    let cond = pipe.unet.condition(&prompts, 77, &second("time_ids"), &refs["t"][..1], &mut s).unwrap();
    let x = s.upload_new(&second("unet_in")).unwrap();
    let mut out = s.alloc_buf(2 * 4 * 128 * 128).unwrap();
    pipe.unet.forward(&x, (128, 128), 0, &cond, &mut out, &mut s).unwrap();
    check("unet", &s.download_f32(&out, 2 * 4 * 128 * 128).unwrap(), &refs["unet_out"]);
    s.release_prefix("unet.");
    s.release_all_scratch();
    let (_, _, pixels) = pipe.vae.decode_scaled_with_session(&refs["final"], 128, 128, Some(&mut s), &tracker).unwrap();
    check("vae", &pixels, &refs["pixels"]);
    println!("CPU fallbacks: {:?}", tracker.lock().unwrap().cpu_fallbacks);
    assert!(bad.is_empty(), "{bad:?}");
}
