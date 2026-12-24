//! LoRA files against a checkpoint that has the same change merged into its FP32 weights: every linear layer of both families, in the
//! key styles of diffusers, ComfyUI / BFL and kohya. The key names are written out here once more, so that a mistake in the loader
//! cannot hide behind the same mistake in the test.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::backend::Backend;

use super::flux::FluxPipeline;
use super::formats_tests::{convert_flux_to_bfl, convert_z_image_to_comfy, f32_to_bytes, load_st_f32_map, write_safetensors};
use super::lora::{with_active_loras, LoraFamily, LoraReport, LoraSet, LoraSpec};
use super::stage_tests::{copy_dir_recursive, max_abs_diff, BudgetBackend, CountingBackend, TempDir};
use super::z_image::ZImagePipeline;
use super::{ImagePipeline, ImageRequest, WeightQuant};

const RANK: usize = 2;
const ALPHA: f32 = 3.0;

fn fixture(family: LoraFamily) -> PathBuf {
    let name = match family {
        LoraFamily::ZImage => "z_image_tiny",
        LoraFamily::Flux => "flux_tiny_dev",
        LoraFamily::Flux2 => "flux2_tiny",
        LoraFamily::Sdxl => "sdxl_tiny",
    };
    Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata").join(name)
}

enum Pipe {
    Z(Box<ZImagePipeline>),
    F(Box<FluxPipeline>),
}

impl Pipe {
    fn load(family: LoraFamily, dir: &Path, quant: WeightQuant) -> Self {
        match family {
            LoraFamily::ZImage => Self::Z(Box::new(ZImagePipeline::load(dir, quant).unwrap())),
            LoraFamily::Flux => Self::F(Box::new(FluxPipeline::load(dir, quant).unwrap())),
            LoraFamily::Flux2 | LoraFamily::Sdxl => unreachable!("tested in the file of the family"),
        }
    }

    fn layers(&self) -> Vec<(String, usize, usize)> {
        match self {
            Self::Z(p) => p.linear_layers(),
            Self::F(p) => p.linear_layers(),
        }
    }

    fn pixels(&self, steps: u32, loras: Option<Arc<LoraSet>>, backend: Option<&Arc<dyn Backend>>) -> Vec<f32> {
        let req = ImageRequest {
            prompt: "red cat".into(),
            width: 16,
            height: 16,
            steps,
            cfg_scale: if matches!(self, Self::F(_)) { 3.5 } else { 0.0 },
            max_sequence_length: 32,
            seed: Some(42),
            ..Default::default()
        };
        let label = if backend.is_some() { "counting-cpu:0" } else { "cpu" };
        let (_, _, px, fallbacks) = with_active_loras(loras, || match self {
            Self::Z(p) => p.generate_pixels(&req, backend, label),
            Self::F(p) => p.generate_pixels(&req, backend, label),
        })
        .unwrap();
        assert!(fallbacks.is_empty(), "{fallbacks:?}");
        px
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Style {
    Diffusers,
    Native,
    Kohya,
}

/// Name of a layer in the original file layout, and its place among the layers that are fused into one matrix there.
fn native_name(family: LoraFamily, canon: &str) -> (String, usize) {
    if family == LoraFamily::ZImage {
        for (i, part) in [".to_q", ".to_k", ".to_v"].iter().enumerate() {
            if let Some(stem) = canon.strip_suffix(part) {
                return (format!("{stem}.qkv"), i);
            }
        }
        if let Some(stem) = canon.strip_suffix(".to_out.0") {
            return (format!("{stem}.out"), 0);
        }
        if canon == "all_x_embedder.2-1" {
            return ("x_embedder".into(), 0);
        }
        return (canon.replace("all_final_layer.2-1.", "final_layer."), 0);
    }
    let fixed = [
        ("x_embedder", "img_in"),
        ("context_embedder", "txt_in"),
        ("time_text_embed.timestep_embedder.linear_1", "time_in.in_layer"),
        ("time_text_embed.timestep_embedder.linear_2", "time_in.out_layer"),
        ("time_text_embed.guidance_embedder.linear_1", "guidance_in.in_layer"),
        ("time_text_embed.guidance_embedder.linear_2", "guidance_in.out_layer"),
        ("time_text_embed.text_embedder.linear_1", "vector_in.in_layer"),
        ("time_text_embed.text_embedder.linear_2", "vector_in.out_layer"),
        ("norm_out.linear", "final_layer.adaLN_modulation.1"),
        ("proj_out", "final_layer.linear"),
    ];
    if let Some((_, native)) = fixed.iter().find(|(c, _)| *c == canon) {
        return ((*native).into(), 0);
    }
    let (block, rest) = canon.split_once("blocks.").unwrap();
    let (idx, tail) = rest.split_once('.').unwrap();
    let (tail, part) = if block == "transformer_" {
        match tail {
            "norm1.linear" => ("img_mod.lin", 0),
            "norm1_context.linear" => ("txt_mod.lin", 0),
            "attn.to_q" => ("img_attn.qkv", 0),
            "attn.to_k" => ("img_attn.qkv", 1),
            "attn.to_v" => ("img_attn.qkv", 2),
            "attn.add_q_proj" => ("txt_attn.qkv", 0),
            "attn.add_k_proj" => ("txt_attn.qkv", 1),
            "attn.add_v_proj" => ("txt_attn.qkv", 2),
            "attn.to_out.0" => ("img_attn.proj", 0),
            "attn.to_add_out" => ("txt_attn.proj", 0),
            "ff.net.0.proj" => ("img_mlp.0", 0),
            "ff.net.2" => ("img_mlp.2", 0),
            "ff_context.net.0.proj" => ("txt_mlp.0", 0),
            "ff_context.net.2" => ("txt_mlp.2", 0),
            other => panic!("double block layer {other}"),
        }
    } else {
        match tail {
            "attn.to_q" => ("linear1", 0),
            "attn.to_k" => ("linear1", 1),
            "attn.to_v" => ("linear1", 2),
            "proj_mlp" => ("linear1", 3),
            "proj_out" => ("linear2", 0),
            "norm.linear" => ("modulation.lin", 0),
            other => panic!("single block layer {other}"),
        }
    };
    let kind = if block == "transformer_" { "double_blocks" } else { "single_blocks" };
    (format!("{kind}.{idx}.{tail}"), part)
}

type Deltas = BTreeMap<String, Vec<f32>>;

/// Writes a LoRA for all `layers` in one key style and returns `alpha / rank * B * A` for every layer of the model.
fn write_lora(path: &Path, family: LoraFamily, layers: &[(String, usize, usize)], style: Style, seed: f32) -> Deltas {
    let mut files: BTreeMap<String, BTreeMap<usize, &(String, usize, usize)>> = BTreeMap::new();
    for layer in layers {
        let (name, part) = match style {
            Style::Diffusers => (format!("transformer.{}", layer.0), 0),
            Style::Native => {
                let (n, p) = native_name(family, &layer.0);
                (format!("diffusion_model.{n}"), p)
            }
            Style::Kohya => {
                let (n, p) = native_name(family, &layer.0);
                (format!("lora_unet_{}", n.replace('.', "_")), p)
            }
        };
        assert!(files.entry(name).or_default().insert(part, layer).is_none());
    }
    let (down, up) = if style == Style::Kohya { ("lora_down", "lora_up") } else { ("lora_A", "lora_B") };
    let mut tensors = Vec::new();
    let mut deltas = Deltas::new();
    for (n, (stem, parts)) in files.iter().enumerate() {
        let cols = parts[&0].1;
        let rows: usize = parts.values().map(|l| l.2).sum();
        let phase = seed + n as f32;
        let a: Vec<f32> = (0..RANK * cols).map(|i| (i as f32 * 0.37 + phase).sin() * 0.1).collect();
        let b: Vec<f32> = (0..rows * RANK).map(|i| (i as f32 * 0.53 + phase).cos() * 0.1).collect();
        // every second file entry has no alpha, which means alpha = rank
        let alpha = if n % 2 == 0 { ALPHA } else { RANK as f32 };
        let mut push = |name: String, shape: Vec<u64>, data: &[f32]| tensors.push((name, "F32".to_owned(), shape, f32_to_bytes(data)));
        push(format!("{stem}.{down}.weight"), vec![RANK as u64, cols as u64], &a);
        push(format!("{stem}.{up}.weight"), vec![rows as u64, RANK as u64], &b);
        if n % 2 == 0 {
            push(format!("{stem}.alpha"), vec![], &[ALPHA]);
        }
        let mut first = 0;
        for (canon, _, out) in parts.values() {
            let mut delta = vec![0.0f32; out * cols];
            for r in 0..*out {
                // the original layout of FLUX stores [shift, scale], the model [scale, shift]
                let swapped = style != Style::Diffusers && canon == "norm_out.linear";
                let src = first + if swapped { (r + out / 2) % out } else { r };
                for c in 0..cols {
                    delta[r * cols + c] = (0..RANK).map(|k| b[src * RANK + k] * a[k * cols + c]).sum::<f32>() * alpha / RANK as f32;
                }
            }
            deltas.insert(canon.clone(), delta);
            first += out;
        }
    }
    write_safetensors(path, &tensors);
    deltas
}

/// The checkpoint of `family` with `strength * delta` added to its transformer weights.
fn merged(family: LoraFamily, changes: &[(&Deltas, f32)]) -> TempDir {
    let dir = TempDir::new("lora_merged");
    copy_dir_recursive(&fixture(family), dir.path());
    let tr = dir.path().join("transformer");
    let mut map = load_st_f32_map(&tr);
    for (deltas, strength) in changes {
        for (canon, delta) in *deltas {
            let (_, w) = map.get_mut(&format!("{canon}.weight")).unwrap_or_else(|| panic!("no weight for {canon}"));
            assert_eq!(w.len(), delta.len(), "{canon}");
            w.iter_mut().zip(delta).for_each(|(w, d)| *w += strength * d);
        }
    }
    let tensors: Vec<_> = map.into_iter().map(|(k, (s, v))| (k, "F32".to_owned(), s, f32_to_bytes(&v))).collect();
    write_safetensors(&tr.join("diffusion_pytorch_model.safetensors"), &tensors);
    dir
}

fn spec(path: &Path, strength: f32) -> LoraSpec {
    LoraSpec { path: path.to_str().unwrap().to_owned(), strength }
}

fn open(family: LoraFamily, pipe: &Pipe, specs: &[LoraSpec]) -> Result<(Option<Arc<LoraSet>>, LoraReport), String> {
    LoraSet::from_specs_validated(specs, family, &pipe.layers())
}

const FAMILIES: [LoraFamily; 2] = [LoraFamily::ZImage, LoraFamily::Flux];

#[test]
fn the_layer_list_names_every_matrix_of_the_transformer_in_every_file_layout() {
    for family in FAMILIES {
        let dir = fixture(family).join("transformer");
        let map = load_st_f32_map(&dir);
        let mut want: Vec<String> =
            map.iter().filter(|(_, (s, _))| s.len() == 2).map(|(k, _)| k.strip_suffix(".weight").unwrap_or(k).to_owned()).collect();
        // learned padding tokens are stored as 1 x dim matrices, but they are no linear layers
        want.retain(|k| !k.ends_with("pad_token"));
        want.sort();
        let names = |mut layers: Vec<(String, usize, usize)>| {
            layers.sort();
            layers.into_iter().map(|l| l.0).collect::<Vec<_>>()
        };
        assert_eq!(names(Pipe::load(family, &fixture(family), WeightQuant::F32).layers()), want, "{family:?}");

        let tmp = TempDir::new("lora_native");
        let file = tmp.path().join("native.safetensors");
        let entries = if family == LoraFamily::ZImage { convert_z_image_to_comfy(&map, "") } else { convert_flux_to_bfl(&map, "") };
        let entries: Vec<_> = entries.into_iter().map(|(k, s, v)| (k, "F32".to_owned(), s, f32_to_bytes(&v))).collect();
        write_safetensors(&file, &entries);
        let native = match family {
            LoraFamily::ZImage => super::z_image::ZImageTransformer::load_single_file(&file, WeightQuant::F32, None).unwrap().linear_layers(),
            LoraFamily::Flux => super::flux::FluxTransformer::load_single_file(&file, WeightQuant::F32, None).unwrap().linear_layers(),
            LoraFamily::Flux2 | LoraFamily::Sdxl => unreachable!("tested in the file of the family"),
        };
        assert_eq!(names(native), want, "{family:?} from one file");
    }
}

#[test]
fn a_lora_on_every_layer_equals_merged_weights_in_all_key_styles() {
    for family in FAMILIES {
        let pipe = Pipe::load(family, &fixture(family), WeightQuant::F32);
        let base = pipe.pixels(2, None, None);
        for style in [Style::Diffusers, Style::Native, Style::Kohya] {
            let tmp = TempDir::new("lora_file");
            let file = tmp.path().join("lora.safetensors");
            let deltas = write_lora(&file, family, &pipe.layers(), style, 0.4);
            for strength in [0.8f32, -0.5] {
                let reference = merged(family, &[(&deltas, strength)]);
                let want = Pipe::load(family, reference.path(), WeightQuant::F32).pixels(2, None, None);
                let (set, report) = open(family, &pipe, &[spec(&file, strength)]).unwrap();
                assert_eq!((report.applied, report.skipped.len()), (pipe.layers().len(), 0), "{family:?} {style:?}");
                let (fake, counts) = CountingBackend::new();
                let backend: Arc<dyn Backend> = Arc::new(fake);
                let on_device = Pipe::load(family, &fixture(family), WeightQuant::F32);
                for got in [pipe.pixels(2, set.clone(), None), on_device.pixels(2, set, Some(&backend))] {
                    let (off, change) = (max_abs_diff(&got, &want), max_abs_diff(&base, &want));
                    assert!(change > 1e-2, "{family:?} {style:?}: the LoRA changes the picture by {change} only");
                    assert!(off < 1e-3 && off < change / 50.0, "{family:?} {style:?} {strength}: {off} away from merged weights ({change})");
                }
                drop(on_device);
                assert_eq!(counts.live_buffers.load(Ordering::Relaxed), 0);
            }
        }
        assert_eq!(pipe.pixels(2, None, None), base, "the loaded weights changed");
    }
}

#[test]
fn two_loras_add_up_and_strength_zero_changes_nothing() {
    for family in FAMILIES {
        let pipe = Pipe::load(family, &fixture(family), WeightQuant::F32);
        let tmp = TempDir::new("lora_two");
        let (one, two) = (tmp.path().join("one.safetensors"), tmp.path().join("two.safetensors"));
        let first = write_lora(&one, family, &pipe.layers(), Style::Diffusers, 0.4);
        let second = write_lora(&two, family, &pipe.layers(), Style::Kohya, 7.1);
        let reference = merged(family, &[(&first, 0.6), (&second, 0.9)]);
        let want = Pipe::load(family, reference.path(), WeightQuant::F32).pixels(2, None, None);
        let (set, _) = open(family, &pipe, &[spec(&one, 0.6), spec(&two, 0.9)]).unwrap();
        let off = max_abs_diff(&pipe.pixels(2, set, None), &want);
        assert!(off < 1e-3, "{family:?}: {off}");
        let (set, report) = open(family, &pipe, &[spec(&one, 0.0)]).unwrap();
        assert!(set.is_none() && report.applied == 0);
    }
}

#[test]
fn a_lora_adds_no_transfers_per_step_and_leaves_no_memory_behind() {
    for family in FAMILIES {
        let (fake, counts) = CountingBackend::new();
        let backend: Arc<dyn Backend> = Arc::new(fake);
        let pipe = Pipe::load(family, &fixture(family), WeightQuant::F32);
        let tmp = TempDir::new("lora_count");
        let file = tmp.path().join("lora.safetensors");
        write_lora(&file, family, &pipe.layers(), Style::Native, 0.4);
        let (set, _) = open(family, &pipe, &[spec(&file, 1.0)]).unwrap();
        let run = |steps: u32, set: &Option<Arc<LoraSet>>| {
            counts.reset_transfers();
            pipe.pixels(steps, set.clone(), Some(&backend));
            (counts.uploads.load(Ordering::Relaxed), counts.downloads.load(Ordering::Relaxed))
        };
        run(1, &None);
        let held = counts.live_buffers.load(Ordering::Relaxed);
        for steps in [1, 4] {
            assert_eq!(run(steps, &set), run(steps, &None), "{family:?}, {steps} steps");
        }
        run(2, &set);
        assert_eq!(counts.live_buffers.load(Ordering::Relaxed), held, "{family:?}: buffers of the LoRA stay on the device");
    }
}

#[test]
fn loras_that_do_not_fit_the_model_are_errors_or_reported() {
    for (family, other) in [(LoraFamily::ZImage, LoraFamily::Flux), (LoraFamily::Flux, LoraFamily::ZImage)] {
        let pipe = Pipe::load(family, &fixture(family), WeightQuant::F32);
        let foreign = Pipe::load(other, &fixture(other), WeightQuant::F32);
        let tmp = TempDir::new("lora_wrong");
        let file = tmp.path().join("lora.safetensors");
        for style in [Style::Native, Style::Kohya] {
            write_lora(&file, other, &foreign.layers(), style, 0.4);
            let err = open(family, &pipe, &[spec(&file, 1.0)]).unwrap_err();
            assert!(err.contains(family.as_str()), "{family:?} {style:?}: {err}");
        }
        for bad in [f32::NAN, f32::INFINITY] {
            assert!(open(family, &pipe, &[spec(&file, bad)]).unwrap_err().contains("finite"));
        }

        let mut wrong = pipe.layers();
        wrong.truncate(1);
        wrong[0].1 += 1;
        write_lora(&file, family, &wrong, Style::Diffusers, 0.4);
        let err = open(family, &pipe, &[spec(&file, 1.0)]).unwrap_err();
        assert!(err.contains("shape") && err.contains(&wrong[0].0), "{err}");

        // a layer that the model does not have beside one that it has
        let mut partly = pipe.layers();
        partly.truncate(1);
        partly.push(("not_in_this_model".into(), 8, 8));
        write_lora(&file, family, &partly, Style::Diffusers, 0.4);
        let (set, report) = open(family, &pipe, &[spec(&file, 1.0)]).unwrap();
        assert!(set.is_some());
        assert_eq!(report.applied, 1);
        assert!(report.skipped.len() == 1 && report.skipped[0].contains("not_in_this_model"), "{:?}", report.skipped);
    }
}

#[test]
fn a_lora_that_does_not_fit_beside_the_resident_model_offloads_instead_of_failing() {
    let dir = fixture(LoraFamily::ZImage);
    let mut req = ImageRequest {
        prompt: "red cat".into(),
        model: Some(dir.to_str().unwrap().to_owned()),
        quant: Some(WeightQuant::F32),
        width: 16,
        height: 16,
        steps: 1,
        cfg_scale: 0.0,
        max_sequence_length: 32,
        seed: Some(7),
        ..Default::default()
    };
    let run = |req: &ImageRequest, cap: u64| {
        let (be, state) = BudgetBackend::new(cap);
        let mut cache = super::ImageEngineCache::new(Some(("budget-cpu:0".to_owned(), Arc::new(be))));
        let out = super::generate_with_cache_and_memory(req, &mut cache, |_| (Some(state.free_bytes()), None));
        (out, cache.loaded_plan())
    };
    let (_, plan) = run(&req, 1 << 30);
    let plan = plan.unwrap();
    assert!(!plan.offload_text_encoder);
    let resident = plan.peak_device_bytes;
    let offloaded = (plan.text_encoder_bytes + plan.text_encoder_act_bytes)
        .max(plan.transformer_bytes + plan.transformer_act_bytes)
        .max(plan.vae_bytes + plan.vae_act_bytes);

    // one layer with a rank that takes two thirds of the memory that offloading saves
    let layer = Pipe::load(LoraFamily::ZImage, &dir, WeightQuant::F32).layers().pop().unwrap();
    let rank = ((resident - offloaded) * 2 / 3) as usize / 4 / (layer.1 + layer.2);
    let tmp = TempDir::new("lora_budget");
    let file = tmp.path().join("lora.safetensors");
    let tensor = |kind: &str, shape: [usize; 2]| {
        let data: Vec<f32> = (0..shape[0] * shape[1]).map(|i| (i as f32 * 0.3).sin() * 0.01).collect();
        (format!("transformer.{}.{kind}.weight", layer.0), "F32".to_owned(), shape.map(|d| d as u64).to_vec(), f32_to_bytes(&data))
    };
    write_safetensors(&file, &[tensor("lora_A", [rank, layer.1]), tensor("lora_B", [layer.2, rank])]);
    let cap = ((resident + (resident - offloaded) / 6) as f64 / 0.9) as u64;

    let (plain, _) = run(&req, cap);
    assert!(!plain.unwrap().text_encoder_offloaded, "without the LoRA the model fits as it is");
    req.loras = vec![spec(&file, 1.0)];
    let (out, _) = run(&req, cap);
    let out = out.unwrap();
    assert!(out.text_encoder_offloaded);
    assert_eq!((out.weight_quant.as_str(), out.lora_applied), ("f32", 1));
    // and when it cannot fit at all, the error says what needs the memory
    let err = run(&req, offloaded).0.unwrap_err();
    assert!(err.to_lowercase().contains("memory"), "{err}");
}
