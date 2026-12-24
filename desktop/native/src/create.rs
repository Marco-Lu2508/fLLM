//! Native Studio Pro & Media view:
//! - Pure-Rust Image & Video Generation (`/v1/images/generations`, `/v1/videos/generations`, `/api/studio/media`)
//! - Side-by-Side Model / Sampling Arena (`/v1/chat/completions` A/B runner)
//! - Fine-Tuning Data Recipes (`/api/studio/tune/recipe` -> ChatML / Alpaca / ShareGPT `.jsonl`)

use crate::app::Message;
use crate::models::card;
use crate::theme::{self, Tokens};
use base64::Engine as _;
use iced::widget::{button, column, container, image as img_widget, row, scrollable, text, text_input, Space};
use iced::{Alignment, Element, Font, Length, Task};
use serde_json::{json, Value};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CreateTab {
    #[default]
    Image,
    Video,
    Arena,
    Recipes,
}

#[derive(Debug, Clone)]
pub enum CreateMsg {
    Tab(CreateTab),
    Prompt(String),
    NegativePrompt(String),
    CheckpointPath(String),
    PickCheckpoint,
    CheckpointPicked(Result<Option<String>, String>),
    Size(String),
    Steps(String),
    Cfg(String),
    StepCache(String),
    Seed(String),
    TextEncoder(String),
    TextEncoder2(String),
    Vae(String),
    LoraPath(String),
    LoraStrength(String),
    Frames(String),
    Fps(String),
    VideoQuant(String),
    VideoLowNoise(String),
    VideoFormat(String),
    VideoStartImage(String),
    PickVideoStartImage,
    VideoStartImagePicked(Result<Option<String>, String>),
    CancelVideo,
    VideoCancelled(Result<bool, String>),
    PollVideoStatus,
    /// The next frame of the video in the preview.
    PreviewTick,
    VideoStatusLoaded(Result<(bool, String, usize, usize), String>),
    Generate,
    Generated(Result<GeneratedMedia, String>),
    GalleryLoaded(Result<Vec<GalleryItem>, String>),
    ThumbLoaded(String, Result<Vec<u8>, String>),
    ExportMedia(String),
    ExportPreview,
    MediaExported(Result<String, String>),
    DeleteMedia(String),
    ArenaPrompt(String),
    ArenaModelA(String),
    ArenaTempA(String),
    ArenaModelB(String),
    ArenaTempB(String),
    RefreshArenaModels,
    ArenaModelsLoaded(Result<Vec<ArenaProviderModel>, String>),
    RunArena,
    ArenaDone(Result<(ArenaSide, ArenaSide), String>),
    ArenaPick(&'static str),
    ArenaBlind(bool),
    ApplyMediaPreset(&'static str),
    RecipeFormat(String),
    RecipeSaveAs(String),
    RecipeSystem(String),
    RecipePath(String),
    PickRecipeFile,
    RecipeFilePicked(Result<Option<String>, String>),
    ExtractRecipeFile,
    RecipeExtracted(Result<(String, String), String>),
    RecipeText(String),
    BuildRecipe,
    RecipeDone(Result<RecipeOutput, String>),
    DatasetsLoaded(Result<Vec<DatasetItem>, String>),
    LoadDataset(String),
    DatasetTextLoaded(Result<String, String>),
    DeleteDataset(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaProviderModel {
    pub provider: String,
    pub provider_name: String,
    pub id: String,
    pub spec: String,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct DatasetItem {
    pub name: String,
    pub bytes: u64,
    pub examples: u64,
}

#[derive(Debug, Clone)]
pub struct GeneratedMedia {
    pub kind: String,
    pub png_bytes: Vec<u8>,
    /// Frames of a video as RGBA in the size of the preview: `(width, height, bytes)`.
    pub frames: Vec<(u32, u32, Vec<u8>)>,
    pub fps: u32,
    pub file: Option<String>,
    pub summary: String,
    pub gif_url: Option<String>,
    pub avi_url: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GalleryItem {
    pub id: String,
    pub file: String,
    pub kind: String,
    pub prompt: String,
    pub size: String,
    pub family: String,
    pub url: String,
    pub preview_url: String,
    pub avi_url: String,
}

#[derive(Debug, Clone, Default)]
pub struct ArenaSide {
    pub label: String,
    pub text: String,
    pub elapsed_ms: u64,
    pub tokens: u64,
    pub tok_s: f64,
}

#[derive(Debug, Clone, Default)]
pub struct RecipeOutput {
    pub examples: u64,
    pub format: String,
    pub saved_path: Option<String>,
    pub preview: String,
}

#[derive(Debug, Clone)]
pub struct CreateState {
    pub tab: CreateTab,
    pub prompt: String,
    pub negative_prompt: String,
    pub checkpoint_path: String,
    pub size: String,
    pub steps: String,
    pub cfg_scale: String,
    pub step_cache: String,
    pub seed: String,
    pub text_encoder: String,
    pub text_encoder_2: String,
    pub vae: String,
    pub lora_path: String,
    pub lora_strength: String,
    pub frames: String,
    pub fps: String,
    pub video_quant: String,
    /// The second transformer file of a Wan2.2 A14B.
    pub video_low_noise: String,
    pub video_format: String,
    pub video_start_image: String,
    pub video_progress: Option<String>,
    pub busy: bool,
    pub error: Option<String>,
    pub media_status: Option<String>,
    pub preview: Option<img_widget::Handle>,
    pub preview_bytes: Option<Vec<u8>>,
    /// The frames of a generated video, played in a loop; empty for a picture.
    pub preview_frames: Vec<img_widget::Handle>,
    pub preview_at: usize,
    pub preview_fps: u32,
    pub preview_file: Option<String>,
    pub preview_info: Option<String>,
    pub gallery: Vec<GalleryItem>,
    pub gallery_thumbs: HashMap<String, img_widget::Handle>,
    pub arena_prompt: String,
    pub arena_model_a: String,
    pub arena_temp_a: String,
    pub arena_model_b: String,
    pub arena_temp_b: String,
    pub arena_providers: Vec<ArenaProviderModel>,
    pub arena_models_busy: bool,
    pub arena_models_note: Option<String>,
    pub arena_blind: bool,
    pub arena_busy: bool,
    pub arena_a: Option<ArenaSide>,
    pub arena_b: Option<ArenaSide>,
    pub arena_winner: Option<String>,
    pub arena_votes_a: u64,
    pub arena_votes_b: u64,
    pub arena_votes_tie: u64,
    pub recipe_format: String,
    pub recipe_save_as: String,
    pub recipe_system: String,
    pub recipe_path: String,
    pub recipe_text: String,
    pub recipe_extract_busy: bool,
    pub recipe_status: Option<String>,
    pub recipe_busy: bool,
    pub recipe_out: Option<RecipeOutput>,
    pub datasets: Vec<DatasetItem>,
}

impl Default for CreateState {
    fn default() -> Self {
        Self {
            tab: CreateTab::Image,
            prompt: "Architectural studio lighting, metallic ceramic turbine, crisp cobalt sky".into(),
            negative_prompt: "blurry, watermark".into(),
            checkpoint_path: String::new(),
            size: "512x512".into(),
            steps: "8".into(),
            cfg_scale: "3.5".into(),
            step_cache: String::new(),
            seed: String::new(),
            text_encoder: String::new(),
            text_encoder_2: String::new(),
            vae: String::new(),
            lora_path: String::new(),
            lora_strength: "1.0".into(),
            frames: "17".into(),
            fps: "16".into(),
            video_quant: String::new(),
            video_low_noise: String::new(),
            video_format: "apng".into(),
            video_start_image: String::new(),
            video_progress: None,
            busy: false,
            error: None,
            media_status: None,
            preview: None,
            preview_bytes: None,
            preview_frames: Vec::new(),
            preview_at: 0,
            preview_fps: 16,
            preview_file: None,
            preview_info: None,
            gallery: Vec::new(),
            gallery_thumbs: HashMap::new(),
            arena_prompt: "Write a concise Rust function that computes top-k softmax probabilities.".into(),
            arena_model_a: "default".into(),
            arena_temp_a: "0.2".into(),
            arena_model_b: "default".into(),
            arena_temp_b: "0.9".into(),
            arena_providers: Vec::new(),
            arena_models_busy: false,
            arena_models_note: None,
            arena_blind: false,
            arena_busy: false,
            arena_a: None,
            arena_b: None,
            arena_winner: None,
            arena_votes_a: 0,
            arena_votes_b: 0,
            arena_votes_tie: 0,
            recipe_format: "chatml".into(),
            recipe_save_as: "custom_dataset.jsonl".into(),
            recipe_system: String::new(),
            recipe_path: String::new(),
            recipe_text: "Q: How does fLLM run Qwen 4?\nA: fLLM translates Qwen4 GGUFs into its pure-Rust DeltaNet + Hyper-Connection + PLE decoder.\n\nData Recipe Example\nPlace knowledge blocks separated by blank lines to export clean JSONL.".into(),
            recipe_extract_busy: false,
            recipe_status: None,
            recipe_busy: false,
            recipe_out: None,
            datasets: Vec::new(),
        }
    }
}

pub fn update(state: &mut CreateState, base: &str, msg: CreateMsg) -> Task<Message> {
    match msg {
        CreateMsg::Tab(t) => {
            state.tab = t;
            state.error = None;
            if matches!(t, CreateTab::Image | CreateTab::Video) {
                return Task::perform(fetch_gallery(base.to_owned()), |r| Message::Create(CreateMsg::GalleryLoaded(r)));
            }
            if t == CreateTab::Arena {
                state.arena_models_busy = true;
                return Task::perform(fetch_provider_models(base.to_owned()), |r| Message::Create(CreateMsg::ArenaModelsLoaded(r)));
            }
            if t == CreateTab::Recipes {
                return Task::perform(fetch_datasets(base.to_owned()), |r| Message::Create(CreateMsg::DatasetsLoaded(r)));
            }
            Task::none()
        }
        CreateMsg::Prompt(v) => { state.prompt = v; Task::none() }
        CreateMsg::NegativePrompt(v) => { state.negative_prompt = v; Task::none() }
        CreateMsg::CheckpointPath(v) => { state.checkpoint_path = v; Task::none() }
        CreateMsg::PickCheckpoint => {
            Task::perform(crate::modelpicker::pick(base.to_owned(), "folder"), |r| Message::Create(CreateMsg::CheckpointPicked(r)))
        }
        CreateMsg::CheckpointPicked(Ok(Some(path))) => {
            state.checkpoint_path = path;
            Task::none()
        }
        CreateMsg::CheckpointPicked(Ok(None)) => Task::none(),
        CreateMsg::CheckpointPicked(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::Size(v) => { state.size = v; Task::none() }
        CreateMsg::Steps(v) => { state.steps = v; Task::none() }
        CreateMsg::Cfg(v) => { state.cfg_scale = v; Task::none() }
        CreateMsg::StepCache(v) => { state.step_cache = v; Task::none() }
        CreateMsg::Seed(v) => { state.seed = v; Task::none() }
        CreateMsg::TextEncoder(v) => { state.text_encoder = v; Task::none() }
        CreateMsg::TextEncoder2(v) => { state.text_encoder_2 = v; Task::none() }
        CreateMsg::Vae(v) => { state.vae = v; Task::none() }
        CreateMsg::LoraPath(v) => { state.lora_path = v; Task::none() }
        CreateMsg::LoraStrength(v) => { state.lora_strength = v; Task::none() }
        CreateMsg::Frames(v) => { state.frames = v; Task::none() }
        CreateMsg::Fps(v) => { state.fps = v; Task::none() }
        CreateMsg::VideoQuant(v) => { state.video_quant = v; Task::none() }
        CreateMsg::VideoLowNoise(v) => { state.video_low_noise = v; Task::none() }
        CreateMsg::VideoFormat(v) => { state.video_format = v; Task::none() }
        CreateMsg::VideoStartImage(v) => { state.video_start_image = v; Task::none() }
        CreateMsg::PickVideoStartImage => {
            Task::perform(crate::modelpicker::pick(base.to_owned(), "file"), |r| Message::Create(CreateMsg::VideoStartImagePicked(r)))
        }
        CreateMsg::VideoStartImagePicked(Ok(Some(path))) => {
            state.video_start_image = path;
            Task::none()
        }
        CreateMsg::VideoStartImagePicked(Ok(None)) => Task::none(),
        CreateMsg::VideoStartImagePicked(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::CancelVideo => {
            state.video_progress = Some("Cancelling…".into());
            let b = base.to_owned();
            Task::perform(cancel_video_job(b), |r| Message::Create(CreateMsg::VideoCancelled(r)))
        }
        CreateMsg::VideoCancelled(Ok(true)) => {
            state.video_progress = Some("Cancellation requested…".into());
            Task::none()
        }
        CreateMsg::VideoCancelled(Ok(false)) => {
            state.video_progress = Some("No active video job".into());
            Task::none()
        }
        CreateMsg::VideoCancelled(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::PollVideoStatus => {
            if !state.busy || state.tab != CreateTab::Video {
                return Task::none();
            }
            let b = base.to_owned();
            Task::perform(fetch_video_status(b), |r| Message::Create(CreateMsg::VideoStatusLoaded(r)))
        }
        CreateMsg::VideoStatusLoaded(Ok((running, stage, step, total))) => {
            if state.busy && !running {
                // (the server has not taken the request yet, or its answer is on the way)
                return poll_video_later(base);
            }
            if state.busy {
                state.video_progress = Some(if stage == "denoise" && total > 0 {
                    format!("Denoising step {step}/{total}")
                } else if !stage.is_empty() {
                    format!("Stage: {stage}")
                } else {
                    "Running…".into()
                });
                return poll_video_later(base);
            }
            Task::none()
        }
        // (one answer that got lost must not end the progress of a video that takes minutes)
        CreateMsg::VideoStatusLoaded(Err(_)) => if state.busy { poll_video_later(base) } else { Task::none() },
        CreateMsg::PreviewTick => {
            if !state.preview_frames.is_empty() {
                state.preview_at = (state.preview_at + 1) % state.preview_frames.len();
                state.preview = Some(state.preview_frames[state.preview_at].clone());
            }
            Task::none()
        }
        CreateMsg::ApplyMediaPreset(preset) => {
            match preset {
                "square_512" => { state.size = "512x512".into(); state.steps = "8".into(); }
                "portrait" => { state.size = "512x768".into(); state.steps = "12".into(); }
                "hd_1024" => { state.size = "1024x1024".into(); state.steps = "8".into(); }
                "quality" => { state.steps = "20".into(); state.cfg_scale = "3.5".into(); }
                "wan_832x480" => { state.size = "832x480".into(); state.frames = "17".into(); state.fps = "16".into(); state.steps = "20".into(); state.cfg_scale = "5.0".into(); }
                "wan_1280x704" => { state.size = "1280x704".into(); state.frames = "33".into(); state.fps = "16".into(); state.steps = "20".into(); state.cfg_scale = "5.0".into(); }
                "wan_fast" => { state.size = "512x512".into(); state.frames = "9".into(); state.fps = "16".into(); state.steps = "10".into(); state.cfg_scale = "5.0".into(); }
                _ => {}
            }
            Task::none()
        }
        CreateMsg::Generate => {
            if state.busy {
                return Task::none();
            }
            let is_video = state.tab == CreateTab::Video;
            if state.checkpoint_path.trim().is_empty() {
                state.error = Some(if is_video {
                    "Specify a local Wan diffusers directory, single file, or Hugging Face repo id (e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers).".into()
                } else {
                    "Specify a local diffusers directory path or Hugging Face repo id (e.g. Tongyi-MAI/Z-Image-Turbo).".into()
                });
                return Task::none();
            }
            let start_image = state.video_start_image.trim();
            if is_video && !start_image.is_empty() {
                if let Err(e) = std::fs::metadata(start_image).and_then(|_| std::fs::File::open(start_image)) {
                    state.error = Some(format!("The start image {start_image} cannot be read: {e}"));
                    return Task::none();
                }
            }
            state.busy = true;
            state.error = None;
            state.media_status = None;
            state.video_progress = is_video.then(|| "Starting Wan pipeline…".into());
            let req = build_media_body(state);
            let url = base.to_owned();
            let gen_task = Task::perform(run_generate(url.clone(), is_video, req), |r| Message::Create(CreateMsg::Generated(r)));
            if is_video {
                return Task::batch([gen_task, poll_video_later(&url)]);
            }
            gen_task
        }
        CreateMsg::Generated(res) => {
            state.busy = false;
            state.video_progress = None;
            match res {
                Ok(out) => {
                    state.preview_fps = out.fps;
                    state.preview_at = 0;
                    state.preview_frames = out.frames.into_iter().map(|(w, h, rgba)| img_widget::Handle::from_rgba(w, h, rgba)).collect();
                    state.preview = if let Some(first) = state.preview_frames.first() {
                        Some(first.clone())
                    } else if out.png_bytes.is_empty() {
                        None
                    } else {
                        Some(img_widget::Handle::from_bytes(out.png_bytes.clone()))
                    };
                    state.preview_bytes = (!out.png_bytes.is_empty()).then_some(out.png_bytes);
                    state.preview_file = out.file;
                    let extra = match (&out.gif_url, &out.avi_url) {
                        (Some(g), Some(a)) => format!(" · URL: {g} · AVI: {a}"),
                        (Some(g), None) => format!(" · URL: {g}"),
                        _ => String::new(),
                    };
                    state.preview_info = Some(format!("{}{}", out.summary, extra));
                    return Task::perform(fetch_gallery(base.to_owned()), |r| Message::Create(CreateMsg::GalleryLoaded(r)));
                }
                Err(e) => state.error = Some(e),
            }
            Task::none()
        }
        CreateMsg::GalleryLoaded(Ok(items)) => {
            let mut tasks = Vec::new();
            for item in items.iter().take(6) {
                if !state.gallery_thumbs.contains_key(&item.file) {
                    if let Some(path) = thumb_path_for(item) {
                        let key = item.file.clone();
                        let b = base.to_owned();
                        tasks.push(Task::perform(fetch_bytes(b, path), move |r| {
                            Message::Create(CreateMsg::ThumbLoaded(key.clone(), r))
                        }));
                    }
                }
            }
            // Drop cached thumbs for deleted entries so memory stays bounded.
            state.gallery_thumbs.retain(|k, _| items.iter().any(|it| it.file == *k));
            state.gallery = items;
            Task::batch(tasks)
        }
        CreateMsg::GalleryLoaded(Err(_)) => Task::none(),
        CreateMsg::ThumbLoaded(file, Ok(bytes)) => {
            state.gallery_thumbs.insert(file, img_widget::Handle::from_bytes(bytes));
            Task::none()
        }
        CreateMsg::ThumbLoaded(_, Err(_)) => Task::none(),
        CreateMsg::ExportMedia(file) => {
            state.error = None;
            state.media_status = None;
            Task::perform(download_media_to_disk(base.to_owned(), file), |r| Message::Create(CreateMsg::MediaExported(r)))
        }
        CreateMsg::ExportPreview => {
            state.error = None;
            state.media_status = None;
            let Some(bytes) = state.preview_bytes.clone() else {
                return Task::none();
            };
            let name = state
                .preview_file
                .clone()
                .filter(|f| !f.trim().is_empty())
                .unwrap_or_else(|| "fllm_preview.png".to_owned());
            Task::perform(async move { save_media_bytes(&downloads_dir(), &name, &bytes) }, |r| {
                Message::Create(CreateMsg::MediaExported(r))
            })
        }
        CreateMsg::MediaExported(Ok(path)) => {
            state.media_status = Some(format!("Saved to {path}"));
            Task::none()
        }
        CreateMsg::MediaExported(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::DeleteMedia(file) => {
            let url = base.to_owned();
            state.gallery_thumbs.remove(&file);
            Task::perform(delete_gallery_item(url, file), |r| Message::Create(CreateMsg::GalleryLoaded(r)))
        }
        CreateMsg::ArenaPrompt(v) => { state.arena_prompt = v; Task::none() }
        CreateMsg::ArenaModelA(v) => { state.arena_model_a = v; Task::none() }
        CreateMsg::ArenaTempA(v) => { state.arena_temp_a = v; Task::none() }
        CreateMsg::ArenaModelB(v) => { state.arena_model_b = v; Task::none() }
        CreateMsg::ArenaTempB(v) => { state.arena_temp_b = v; Task::none() }
        CreateMsg::RefreshArenaModels => {
            if state.arena_models_busy {
                return Task::none();
            }
            state.arena_models_busy = true;
            state.arena_models_note = None;
            Task::perform(fetch_provider_models(base.to_owned()), |r| Message::Create(CreateMsg::ArenaModelsLoaded(r)))
        }
        CreateMsg::ArenaModelsLoaded(Ok(models)) => {
            state.arena_models_busy = false;
            state.arena_models_note = Some(if models.is_empty() {
                "No cloud/external provider models configured. Configure them in Settings -> Providers or use 'default' for the loaded local model.".into()
            } else {
                format!("{} external provider model(s) ready — click a chip below to assign Side A or Side B.", models.len())
            });
            state.arena_providers = models;
            Task::none()
        }
        CreateMsg::ArenaModelsLoaded(Err(e)) => {
            state.arena_models_busy = false;
            state.arena_models_note = Some(format!("Could not load provider models: {e}"));
            Task::none()
        }
        CreateMsg::ArenaBlind(v) => { state.arena_blind = v; Task::none() }
        CreateMsg::RunArena => {
            if state.arena_busy || state.arena_prompt.trim().is_empty() {
                return Task::none();
            }
            state.arena_busy = true;
            state.error = None;
            state.arena_winner = None;
            let b = base.to_owned();
            let prompt = state.arena_prompt.clone();
            let ma = state.arena_model_a.clone();
            let ta = state.arena_temp_a.trim().parse::<f64>().unwrap_or(0.2);
            let mb = state.arena_model_b.clone();
            let tb = state.arena_temp_b.trim().parse::<f64>().unwrap_or(0.9);
            Task::perform(run_arena(b, prompt, ma, ta, mb, tb), |r| Message::Create(CreateMsg::ArenaDone(r)))
        }
        CreateMsg::ArenaDone(Ok((a, b))) => {
            state.arena_busy = false;
            state.arena_a = Some(a);
            state.arena_b = Some(b);
            Task::none()
        }
        CreateMsg::ArenaDone(Err(e)) => {
            state.arena_busy = false;
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::ArenaPick(who) => {
            if state.arena_winner.as_deref() == Some(who) {
                return Task::none();
            }
            match state.arena_winner.as_deref() {
                Some("Side A") => state.arena_votes_a = state.arena_votes_a.saturating_sub(1),
                Some("Side B") => state.arena_votes_b = state.arena_votes_b.saturating_sub(1),
                Some("Tie") => state.arena_votes_tie = state.arena_votes_tie.saturating_sub(1),
                _ => {}
            }
            match who {
                "Side A" => state.arena_votes_a += 1,
                "Side B" => state.arena_votes_b += 1,
                "Tie" => state.arena_votes_tie += 1,
                _ => {}
            }
            state.arena_winner = Some(who.to_owned());
            Task::none()
        }
        CreateMsg::RecipeFormat(v) => { state.recipe_format = v; Task::none() }
        CreateMsg::RecipeSaveAs(v) => { state.recipe_save_as = v; Task::none() }
        CreateMsg::RecipeSystem(v) => { state.recipe_system = v; Task::none() }
        CreateMsg::RecipePath(v) => { state.recipe_path = v; Task::none() }
        CreateMsg::PickRecipeFile => {
            Task::perform(crate::modelpicker::pick(base.to_owned(), "file"), |r| Message::Create(CreateMsg::RecipeFilePicked(r)))
        }
        CreateMsg::RecipeFilePicked(Ok(Some(path))) => {
            state.recipe_path = path;
            state.recipe_status = None;
            Task::none()
        }
        CreateMsg::RecipeFilePicked(Ok(None)) => Task::none(),
        CreateMsg::RecipeFilePicked(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::ExtractRecipeFile => {
            if state.recipe_extract_busy || state.recipe_path.trim().is_empty() {
                return Task::none();
            }
            state.recipe_extract_busy = true;
            state.error = None;
            state.recipe_status = None;
            let path = state.recipe_path.trim().to_owned();
            Task::perform(extract_recipe_file(base.to_owned(), path), |r| Message::Create(CreateMsg::RecipeExtracted(r)))
        }
        CreateMsg::RecipeExtracted(Ok((text, note))) => {
            state.recipe_extract_busy = false;
            state.recipe_text = text;
            state.recipe_status = Some(note);
            Task::none()
        }
        CreateMsg::RecipeExtracted(Err(e)) => {
            state.recipe_extract_busy = false;
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::RecipeText(v) => { state.recipe_text = v; Task::none() }
        CreateMsg::BuildRecipe => {
            if state.recipe_busy {
                return Task::none();
            }
            state.recipe_busy = true;
            state.error = None;
            let mut body = json!({
                "format": state.recipe_format,
                "save_as": state.recipe_save_as,
                "path": state.recipe_path,
                "text": state.recipe_text,
            });
            if !state.recipe_system.trim().is_empty() {
                body["system"] = json!(state.recipe_system.trim());
            }
            Task::perform(run_recipe(base.to_owned(), body), |r| Message::Create(CreateMsg::RecipeDone(r)))
        }
        CreateMsg::RecipeDone(Ok(out)) => {
            state.recipe_busy = false;
            state.recipe_out = Some(out);
            Task::perform(fetch_datasets(base.to_owned()), |r| Message::Create(CreateMsg::DatasetsLoaded(r)))
        }
        CreateMsg::RecipeDone(Err(e)) => {
            state.recipe_busy = false;
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::DatasetsLoaded(Ok(list)) => {
            state.datasets = list;
            Task::none()
        }
        CreateMsg::DatasetsLoaded(Err(_)) => Task::none(),
        CreateMsg::LoadDataset(name) => {
            state.error = None;
            Task::perform(load_dataset_text(base.to_owned(), name), |r| Message::Create(CreateMsg::DatasetTextLoaded(r)))
        }
        CreateMsg::DatasetTextLoaded(Ok(txt)) => {
            state.recipe_out = Some(RecipeOutput {
                examples: txt.lines().filter(|l| !l.trim().is_empty()).count() as u64,
                format: state.recipe_format.clone(),
                saved_path: None,
                preview: txt.lines().take(10).collect::<Vec<_>>().join("\n"),
            });
            Task::none()
        }
        CreateMsg::DatasetTextLoaded(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::DeleteDataset(name) => {
            Task::perform(delete_dataset_item(base.to_owned(), name), |r| Message::Create(CreateMsg::DatasetsLoaded(r)))
        }
    }
}

pub fn build_media_body(state: &CreateState) -> Value {
    let mut body = json!({
        "prompt": state.prompt,
        "negative_prompt": state.negative_prompt,
        "size": state.size,
        "steps": state.steps.trim().parse::<u64>().unwrap_or(8),
        "cfg_scale": state.cfg_scale.trim().parse::<f64>().unwrap_or(3.5),
    });
    if !state.checkpoint_path.trim().is_empty() {
        body["model"] = json!(state.checkpoint_path.trim());
    }
    // empty or 0 is off; the engine answers a number outside 0 to 1 with the reason
    if let Ok(threshold) = state.step_cache.trim().replace(',', ".").parse::<f64>() {
        if threshold != 0.0 {
            body["step_cache"] = json!(threshold);
        }
    }
    if let Ok(seed) = state.seed.trim().parse::<u64>() {
        body["seed"] = json!(seed);
    }
    if !state.text_encoder.trim().is_empty() {
        body["text_encoder"] = json!(state.text_encoder.trim());
    }
    if !state.text_encoder_2.trim().is_empty() {
        body["text_encoder_2"] = json!(state.text_encoder_2.trim());
    }
    if !state.vae.trim().is_empty() {
        body["vae"] = json!(state.vae.trim());
    }
    if !state.lora_path.trim().is_empty() {
        let strength = state.lora_strength.trim().parse::<f64>().unwrap_or(1.0);
        body["loras"] = json!([{ "path": state.lora_path.trim(), "strength": strength }]);
    }
    if state.tab == CreateTab::Video {
        body["num_frames"] = json!(state.frames.trim().parse::<u64>().unwrap_or(17));
        body["fps"] = json!(state.fps.trim().parse::<u64>().unwrap_or(16));
        body["guidance"] = json!(state.cfg_scale.trim().parse::<f64>().unwrap_or(5.0));
        let fmt = state.video_format.trim();
        body["response_format"] = json!(if fmt.is_empty() { "apng" } else { fmt });
        if !state.video_low_noise.trim().is_empty() {
            body["model_low_noise"] = json!(state.video_low_noise.trim());
        }
        if !state.video_quant.trim().is_empty() {
            body["quant"] = json!(state.video_quant.trim());
        }
        let img_path = state.video_start_image.trim();
        if !img_path.is_empty() {
            if let Ok(bytes) = std::fs::read(img_path) {
                let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                body["image"] = json!(b64);
            }
        }
    }
    body
}

fn poll_video_later(base: &str) -> Task<Message> {
    let base = base.to_owned();
    Task::perform(
        async move {
            tokio::time::sleep(std::time::Duration::from_millis(700)).await;
            fetch_video_status(base).await
        },
        |r| Message::Create(CreateMsg::VideoStatusLoaded(r)),
    )
}

/// Width of the video in the preview; its frames are kept in this size.
const PREVIEW_WIDTH: u32 = 440;

/// The frames of an animated PNG as RGBA, no wider than the preview. Empty for a PNG with one picture.
fn animation_frames(png: &[u8]) -> Vec<(u32, u32, Vec<u8>)> {
    use image::AnimationDecoder as _;
    let Ok(decoder) = image::codecs::png::PngDecoder::new(std::io::Cursor::new(png)) else { return Vec::new() };
    if !decoder.is_apng().unwrap_or(false) {
        return Vec::new();
    }
    let Ok(animation) = decoder.apng() else { return Vec::new() };
    animation
        .into_frames()
        .map_while(Result::ok)
        .map(|f| {
            let full = f.into_buffer();
            let (w, h) = full.dimensions();
            let small = if w > PREVIEW_WIDTH {
                image::imageops::resize(&full, PREVIEW_WIDTH, (h * PREVIEW_WIDTH / w).max(1), image::imageops::FilterType::Triangle)
            } else {
                full
            };
            (small.width(), small.height(), small.into_raw())
        })
        .collect()
}

async fn fetch_video_status(base: String) -> Result<(bool, String, usize, usize), String> {
    let v = crate::models::get_json(&base, "/api/studio/media/video/status").await?;
    Ok((
        v["running"].as_bool().unwrap_or(false),
        v["stage"].as_str().unwrap_or_default().to_owned(),
        v["step"].as_u64().unwrap_or(0) as usize,
        v["total_steps"].as_u64().unwrap_or(0) as usize,
    ))
}

async fn cancel_video_job(base: String) -> Result<bool, String> {
    let v = crate::models::post(&base, "/api/studio/media/video/cancel", json!({})).await?;
    Ok(v["cancelled"].as_bool().unwrap_or(false))
}

/// Relative server URL of the PNG thumbnail for a gallery item, if any.
pub fn thumb_path_for(item: &GalleryItem) -> Option<String> {
    if !item.preview_url.trim().is_empty() {
        return Some(item.preview_url.clone());
    }
    if item.kind == "image" && !item.url.trim().is_empty() {
        return Some(item.url.clone());
    }
    if item.kind == "image" && !item.file.trim().is_empty() {
        return Some(format!("/api/studio/media/file/{}", crate::modelpicker::urlencode(&item.file)));
    }
    None
}

fn downloads_dir() -> std::path::PathBuf {
    dirs::download_dir().or_else(dirs::home_dir).unwrap_or_else(|| std::path::PathBuf::from("."))
}

/// Writes `bytes` into `dir/name`, stripping any directory components from `name`.
pub fn save_media_bytes(dir: &std::path::Path, name: &str, bytes: &[u8]) -> Result<String, String> {
    let clean = std::path::Path::new(name)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty() && !s.contains(".."))
        .ok_or_else(|| "invalid filename".to_owned())?;
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create folder {}: {e}", dir.display()))?;
    let path = dir.join(clean);
    std::fs::write(&path, bytes).map_err(|e| format!("cannot save {}: {e}", path.display()))?;
    Ok(path.display().to_string())
}

async fn fetch_bytes(base: String, rel_path: String) -> Result<Vec<u8>, String> {
    let url = if rel_path.starts_with("http://") || rel_path.starts_with("https://") {
        rel_path
    } else {
        format!("{base}{rel_path}")
    };
    let resp = reqwest::Client::new()
        .get(url)
        .send()
        .await
        .map_err(|e| format!("no server at {base}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("the server answered {}", resp.status()));
    }
    resp.bytes().await.map(|b| b.to_vec()).map_err(|e| e.to_string())
}

async fn download_media_to_disk(base: String, file: String) -> Result<String, String> {
    let bytes = fetch_bytes(base, format!("/api/studio/media/file/{}", crate::modelpicker::urlencode(&file))).await?;
    save_media_bytes(&downloads_dir(), &file, &bytes)
}

async fn run_generate(base: String, video: bool, body: Value) -> Result<GeneratedMedia, String> {
    let endpoint = if video { "/v1/videos/generations" } else { "/v1/images/generations" };
    let v = crate::models::post(&base, endpoint, body).await?;
    let first = v
        .pointer("/data/0")
        .ok_or("server returned no generated media")?;
    let url_str = first.get("url").and_then(Value::as_str).map(str::to_owned);
    let container = first.get("container").and_then(Value::as_str).unwrap_or_default();
    let png_bytes = if video {
        if container == "apng" {
            if let Some(ref u) = url_str {
                fetch_bytes(base.clone(), u.clone()).await.map_err(|e| format!("the video is finished, but could not be fetched: {e}"))?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        }
    } else {
        let b64 = first
            .get("b64_json")
            .and_then(Value::as_str)
            .ok_or("missing PNG preview bytes from server")?;
        base64::engine::general_purpose::STANDARD
            .decode(b64)
            .map_err(|e| format!("base64 decode error: {e}"))?
    };
    let (png_bytes, frames) = if video && !png_bytes.is_empty() {
        tokio::task::spawn_blocking(move || {
            let frames = animation_frames(&png_bytes);
            (png_bytes, frames)
        })
        .await
        .map_err(|e| e.to_string())?
    } else {
        (png_bytes, Vec::new())
    };
    let family = first.get("family").and_then(Value::as_str).unwrap_or("unknown");
    let source = first.get("weight_source").and_then(Value::as_str).unwrap_or("unknown");
    let quant = first.get("weight_quant").and_then(Value::as_str).unwrap_or("f32");
    let dev = first.get("device").and_then(Value::as_str).unwrap_or("cpu");
    let fallbacks = first
        .get("cpu_fallbacks")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    let fb_note = if fallbacks.is_empty() {
        String::new()
    } else {
        format!(" · cpu_fallbacks=[{fallbacks}]")
    };
    let reused = first.get("steps_reused").and_then(Value::as_u64).unwrap_or(0);
    let fb_note = if reused > 0 { format!("{fb_note} · {reused} passes from the step cache") } else { fb_note };
    let ms = first
        .get("elapsed_ms")
        .and_then(Value::as_u64)
        .or_else(|| first.pointer("/stage_ms/total_ms").and_then(Value::as_f64).map(|x| x.round() as u64))
        .unwrap_or(0);
    let seed = first.get("seed").and_then(Value::as_u64).unwrap_or(0);
    let file = url_str
        .as_deref()
        .and_then(|u| u.rsplit('/').next())
        .map(str::to_owned);
    let files_used = first
        .get("files_used")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    let files_note = if files_used.is_empty() {
        String::new()
    } else {
        format!(" · files=[{files_used}]")
    };
    let summary = if video {
        let nf = first.get("num_frames").and_then(Value::as_u64).unwrap_or(0);
        let fps = first.get("fps").and_then(Value::as_u64).unwrap_or(0);
        format!("Video · {family} ({container}, {quant}) · {nf}f @ {fps}fps · {dev}{fb_note} · seed {seed} · {ms} ms")
    } else {
        format!("Image · {family} ({source}, {quant}) · {dev}{fb_note} · seed {seed} · {ms} ms{files_note}")
    };
    Ok(GeneratedMedia {
        kind: if video { "video".into() } else { "image".into() },
        png_bytes,
        frames,
        fps: first.get("fps").and_then(Value::as_u64).map_or(16, |f| f.clamp(1, 60) as u32),
        file,
        summary,
        gif_url: url_str,
        avi_url: first.get("avi_url").and_then(Value::as_str).map(str::to_owned),
    })
}

async fn fetch_gallery(base: String) -> Result<Vec<GalleryItem>, String> {
    let v = crate::models::get_json(&base, "/api/studio/media").await?;
    let items = v
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|it| GalleryItem {
            id: it["id"].as_str().unwrap_or_default().to_owned(),
            file: it["file"].as_str().unwrap_or_default().to_owned(),
            kind: it["kind"].as_str().unwrap_or("image").to_owned(),
            prompt: it["prompt"].as_str().unwrap_or_default().to_owned(),
            size: format!("{}x{}", it["width"].as_u64().unwrap_or(0), it["height"].as_u64().unwrap_or(0)),
            family: it["family"].as_str().unwrap_or_default().to_owned(),
            url: it["url"].as_str().unwrap_or_default().to_owned(),
            preview_url: it["preview_url"].as_str().unwrap_or_default().to_owned(),
            avi_url: it["avi_url"].as_str().unwrap_or_default().to_owned(),
        })
        .collect();
    Ok(items)
}

async fn delete_gallery_item(base: String, file: String) -> Result<Vec<GalleryItem>, String> {
    let client = reqwest::Client::new();
    let url = format!("{base}/api/studio/media/file/{}", crate::modelpicker::urlencode(&file));
    let resp = client.delete(url).send().await.map_err(|e| format!("no server at {base}: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let data: Value = resp.json().await.unwrap_or(Value::Null);
        let msg = data.pointer("/error/message").and_then(Value::as_str).or_else(|| data.get("error").and_then(Value::as_str));
        return Err(msg.map(str::to_string).unwrap_or_else(|| format!("the server answered {status}")));
    }
    fetch_gallery(base).await
}

/// Parses `GET /api/studio/providers/models` into selectable Arena entries.
pub fn parse_provider_models(v: &Value) -> Vec<ArenaProviderModel> {
    v.get("models")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|m| {
                    let provider = m.get("provider").and_then(Value::as_str)?.trim();
                    let id = m.get("id").and_then(Value::as_str)?.trim();
                    if provider.is_empty() || id.is_empty() {
                        return None;
                    }
                    let provider_name = m
                        .get("provider_name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or(provider);
                    Some(ArenaProviderModel {
                        provider: provider.to_owned(),
                        provider_name: provider_name.to_owned(),
                        id: id.to_owned(),
                        spec: format!("provider:{provider}:{id}"),
                        label: format!("{provider_name} · {id}"),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Resolves an Arena model specifier into `(endpoint_path, request_body)`.
/// Values starting with `provider:<provider_id>:<model_id>` route through `/api/studio/providers/chat`;
/// everything else goes to the local `/v1/chat/completions` server.
pub fn arena_request_spec(model: &str, temp: f64, prompt: &str) -> (&'static str, Value) {
    let trimmed = model.trim();
    let mut inner = json!({
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "max_tokens": 512,
        "stream": false
    });
    if let Some(rest) = trimmed.strip_prefix("provider:") {
        if let Some((provider_id, model_id)) = rest.split_once(':') {
            if !provider_id.is_empty() && !model_id.is_empty() {
                inner["model"] = json!(model_id);
                return (
                    "/api/studio/providers/chat",
                    json!({ "provider": provider_id, "request": inner }),
                );
            }
        }
    }
    if !trimmed.is_empty() && trimmed != "default" {
        inner["model"] = json!(trimmed);
    }
    ("/v1/chat/completions", inner)
}

async fn fetch_provider_models(base: String) -> Result<Vec<ArenaProviderModel>, String> {
    let v = crate::models::get_json(&base, "/api/studio/providers/models").await?;
    Ok(parse_provider_models(&v))
}

async fn call_arena_one(base: String, label: String, model: String, temp: f64, prompt: String) -> Result<ArenaSide, String> {
    let started = std::time::Instant::now();
    let (endpoint, body) = arena_request_spec(&model, temp, &prompt);
    let resp = crate::models::post(&base, endpoint, body).await?;
    let text = resp
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let tokens = resp.pointer("/usage/completion_tokens").and_then(Value::as_u64).unwrap_or(0);
    let elapsed_ms = started.elapsed().as_millis().max(1) as u64;
    let tok_s = (tokens as f64) / ((elapsed_ms as f64) / 1000.0);
    Ok(ArenaSide { label, text, elapsed_ms, tokens, tok_s })
}

async fn run_arena(
    base: String,
    prompt: String,
    ma: String,
    ta: f64,
    mb: String,
    tb: f64,
) -> Result<(ArenaSide, ArenaSide), String> {
    let (ra, rb) = tokio::join!(
        call_arena_one(base.clone(), format!("Side A ({ma}, T={ta:.2})"), ma, ta, prompt.clone()),
        call_arena_one(base, format!("Side B ({mb}, T={tb:.2})"), mb, tb, prompt),
    );
    Ok((ra?, rb?))
}

/// Formats a human-readable summary of `/api/studio/extract`.
pub fn format_extract_status(name: &str, v: &Value) -> String {
    let pages = v.get("pages").and_then(Value::as_u64);
    let truncated = v.get("truncated").and_then(Value::as_bool).unwrap_or(false);
    let chars = v.get("text").and_then(Value::as_str).map(|s| s.len()).unwrap_or(0);
    let mut parts = vec![format!("Extracted {chars} chars from {name}")];
    if let Some(p) = pages {
        parts.push(format!("{p} page(s)"));
    }
    if truncated {
        parts.push("truncated to server limit".into());
    }
    parts.join(" · ")
}

async fn extract_recipe_file(base: String, path: String) -> Result<(String, String), String> {
    let bytes = std::fs::read(&path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let name = std::path::Path::new(&path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("document.txt")
        .to_owned();
    let url = format!("{base}/api/studio/extract?name={}", crate::modelpicker::urlencode(&name));
    let resp = reqwest::Client::new()
        .post(url)
        .body(bytes)
        .send()
        .await
        .map_err(|e| format!("no server at {base}: {e}"))?;
    let status = resp.status();
    let data: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        let msg = data
            .pointer("/error/message")
            .and_then(Value::as_str)
            .or_else(|| data.get("error").and_then(Value::as_str));
        return Err(msg.map(str::to_string).unwrap_or_else(|| format!("extract failed ({status})")));
    }
    let text = data.get("text").and_then(Value::as_str).unwrap_or_default().to_owned();
    if text.trim().is_empty() {
        return Err(format!("no text could be extracted from {name}"));
    }
    Ok((text, format_extract_status(&name, &data)))
}

async fn run_recipe(base: String, body: Value) -> Result<RecipeOutput, String> {
    let v = crate::models::post(&base, "/api/studio/tune/recipe", body).await?;
    Ok(RecipeOutput {
        examples: v["examples"].as_u64().unwrap_or(0),
        format: v["format"].as_str().unwrap_or("chatml").to_owned(),
        saved_path: v["saved_path"].as_str().map(str::to_owned),
        preview: v["jsonl"].as_str().unwrap_or_default().lines().take(6).collect::<Vec<_>>().join("\n"),
    })
}

async fn fetch_datasets(base: String) -> Result<Vec<DatasetItem>, String> {
    let v = crate::models::get_json(&base, "/api/studio/tune/datasets").await?;
    let items = v
        .get("datasets")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|d| DatasetItem {
            name: d["name"].as_str().unwrap_or_default().to_owned(),
            bytes: d["bytes"].as_u64().unwrap_or(0),
            examples: d["examples"].as_u64().unwrap_or(0),
        })
        .collect();
    Ok(items)
}

async fn load_dataset_text(base: String, name: String) -> Result<String, String> {
    let url = format!("{base}/api/studio/tune/datasets/{}", crate::modelpicker::urlencode(&name));
    let resp = reqwest::Client::new().get(url).send().await.map_err(|e| format!("no server at {base}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("the server answered {}", resp.status()));
    }
    resp.text().await.map_err(|e| e.to_string())
}

async fn delete_dataset_item(base: String, name: String) -> Result<Vec<DatasetItem>, String> {
    let url = format!("{base}/api/studio/tune/datasets/{}", crate::modelpicker::urlencode(&name));
    let resp = reqwest::Client::new().delete(url).send().await.map_err(|e| format!("no server at {base}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("the server answered {}", resp.status()));
    }
    fetch_datasets(base).await
}

pub fn page<'a>(state: &'a CreateState, t: Tokens) -> Element<'a, Message> {
    let tab_btn = |label: &'static str, tab: CreateTab| {
        let active = state.tab == tab;
        button(text(label).size(13).color(if active { t.on_primary } else { t.fg_soft }))
            .on_press(Message::Create(CreateMsg::Tab(tab)))
            .padding([6, 14])
            .style(move |th, st| {
                if active {
                    theme::primary_button(t)(th, st)
                } else {
                    theme::secondary_button(t)(th, st)
                }
            })
    };

    let tabs = row![
        tab_btn("Image Studio", CreateTab::Image),
        tab_btn("Video Studio", CreateTab::Video),
        tab_btn("Model Arena", CreateTab::Arena),
        tab_btn("Data Recipes", CreateTab::Recipes),
    ]
    .spacing(8);

    let err_banner: Element<'_, Message> = if let Some(err) = &state.error {
        container(text(err.as_str()).size(13).color(t.danger))
            .padding([8, 12])
            .style(theme::card(t, theme::R_SM, false))
            .into()
    } else {
        Space::new().height(0).into()
    };

    let body: Element<'_, Message> = match state.tab {
        CreateTab::Image | CreateTab::Video => media_view(state, t),
        CreateTab::Arena => arena_view(state, t),
        CreateTab::Recipes => recipe_view(state, t),
    };

    scrollable(
        column![
            row![
                text("Studio Create & Workbench").size(22).font(Font { weight: iced::font::Weight::Semibold, ..Font::DEFAULT }).color(t.fg),
                Space::new().width(Length::Fill),
                text("100% Pure Rust · Zero Python").size(12).color(t.muted),
            ]
            .align_y(Alignment::Center),
            tabs,
            err_banner,
            body,
        ]
        .spacing(16)
        .padding(24)
        .max_width(1040),
    )
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}

fn input_field<'a>(
    _t: Tokens,
    placeholder: &'a str,
    val: &'a str,
    on_change: impl Fn(String) -> CreateMsg + 'a,
) -> Element<'a, Message> {
    text_input(placeholder, val)
        .on_input(move |s| Message::Create(on_change(s)))
        .size(14)
        .padding([8, 10])
        .into()
}

fn media_view<'a>(state: &'a CreateState, t: Tokens) -> Element<'a, Message> {
    let is_video = state.tab == CreateTab::Video;
    if is_video {
        let preset_btn = |label: &'static str, preset: &'static str| {
            button(text(label).size(12).color(t.fg_soft))
                .on_press(Message::Create(CreateMsg::ApplyMediaPreset(preset)))
                .padding([4, 10])
                .style(theme::secondary_button(t))
        };
        let presets = row![
            preset_btn("Fast 512×512 · 9f", "wan_fast"),
            preset_btn("Standard 832×480 · 17f", "wan_832x480"),
            preset_btn("HD 1280×704 · 33f", "wan_1280x704"),
        ]
        .spacing(6);
        let mut controls = column![
            text("Prompt").size(12).color(t.muted),
            input_field(t, "Describe the video scene and motion…", &state.prompt, CreateMsg::Prompt),
            presets,
            text("Negative Prompt & Wan Checkpoint (local dir, HF repo id, or owner/repo:file.gguf)").size(12).color(t.muted),
            row![
                input_field(t, "Negative prompt (optional)", &state.negative_prompt, CreateMsg::NegativePrompt),
                input_field(t, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", &state.checkpoint_path, CreateMsg::CheckpointPath),
                button(text("Browse…").size(12).color(t.fg_soft))
                    .on_press(Message::Create(CreateMsg::PickCheckpoint))
                    .padding([8, 12])
                    .style(theme::secondary_button(t)),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
            row![
                column![text("Size").size(11).color(t.muted), input_field(t, "832x480", &state.size, CreateMsg::Size)].spacing(4).width(Length::Fill),
                column![text("Frames").size(11).color(t.muted), input_field(t, "17", &state.frames, CreateMsg::Frames)].spacing(4).width(74),
                column![text("FPS").size(11).color(t.muted), input_field(t, "16", &state.fps, CreateMsg::Fps)].spacing(4).width(64),
                column![text("Steps").size(11).color(t.muted), input_field(t, "20", &state.steps, CreateMsg::Steps)].spacing(4).width(68),
                column![text("Guidance").size(11).color(t.muted), input_field(t, "5.0", &state.cfg_scale, CreateMsg::Cfg)].spacing(4).width(74),
                column![text("Seed").size(11).color(t.muted), input_field(t, "random", &state.seed, CreateMsg::Seed)].spacing(4).width(100),
            ]
            .spacing(10),
            row![
                column![text("Quant (auto/q4_k/q8_0/bf16/f32)").size(11).color(t.muted), input_field(t, "auto", &state.video_quant, CreateMsg::VideoQuant)].spacing(4).width(Length::Fill),
                column![text("Format (apng / avi)").size(11).color(t.muted), input_field(t, "apng", &state.video_format, CreateMsg::VideoFormat)].spacing(4).width(120),
                column![text("Step cache").size(11).color(t.muted), input_field(t, "off", &state.step_cache, CreateMsg::StepCache)].spacing(4).width(96),
            ]
            .spacing(10),
            row![
                input_field(t, "Second file (Wan2.2 A14B low noise, optional)", &state.video_low_noise, CreateMsg::VideoLowNoise),
                input_field(t, "Optional start image path (PNG/JPEG/WebP for Wan2.2-TI2V I2V)", &state.video_start_image, CreateMsg::VideoStartImage),
                button(text("Pick Image…").size(12).color(t.fg_soft))
                    .on_press(Message::Create(CreateMsg::PickVideoStartImage))
                    .padding([8, 12])
                    .style(theme::secondary_button(t)),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        ]
        .spacing(10);

        let go_btn = button(text(if state.busy { "Generating Video…" } else { "Generate Video" }).size(14).color(t.on_primary))
            .on_press_maybe((!state.busy).then_some(Message::Create(CreateMsg::Generate)))
            .padding([10, 18])
            .style(theme::primary_button(t));
        let mut actions = row![go_btn].spacing(10).align_y(Alignment::Center);
        if state.busy {
            actions = actions.push(
                button(text("Cancel").size(13).color(t.fg_soft))
                    .on_press(Message::Create(CreateMsg::CancelVideo))
                    .padding([10, 14])
                    .style(theme::secondary_button(t)),
            );
        }
        if let Some(prog) = &state.video_progress {
            actions = actions.push(text(prog.as_str()).size(12).color(t.muted));
        }
        controls = controls.push(actions);
        if let Some(status) = &state.media_status {
            controls = controls.push(text(status.as_str()).size(12).color(t.ok));
        }

        let form_card = card(
            t,
            "Pure-Rust Video Generation (Wan2.1 / Wan2.2 / A14B)",
            controls.into(),
        );

        let preview_card: Element<'_, Message> = if let Some(handle) = &state.preview {
            let info = state.preview_info.as_deref().unwrap_or("Generated APNG preview");
            card(
                t,
                "Generated Video",
                column![
                    img_widget(handle.clone()).width(Length::Fixed(440.0)),
                    row![
                        text(info).size(12).color(t.muted).width(Length::Fill),
                        button(text("Save / Export").size(12).color(t.fg_soft))
                            .on_press(Message::Create(CreateMsg::ExportPreview))
                            .padding([6, 12])
                            .style(theme::secondary_button(t)),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                ]
                .spacing(10)
                .into(),
            )
        } else if let Some(info) = &state.preview_info {
            let mut c = column![text(info.as_str()).size(12).color(t.muted)].spacing(8);
            if let Some(file) = &state.preview_file {
                c = c.push(
                    button(text(format!("Download {file}")).size(12).color(t.fg_soft))
                        .on_press(Message::Create(CreateMsg::ExportMedia(file.clone())))
                        .padding([6, 12])
                        .style(theme::secondary_button(t)),
                );
            }
            card(t, "Generated Video", c.into())
        } else {
            Space::new().height(0).into()
        };

        return column![form_card, preview_card].spacing(14).into();
    }
    let preset_btn = |label: &'static str, preset: &'static str| {
        button(text(label).size(12).color(t.fg_soft))
            .on_press(Message::Create(CreateMsg::ApplyMediaPreset(preset)))
            .padding([4, 10])
            .style(theme::secondary_button(t))
    };
    let presets = row![
        preset_btn("512×512 Fast", "square_512"),
        preset_btn("Portrait 512×768", "portrait"),
        preset_btn("HD 1024×1024", "hd_1024"),
        preset_btn("Quality 20 steps", "quality"),
    ]
    .spacing(6);
    let mut controls = column![
        text("Prompt").size(12).color(t.muted),
        input_field(t, "Describe what to generate…", &state.prompt, CreateMsg::Prompt),
        presets,
        text("Negative Prompt & Diffusers Checkpoint (required local directory or HF repo id, e.g. Tongyi-MAI/Z-Image-Turbo)").size(12).color(t.muted),
        row![
            input_field(t, "Negative prompt (optional; ignored at CFG 0)", &state.negative_prompt, CreateMsg::NegativePrompt),
            input_field(t, "Diffusers directory or Tongyi-MAI/Z-Image-Turbo", &state.checkpoint_path, CreateMsg::CheckpointPath),
            button(text("Browse…").size(12).color(t.fg_soft))
                .on_press(Message::Create(CreateMsg::PickCheckpoint))
                .padding([8, 12])
                .style(theme::secondary_button(t)),
        ]
        .spacing(10)
        .align_y(Alignment::Center),
        row![
            column![text("Size").size(11).color(t.muted), input_field(t, "1024x1024", &state.size, CreateMsg::Size)].spacing(4).width(Length::Fill),
            column![text("Steps").size(11).color(t.muted), input_field(t, "8", &state.steps, CreateMsg::Steps)].spacing(4).width(80),
            column![text("CFG").size(11).color(t.muted), input_field(t, "0.0", &state.cfg_scale, CreateMsg::Cfg)].spacing(4).width(80),
            column![text("Step cache").size(11).color(t.muted), input_field(t, "off", &state.step_cache, CreateMsg::StepCache)].spacing(4).width(80),
            column![text("Seed").size(11).color(t.muted), input_field(t, "random", &state.seed, CreateMsg::Seed)].spacing(4).width(120),
        ]
        .spacing(10),
        text("Optional Component Overrides & LoRA (leave blank for ungated defaults)").size(11).color(t.muted),
        row![
            input_field(t, "text_encoder (Qwen3-4B / clip_l)", &state.text_encoder, CreateMsg::TextEncoder),
            input_field(t, "text_encoder_2 (T5-XXL for FLUX)", &state.text_encoder_2, CreateMsg::TextEncoder2),
            input_field(t, "vae (ae.safetensors)", &state.vae, CreateMsg::Vae),
        ]
        .spacing(10),
        row![
            input_field(t, "LoRA .safetensors (diffusers / ComfyUI / kohya)", &state.lora_path, CreateMsg::LoraPath),
            input_field(t, "1.0", &state.lora_strength, CreateMsg::LoraStrength),
        ]
        .spacing(10),
    ]
    .spacing(10);

    let action_label = if state.busy {
        "Generating in Pure Rust…"
    } else {
        "Generate Image (PNG)"
    };
    let go_btn = button(text(action_label).size(14).color(t.on_primary))
        .on_press_maybe((!state.busy).then_some(Message::Create(CreateMsg::Generate)))
        .padding([10, 18])
        .style(theme::primary_button(t));
    controls = controls.push(go_btn);
    if let Some(status) = &state.media_status {
        controls = controls.push(text(status.as_str()).size(12).color(t.ok));
    }

    let form_card = card(
        t,
        "Pure-Rust Image Generation (Diffusers Checkpoint Required)",
        controls.into(),
    );

    let preview_card: Element<'_, Message> = if let Some(handle) = &state.preview {
        let mut inner = column![
            img_widget(handle.clone()).width(Length::Fixed(440.0)),
        ]
        .spacing(8);
        if let Some(info) = &state.preview_info {
            inner = inner.push(text(info.as_str()).size(12).color(t.muted));
        }
        if state.preview_bytes.is_some() {
            inner = inner.push(
                button(text("Save PNG to Downloads").size(12).color(t.fg_soft))
                    .on_press(Message::Create(CreateMsg::ExportPreview))
                    .padding([6, 12])
                    .style(theme::secondary_button(t)),
            );
        }
        card(t, "Preview", inner.into())
    } else {
        card(
            t,
            "Preview",
            text("Generated image or video keyframe preview appears here. Works standalone or with local GGUF/Safetensors DiT checkpoints (Z-Image, FLUX, Qwen-Image, LTX-2.5, Wan2).")
                .size(13)
                .color(t.muted)
                .into(),
        )
    };

    let gallery_rows: Element<'_, Message> = if state.gallery.is_empty() {
        text("No generated images or videos yet.").size(12).color(t.muted).into()
    } else {
        state
            .gallery
            .iter()
            .take(6)
            .fold(column![].spacing(8), |col, g| {
                let thumb: Element<'_, Message> = if let Some(handle) = state.gallery_thumbs.get(&g.file) {
                    img_widget(handle.clone()).width(Length::Fixed(64.0)).height(Length::Fixed(64.0)).into()
                } else {
                    container(text(if g.kind == "video" { "VID" } else { "IMG" }).size(10).color(t.muted))
                        .center_x(Length::Fixed(64.0))
                        .center_y(Length::Fixed(64.0))
                        .style(theme::inset(t))
                        .into()
                };
                let mut btns = row![].spacing(6).align_y(Alignment::Center);
                if !g.file.is_empty() {
                    btns = btns.push(
                        button(text("Save").size(11).color(t.fg_soft))
                            .on_press(Message::Create(CreateMsg::ExportMedia(g.file.clone())))
                            .padding([4, 8])
                            .style(theme::secondary_button(t)),
                    );
                }
                if !g.avi_url.is_empty() {
                    if let Some(avi_file) = g.avi_url.rsplit('/').next().filter(|s| !s.is_empty()) {
                        btns = btns.push(
                            button(text("Save AVI").size(11).color(t.fg_soft))
                                .on_press(Message::Create(CreateMsg::ExportMedia(avi_file.to_owned())))
                                .padding([4, 8])
                                .style(theme::secondary_button(t)),
                        );
                    }
                }
                btns = btns.push(
                    button(text("Delete").size(11).color(t.danger))
                        .on_press(Message::Create(CreateMsg::DeleteMedia(g.file.clone())))
                        .padding([4, 8])
                        .style(theme::secondary_button(t)),
                );
                col.push(
                    row![
                        thumb,
                        column![
                            text(format!("[{}] {} ({})", g.kind, g.size, g.family)).size(12).color(t.fg),
                            text(g.prompt.as_str()).size(11).color(t.muted),
                        ]
                        .spacing(2)
                        .width(Length::Fill),
                        btns,
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                )
            })
            .into()
    };

    column![
        form_card,
        preview_card,
        card(t, "Recent Creations", gallery_rows),
    ]
    .spacing(14)
    .into()
}

fn arena_view<'a>(state: &'a CreateState, t: Tokens) -> Element<'a, Message> {
    let mut provider_rows = column![].spacing(6);
    if let Some(note) = &state.arena_models_note {
        provider_rows = provider_rows.push(text(note.as_str()).size(11).color(t.muted));
    }
    if !state.arena_providers.is_empty() {
        let mut chips = row![].spacing(6);
        for pm in state.arena_providers.iter().take(6) {
            chips = chips.push(
                container(
                    row![
                        text(pm.label.as_str()).size(11).color(t.fg_soft),
                        button(text("A").size(10).color(t.primary))
                            .on_press(Message::Create(CreateMsg::ArenaModelA(pm.spec.clone())))
                            .padding([2, 6])
                            .style(theme::secondary_button(t)),
                        button(text("B").size(10).color(t.primary))
                            .on_press(Message::Create(CreateMsg::ArenaModelB(pm.spec.clone())))
                            .padding([2, 6])
                            .style(theme::secondary_button(t)),
                    ]
                    .spacing(4)
                    .align_y(Alignment::Center),
                )
                .padding([3, 6])
                .style(theme::inset(t)),
            );
        }
        provider_rows = provider_rows.push(chips.wrap());
    }

    let setup = card(
        t,
        "Side-by-Side Model & Sampling Arena",
        column![
            input_field(t, "Enter prompt to race Side A vs Side B…", &state.arena_prompt, CreateMsg::ArenaPrompt),
            row![
                column![
                    text("Side A Model ('default', local id, or provider:id:model)").size(11).color(t.muted),
                    input_field(t, "default", &state.arena_model_a, CreateMsg::ArenaModelA),
                    text("Temp A").size(11).color(t.muted),
                    input_field(t, "0.2", &state.arena_temp_a, CreateMsg::ArenaTempA),
                ]
                .spacing(6)
                .width(Length::Fill),
                column![
                    text("Side B Model ('default', local id, or provider:id:model)").size(11).color(t.muted),
                    input_field(t, "default", &state.arena_model_b, CreateMsg::ArenaModelB),
                    text("Temp B").size(11).color(t.muted),
                    input_field(t, "0.9", &state.arena_temp_b, CreateMsg::ArenaTempB),
                ]
                .spacing(6)
                .width(Length::Fill),
            ]
            .spacing(12),
            provider_rows,
            row![
                button(text(if state.arena_busy { "Running Arena…" } else { "Race Both Sides" }).size(14).color(t.on_primary))
                    .on_press_maybe((!state.arena_busy).then_some(Message::Create(CreateMsg::RunArena)))
                    .padding([9, 18])
                    .style(theme::primary_button(t)),
                button(text(if state.arena_blind { "Blind A/B: On" } else { "Blind A/B: Off" }).size(13).color(t.fg_soft))
                    .on_press(Message::Create(CreateMsg::ArenaBlind(!state.arena_blind)))
                    .padding([9, 14])
                    .style(theme::secondary_button(t)),
                button(text(if state.arena_models_busy { "Loading models…" } else { "Refresh provider models" }).size(12).color(t.fg_soft))
                    .on_press_maybe((!state.arena_models_busy).then_some(Message::Create(CreateMsg::RefreshArenaModels)))
                    .padding([9, 12])
                    .style(theme::secondary_button(t)),
            ]
            .spacing(10),
        ]
        .spacing(10)
        .into(),
    );

    let blind_hidden = state.arena_blind && state.arena_winner.is_none();
    let side_card = |title: &'static str, side: Option<&'a ArenaSide>, pick: &'static str| -> Element<'a, Message> {
        let inner: Element<'a, Message> = if let Some(s) = side {
            let shown_label = if blind_hidden { format!("Blind {title} (vote to reveal)") } else { s.label.clone() };
            column![
                text(shown_label).size(14).color(t.fg),
                text(format!("{} tok · {:.1} tok/s · {} ms", s.tokens, s.tok_s, s.elapsed_ms)).size(12).color(t.muted),
                text(s.text.as_str()).size(13).color(t.fg_soft),
                button(text(if state.arena_winner.as_deref() == Some(pick) { "Selected Winner" } else { "Vote Winner" }).size(12))
                    .on_press(Message::Create(CreateMsg::ArenaPick(pick)))
                    .padding([6, 12])
                    .style(theme::secondary_button(t)),
            ]
            .spacing(8)
            .into()
        } else {
            text(format!("{title}: run an Arena comparison above to inspect speed & answer quality side by side."))
                .size(13)
                .color(t.muted)
                .into()
        };
        container(card(t, title, inner)).width(Length::Fill).into()
    };

    column![
        setup,
        row![
            side_card("Side A", state.arena_a.as_ref(), "Side A"),
            side_card("Side B", state.arena_b.as_ref(), "Side B"),
        ]
        .spacing(12),
        row![
            text(format!(
                "Votes — Side A: {} · Tie: {} · Side B: {}",
                state.arena_votes_a, state.arena_votes_tie, state.arena_votes_b
            ))
            .size(12)
            .color(t.muted),
            Space::new().width(Length::Fill),
            button(text(if state.arena_winner.as_deref() == Some("Tie") { "Selected Tie" } else { "Vote Tie" }).size(12))
                .on_press_maybe((state.arena_a.is_some() && state.arena_b.is_some()).then_some(Message::Create(CreateMsg::ArenaPick("Tie"))))
                .padding([6, 12])
                .style(theme::secondary_button(t)),
        ]
        .align_y(Alignment::Center),
    ]
    .spacing(14)
    .into()
}

fn recipe_view<'a>(state: &'a CreateState, t: Tokens) -> Element<'a, Message> {
    let path_row = row![
        input_field(t, "/path/to/notes.pdf", &state.recipe_path, CreateMsg::RecipePath),
        button(text("Browse…").size(12).color(t.fg_soft))
            .on_press(Message::Create(CreateMsg::PickRecipeFile))
            .padding([8, 12])
            .style(theme::secondary_button(t)),
        button(text(if state.recipe_extract_busy { "Extracting…" } else { "Extract text" }).size(12).color(t.fg_soft))
            .on_press_maybe((!state.recipe_extract_busy && !state.recipe_path.trim().is_empty()).then_some(Message::Create(CreateMsg::ExtractRecipeFile)))
            .padding([8, 12])
            .style(theme::secondary_button(t)),
    ]
    .spacing(8)
    .align_y(Alignment::Center);

    let mut form_col = column![
        row![
            column![text("Format (chatml | alpaca | sharegpt)").size(11).color(t.muted), input_field(t, "chatml", &state.recipe_format, CreateMsg::RecipeFormat)].spacing(4).width(Length::Fill),
            column![text("Save JSONL Name").size(11).color(t.muted), input_field(t, "custom_dataset.jsonl", &state.recipe_save_as, CreateMsg::RecipeSaveAs)].spacing(4).width(Length::Fill),
        ]
        .spacing(10),
        text("Optional System Prompt").size(11).color(t.muted),
        input_field(t, "You are a helpful assistant.", &state.recipe_system, CreateMsg::RecipeSystem),
        text("Optional Input File Path (.pdf, .docx, .md, .txt, .json — click Extract text to inspect or leave blank to use text below)").size(11).color(t.muted),
        path_row,
    ]
    .spacing(10);
    if let Some(status) = &state.recipe_status {
        form_col = form_col.push(text(status.as_str()).size(12).color(t.ok));
    }
    form_col = form_col
        .push(text("Source Q&A / TAB Pairs / Knowledge Blocks (blank line separates examples)").size(11).color(t.muted))
        .push(input_field(t, "Q: ... / A: ... or prompt<TAB>completion (blank line separates blocks)", &state.recipe_text, CreateMsg::RecipeText))
        .push(
            button(text(if state.recipe_busy { "Building Dataset…" } else { "Build .jsonl Dataset Recipe" }).size(14).color(t.on_primary))
                .on_press_maybe((!state.recipe_busy).then_some(Message::Create(CreateMsg::BuildRecipe)))
                .padding([9, 18])
                .style(theme::primary_button(t)),
        );

    let form = card(t, "Fine-Tuning Data Recipes (.jsonl Builder)", form_col.into());

    let out_card: Element<'_, Message> = if let Some(out) = &state.recipe_out {
        card(
            t,
            "Generated Recipe",
            column![
                text(format!("Built {} {} examples{}", out.examples, out.format, out.saved_path.as_deref().map(|p| format!(" -> {p}")).unwrap_or_default())).size(13).color(t.ok),
                text(out.preview.as_str()).size(12).color(t.fg_soft),
            ]
            .spacing(6)
            .into(),
        )
    } else {
        card(
            t,
            "Generated Recipe",
            text("Convert local markdown, notes, PDFs, or Q&A text into clean ChatML / Alpaca / ShareGPT .jsonl datasets without Python.").size(13).color(t.muted).into(),
        )
    };

    let datasets_list: Element<'_, Message> = if state.datasets.is_empty() {
        text("No saved .jsonl datasets yet. Build a recipe above to save one.").size(12).color(t.muted).into()
    } else {
        state.datasets.iter().fold(column![].spacing(6), |col, d| {
            col.push(
                row![
                    text(format!("{} ({} rows · {} KB)", d.name, d.examples, d.bytes.div_ceil(1024)))
                        .size(12)
                        .color(t.fg_soft)
                        .width(Length::Fill),
                    button(text("Preview").size(11).color(t.fg_soft))
                        .on_press(Message::Create(CreateMsg::LoadDataset(d.name.clone())))
                        .padding([4, 8])
                        .style(theme::secondary_button(t)),
                    button(text("Delete").size(11).color(t.danger))
                        .on_press(Message::Create(CreateMsg::DeleteDataset(d.name.clone())))
                        .padding([4, 8])
                        .style(theme::secondary_button(t)),
                ]
                .spacing(6)
                .align_y(Alignment::Center),
            )
        })
        .into()
    };

    column![form, out_card, card(t, "Saved Datasets", datasets_list)].spacing(14).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_state_switches_tabs_and_builds_video_payload() {
        let mut s = CreateState::default();
        assert_eq!(s.tab, CreateTab::Image);
        s.tab = CreateTab::Video;
        s.frames = "17".into();
        s.fps = "16".into();
        s.seed = "123".into();
        s.video_quant = "q4_k".into();
        assert!(build_media_body(&s).get("model_low_noise").is_none());
        s.video_low_noise = " owner/repo:low.gguf ".into();
        assert_eq!(build_media_body(&s)["model_low_noise"], "owner/repo:low.gguf");
        s.video_format = "avi".into();
        let body = build_media_body(&s);
        assert_eq!(body["num_frames"], json!(17));
        assert_eq!(body["fps"], json!(16));
        assert_eq!(body["seed"], json!(123));
        assert_eq!(body["quant"], json!("q4_k"));
        assert_eq!(body["response_format"], json!("avi"));
        assert_eq!(body["guidance"], json!(3.5));
    }

    #[test]
    fn step_cache_is_sent_for_pictures_and_videos_when_set() {
        let mut s = CreateState::default();
        assert!(build_media_body(&s).get("step_cache").is_none(), "off by default");
        for (typed, sent) in [("0", None), ("0.0", None), ("abc", None), ("0.12", Some(0.12)), (" 0,2 ", Some(0.2)), ("7", Some(7.0))] {
            let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::StepCache(typed.into()));
            assert_eq!(build_media_body(&s).get("step_cache").and_then(Value::as_f64), sent, "{typed:?}");
        }
        s.tab = CreateTab::Video;
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::StepCache("0.15".into()));
        assert_eq!(build_media_body(&s).get("step_cache").and_then(Value::as_f64), Some(0.15));
    }

    #[test]
    fn a_generated_video_is_played_and_its_progress_survives_a_lost_answer() {
        let mut png_bytes = Vec::new();
        {
            let mut e = png::Encoder::new(&mut png_bytes, 880, 4);
            e.set_color(png::ColorType::Rgb);
            e.set_animated(3, 0).unwrap();
            let mut w = e.write_header().unwrap();
            (0..3u8).for_each(|i| w.write_image_data(&[i * 100; 880 * 4 * 3]).unwrap());
        }
        let frames = animation_frames(&png_bytes);
        assert_eq!(frames.iter().map(|f| (f.0, f.1, f.2[0])).collect::<Vec<_>>(), [(440, 2, 0), (440, 2, 100), (440, 2, 200)]);
        assert!(animation_frames(b"no picture").is_empty());

        let mut s = CreateState { busy: true, tab: CreateTab::Video, ..CreateState::default() };
        let out = GeneratedMedia { kind: "video".into(), png_bytes, frames, fps: 8, file: None, summary: String::new(), gif_url: None, avi_url: None };
        let base = "http://127.0.0.1:9";
        assert!(update(&mut s, base, CreateMsg::VideoStatusLoaded(Err("gone".into()))).units() > 0);
        assert!(update(&mut s, base, CreateMsg::VideoStatusLoaded(Ok((false, String::new(), 0, 0)))).units() > 0);
        let _ = update(&mut s, base, CreateMsg::Generated(Ok(out)));
        assert_eq!((s.preview_frames.len(), s.preview_at, s.preview_fps, s.busy), (3, 0, 8, false));
        for want in [1, 2, 0] {
            let _ = update(&mut s, base, CreateMsg::PreviewTick);
            assert_eq!(s.preview_at, want);
        }
        assert_eq!(update(&mut s, base, CreateMsg::VideoStatusLoaded(Err("gone".into()))).units(), 0);

        s.checkpoint_path = "model".into();
        s.video_start_image = "/no/such/picture.png".into();
        let _ = update(&mut s, base, CreateMsg::Generate);
        assert!(!s.busy && s.error.as_deref().unwrap_or_default().contains("/no/such/picture.png"));
    }

    #[test]
    fn create_presets_and_blind_arena_toggle_update_state() {
        let mut s = CreateState::default();
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::ApplyMediaPreset("hd_1024"));
        assert_eq!(s.size, "1024x1024");
        assert_eq!(s.steps, "8");
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::Generate);
        assert!(s.error.as_deref().unwrap_or_default().contains("diffusers"));
        s.tab = CreateTab::Video;
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::ApplyMediaPreset("wan_832x480"));
        assert_eq!(s.size, "832x480");
        assert_eq!(s.frames, "17");
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::Generate);
        assert!(s.error.as_deref().unwrap_or_default().contains("Wan"));
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::ArenaBlind(true));
        assert!(s.arena_blind);
    }

    #[test]
    fn gallery_thumb_path_prefers_preview_url_then_image_url_then_file() {
        let vid = GalleryItem {
            id: "1".into(),
            file: "clip.gif".into(),
            kind: "video".into(),
            prompt: "p".into(),
            size: "512x512".into(),
            family: "flow".into(),
            url: "/api/studio/media/file/clip.gif".into(),
            preview_url: "/api/studio/media/file/clip.png".into(),
            avi_url: "/api/studio/media/file/clip.avi".into(),
        };
        assert_eq!(thumb_path_for(&vid).as_deref(), Some("/api/studio/media/file/clip.png"));
        let img = GalleryItem { preview_url: String::new(), kind: "image".into(), url: String::new(), file: "a b.png".into(), ..vid.clone() };
        assert_eq!(thumb_path_for(&img).as_deref(), Some("/api/studio/media/file/a%20b.png"));
        let vid_no_preview = GalleryItem { preview_url: String::new(), ..vid };
        assert_eq!(thumb_path_for(&vid_no_preview), None);
    }

    #[test]
    fn save_media_bytes_strips_traversal_and_writes_clean_file() {
        let dir = std::env::temp_dir().join(format!("fllm-media-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let saved = save_media_bytes(&dir, "../evil/shot.png", b"PNG").unwrap();
        assert!(saved.ends_with("shot.png"));
        assert_eq!(std::fs::read(&saved).unwrap(), b"PNG");
        assert!(save_media_bytes(&dir, "..", b"PNG").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arena_routes_provider_models_and_parses_provider_list() {
        let list = json!({"models": [
            {"provider": "openrouter", "provider_name": "OpenRouter", "id": "qwen/qwen3-coder"},
            {"provider": "", "id": "bad"},
            {"provider": "openai", "id": "gpt-4o-mini"}
        ]});
        let parsed = parse_provider_models(&list);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].spec, "provider:openrouter:qwen/qwen3-coder");
        assert_eq!(parsed[1].label, "openai · gpt-4o-mini");

        let (ep_cloud, body_cloud) = arena_request_spec("provider:openrouter:qwen/qwen3-coder", 0.3, "hi");
        assert_eq!(ep_cloud, "/api/studio/providers/chat");
        assert_eq!(body_cloud["provider"], "openrouter");
        assert_eq!(body_cloud["request"]["model"], "qwen/qwen3-coder");

        let (ep_local, body_local) = arena_request_spec("default", 0.7, "hi");
        assert_eq!(ep_local, "/v1/chat/completions");
        assert!(body_local.get("model").is_none());
    }

    #[test]
    fn format_extract_status_reports_chars_pages_and_truncation() {
        let msg = format_extract_status("spec.pdf", &json!({"text": "hello", "pages": 3, "truncated": true}));
        assert_eq!(msg, "Extracted 5 chars from spec.pdf · 3 page(s) · truncated to server limit");
    }
}
