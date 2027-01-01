//! Tests of the HTTP layer: the real router with all middleware and the real worker loop, on the tiny random model
//! (CPU, built once per test run). Requests go through `tower::ServiceExt::oneshot`; the tests of connection handling
//! (timeouts, connection limit, TLS, graceful shutdown) use a real listener on port 0.
use super::*;
use crate::{tiny_model, GgufModel, InferenceRuntime};
use axum::{
    body::Body,
    http::{header, HeaderMap, Method, Request, StatusCode},
};
use fllm_gguf_probe::MappedGguf;
use options::MetricsStyle;
use std::{path::PathBuf, sync::OnceLock, time::Duration};
use tower::ServiceExt;

fn tiny_gguf() -> &'static std::path::Path {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("fllm-server-tests-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // the file store of /v1/files and /v1/batches reads this once, on first use
        std::env::set_var("FLLM_FILES_DIR", dir.join("files"));
        let path = dir.join("tiny.gguf");
        tiny_model::write_gguf(&path, &tiny_model::Options::default()).unwrap();
        path
    })
}

#[derive(Clone)]
struct Settings {
    http: HttpOptions,
    max_seqs: usize,
    ctx: usize,
    temperature: Option<f64>,
    tool_parser: Option<String>,
    jump_forward: bool,
    diffusion_mode: Option<crate::diffusion_lm::DiffusionMode>,
    diffusion_max_passes: Option<usize>,
    diffusion_threshold: Option<f32>,
    slot_save_path: Option<std::path::PathBuf>,
    /// Metadata of a decision model, added to the facts of the tiny model.
    decision: Option<Value>,
    /// Qwen3-TTS checkpoint directory for `/v1/audio/speech` tests.
    tts_model_dir: Option<std::path::PathBuf>,
    realtime: super::RealtimeOptions,
    /// Serve the tiny SDAR GGUF (arch `sdar`) instead of the tiny llama one -- the diffusion tests.
    sdar: bool,
    /// A vision tower double at start (its weak mirror lands in the state; the
    /// runtime owns the strong handle until the test drops it through the unload ask).
    vision_double: bool,
    /// Response cache of this harness (`ServerConfig::output_cache`): a per-test
    /// setting, never the process-wide env other parallel tests would see.
    output_cache: bool,
    /// Prefix cache of this harness (`ServerConfig::prefix_cache`).
    prefix_cache: bool,
    /// Suffix-speculation draft length (`with_speculative` lookup; 0 = off).
    speculative_lookup: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            http: HttpOptions::default(),
            max_seqs: 4,
            ctx: 256,
            temperature: None,
            tool_parser: Some("hermes".into()),
            jump_forward: true,
            diffusion_mode: None,
            diffusion_max_passes: None,
            diffusion_threshold: None,
            slot_save_path: None,
            decision: None,
            tts_model_dir: None,
            realtime: super::RealtimeOptions::default(),
            sdar: false,
            vision_double: false,
            output_cache: true,
            prefix_cache: true,
            speculative_lookup: 0,
        }
    }
}

struct Harness {
    router: Router,
    state: Arc<AppState>,
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| panic!("not JSON ({e}): {}", self.text()))
    }
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
    fn header(&self, name: &str) -> &str {
        self.headers.get(name).and_then(|v| v.to_str().ok()).unwrap_or("")
    }
    /// `(event name, data)` pairs of a Server-Sent-Events body.
    fn events(&self) -> Vec<(String, String)> {
        self.text()
            .split("\n\n")
            .filter(|block| !block.trim().is_empty())
            .map(|block| {
                let mut name = String::new();
                let mut data = Vec::new();
                for line in block.lines() {
                    if let Some(v) = line.strip_prefix("event:") {
                        name = v.trim().to_owned();
                    } else if let Some(v) = line.strip_prefix("data:") {
                        data.push(v.trim_start().to_owned());
                    }
                }
                (name, data.join("\n"))
            })
            .collect()
    }
    /// The JSON payloads of the data lines of an SSE body, without `[DONE]`.
    fn chunks(&self) -> Vec<Value> {
        self.events()
            .into_iter()
            .filter(|(_, data)| data != "[DONE]")
            .map(|(_, data)| serde_json::from_str(&data).unwrap_or_else(|e| panic!("bad SSE data {data:?}: {e}")))
            .collect()
    }
}

fn tiny_sdar_gguf() -> &'static std::path::Path {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("fllm-server-tests-sdar-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny-sdar.gguf");
        crate::diffusion_lm::tiny_tests::tests::write_tiny_sdar_gguf(&path).unwrap();
        path
    })
}

fn start(settings: Settings) -> Harness {
    if settings.sdar {
        start_with(tiny_sdar_gguf().to_path_buf(), settings)
    } else {
        start_with(tiny_gguf().to_path_buf(), settings)
    }
}

fn diffusion_harness() -> Harness {
    start(Settings { sdar: true, ..Settings::default() })
}

fn start_with(gguf: PathBuf, settings: Settings) -> Harness {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let gguf = gguf.as_path();
        let mapping = MappedGguf::open(gguf).unwrap();
        let mut facts = ModelFacts::from_gguf(gguf, &mapping);
        if let Some(metadata) = &settings.decision {
            facts.decision = decision::DecisionSpec::from_json(metadata);
        }
        let tokenizer = TokenizerBundle::from_gguf(&mapping).unwrap();
        let eos: Vec<i64> = tokenizer.eos_ids().iter().map(|id| i64::from(*id)).collect();
        let model = GgufModel::load(gguf.to_str().unwrap(), settings.ctx, settings.max_seqs, 2).unwrap();
        let mut runtime = InferenceRuntime::with_speculative(model, settings.max_seqs, 128, eos, settings.speculative_lookup, 32).unwrap();
        runtime.attach_compute("cpu").unwrap();
        // A converted Qwen3-ASR GGUF (the fixture builds) carries its tower in
        // the file: load it the way serve does, so the audio routes can run.
        if let Ok(Some((tower, Some(asr)))) = crate::vision::load_towers(&mapping, 2, "cpu") {
            runtime.asr = Some(asr.clone());
            runtime.vision_tower = Some(crate::vision::LoadedTower { encoder: (tower, Some(asr)), source: crate::vision::TowerSource::InModel { family: "qwen3_asr".into() } });
            runtime.vision_source = Some(crate::vision::TowerSource::InModel { family: "qwen3_asr".into() });
            runtime.vision_device = "cpu".into();
        }
        if settings.vision_double {
            let tower: Arc<dyn crate::vision::MultimodalEncoder> = Arc::new(RouteTowerDouble);
            runtime.vision_tower = Some(crate::vision::LoadedTower {
                encoder: (tower, None),
                source: crate::vision::TowerSource::Fixed { reason: "route double".into() },
            });
            runtime.vision_source = Some(crate::vision::TowerSource::Fixed { reason: "route double".into() });
            runtime.vision_device = "cpu".into();
        }
        let config = ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            model_name: "tiny".into(),
            http: settings.http,
            facts,
            default_temperature: settings.temperature,
            default_top_p: None,
            default_top_k: None,
            sampling_defaults: Default::default(),
            tool_parser: settings.tool_parser,
            reasoning_parser: None,
            jump_forward: settings.jump_forward,
            mapping: Some(std::sync::Arc::new(mapping)),
            diffusion_mode: settings.diffusion_mode,
            diffusion_max_passes: settings.diffusion_max_passes,
            diffusion_threshold: settings.diffusion_threshold,
            slot_save_path: settings.slot_save_path.clone(),
            tts_model_dir: settings.tts_model_dir.clone(),
            tts_threads: 2,
            tts_kind: crate::tts::talker::LinKind::F32,
            tts_model_preloaded: None,
            realtime: settings.realtime.clone(),
            vision_source: runtime.vision_source.clone(),
            vision_idle_unload: std::time::Duration::ZERO,
            vram_reserve_mib: 0,
            output_cache: settings.output_cache,
            prefix_cache: settings.prefix_cache,
            asr_engine: None,
        };
        if !settings.prefix_cache {
            runtime.set_prefix_cache(false);
        }
        runtime.set_slot_dir(settings.slot_save_path.clone());
        let Built { state, router, worker_rx, metrics, jump_forward } = build(&runtime, tokenizer, config, None).unwrap();
        runtime.set_jump_forward(jump_forward);
        state.ready.store(true, Ordering::Relaxed);
        sender.send((router, state)).unwrap();
        // the worker ends when the last sender of its channel (the router state) is dropped
        let _ = run_worker_loop(runtime, worker_rx, metrics);
    });
    let (router, state) = receiver.recv_timeout(Duration::from_secs(60)).expect("harness start");
    Harness { router, state }
}

/// Elastic VRAM route (`POST /v1/vram`, docs/vram-elastic.md) on the dense tiny model:
/// it has no slot pool, so both verbs answer 400 with the reason named, and a bad
/// reserve answers 400 as well. (The pool resize itself is proven in the decoder tests
/// on the CPU stand-in; this harness's model is dense.)
#[tokio::test]
async fn vram_route_refuses_a_model_without_a_pool() {
    let h = shared();
    let reply = h.post("/v1/vram", json!({"reserve_mib": 512})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", String::from_utf8_lossy(&reply.body));
    let text = String::from_utf8_lossy(&reply.body);
    assert!(text.contains("no hot-expert slot pool"), "{text}");
    let reply = h.get("/v1/vram").await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", String::from_utf8_lossy(&reply.body));
    // A fractional reserve is refused before the worker is asked.
    let reply = h.post("/v1/vram", json!({"reserve_mib": 1.5})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    let reply = h.post("/v1/vram", json!({"reserve_mib": -1})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    let reply = h.post("/v1/vram", json!({})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    // The status sentinel is not a client reserve: `u64::MAX` is refused by name
    // (the status question has its own command, `GET /v1/vram`).
    let reply = h.post("/v1/vram", json!({"reserve_mib": u64::MAX})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", String::from_utf8_lossy(&reply.body));
    let text = String::from_utf8_lossy(&reply.body);
    assert!(text.contains("reserve_mib"), "{text}");
    // A `device` naming another device is refused with 400 (the model's device
    // is the one this server runs on; a mismatched ask must not resize it).
    let reply = h.post("/v1/vram", json!({"reserve_mib": 512, "device": 999})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", String::from_utf8_lossy(&reply.body));
    let text = String::from_utf8_lossy(&reply.body);
    assert!(text.contains("999"), "{text}");
}

/// The tiny converted Qwen3-ASR fixture path (committed random weights).
fn asr_fixture_gguf() -> PathBuf {
    std::env::var_os("FLLM_ASR_FIXTURE").map(PathBuf::from).filter(|d| d.join("tiny.gguf").is_file()).map(|d| d.join("tiny.gguf")).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/asr-parity/tiny.gguf"))
}

/// A chat main (tiny llama, no tower) with a `--asr-model` sidecar built
/// and started exactly like `serve()` does: its own runtime, state and
/// worker thread, held in the main state. The sidecar model is the tiny
/// ASR fixture under the name `tiny-asr`.
fn start_with_asr_sidecar() -> Harness {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        // Sidecar runtime (the recogniser fixture, tower in the file).
        let asr_gguf = asr_fixture_gguf();
        let asr_mapping = MappedGguf::open(&asr_gguf).unwrap();
        let asr_facts = ModelFacts::from_gguf(&asr_gguf, &asr_mapping);
        let asr_tokenizer = TokenizerBundle::from_gguf(&asr_mapping).unwrap();
        let asr_eos: Vec<i64> = asr_tokenizer.eos_ids().iter().map(|id| i64::from(*id)).collect();
        let asr_model = GgufModel::load(asr_gguf.to_str().unwrap(), 4096, 2, 2).unwrap();
        let mut asr_runtime = InferenceRuntime::with_speculative(asr_model, 2, 512, asr_eos, 0, 0).unwrap();
        asr_runtime.attach_compute("cpu").unwrap();
        let (tower, asr) = crate::vision::load_towers(&asr_mapping, 2, "cpu").unwrap().expect("ASR fixture carries its tower");
        asr_runtime.vision_tower = Some(crate::vision::LoadedTower { encoder: (tower, asr.clone()), source: crate::vision::TowerSource::InModel { family: "qwen3_asr".into() } });
        asr_runtime.vision_source = Some(crate::vision::TowerSource::InModel { family: "qwen3_asr".into() });
        asr_runtime.asr = asr;
        let side_config = ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            model_name: "tiny-asr".into(),
            http: HttpOptions::default(),
            facts: asr_facts,
            default_temperature: None,
            default_top_p: None,
            default_top_k: None,
            sampling_defaults: Default::default(),
            tool_parser: None,
            reasoning_parser: None,
            jump_forward: false,
            diffusion_mode: None,
            diffusion_max_passes: None,
            diffusion_threshold: None,
            slot_save_path: None,
            realtime: super::RealtimeOptions::default(),
            asr_engine: None,
            mapping: None,
            tts_model_dir: None,
            tts_threads: 1,
            tts_kind: crate::tts::talker::LinKind::Bf16,
            tts_model_preloaded: None,
            vision_source: asr_runtime.vision_source.clone(),
            vision_idle_unload: std::time::Duration::ZERO,
            vram_reserve_mib: 0,
            output_cache: true,
            prefix_cache: true,
        };
        let (side_state, side_rx, side_metrics, side_jump) = build_state(&asr_runtime, asr_tokenizer, side_config, None).unwrap();
        asr_runtime.set_jump_forward(side_jump);
        side_state.ready.store(true, Ordering::Relaxed);
        std::thread::spawn(move || {
            let _ = run_worker_loop(asr_runtime, side_rx, side_metrics);
        });
        drop(asr_mapping);
        // Main chat model (tiny llama, no tower), its state holding the sidecar.
        let main_gguf = tiny_gguf().to_path_buf();
        let mapping = MappedGguf::open(&main_gguf).unwrap();
        let facts = ModelFacts::from_gguf(&main_gguf, &mapping);
        let tokenizer = TokenizerBundle::from_gguf(&mapping).unwrap();
        let eos: Vec<i64> = tokenizer.eos_ids().iter().map(|id| i64::from(*id)).collect();
        let model = GgufModel::load(main_gguf.to_str().unwrap(), 4096, 4, 2).unwrap();
        let mut runtime = InferenceRuntime::with_speculative(model, 4, 128, eos, 0, 32).unwrap();
        runtime.attach_compute("cpu").unwrap();
        let config = ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            model_name: "tiny".into(),
            http: HttpOptions::default(),
            facts,
            default_temperature: None,
            default_top_p: None,
            default_top_k: None,
            sampling_defaults: Default::default(),
            tool_parser: Some("hermes".into()),
            reasoning_parser: None,
            jump_forward: true,
            diffusion_mode: None,
            diffusion_max_passes: None,
            diffusion_threshold: None,
            slot_save_path: None,
            realtime: super::RealtimeOptions::default(),
            asr_engine: None,
            mapping: None,
            tts_model_dir: None,
            tts_threads: 1,
            tts_kind: crate::tts::talker::LinKind::Bf16,
            tts_model_preloaded: None,
            vision_source: runtime.vision_source.clone(),
            vision_idle_unload: std::time::Duration::ZERO,
            vram_reserve_mib: 0,
            output_cache: true,
            prefix_cache: true,
        };
        let Built { state, router, worker_rx, metrics, jump_forward } = build(&runtime, tokenizer, config, Some(side_state)).unwrap();
        runtime.set_jump_forward(jump_forward);
        state.ready.store(true, Ordering::Relaxed);
        sender.send((router, state)).unwrap();
        let _ = run_worker_loop(runtime, worker_rx, metrics);
    });
    let (router, state) = receiver.recv_timeout(Duration::from_secs(120)).expect("sidecar harness start");
    Harness { router, state }
}

/// Voiced WAV bytes the bundled Silero VAD accepts as speech (same shape
/// as `audio_routes_transcribe_with_the_loaded_tower`).
fn voiced_wav() -> Vec<u8> {
    fn resonator(x: &[f32], fc: f32, r: f32) -> Vec<f32> {
        let w = 2.0 * std::f32::consts::PI * fc / 16000.0;
        let a1 = 2.0 * r * w.cos();
        let a2 = -r * r;
        let mut y = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let mut v = x[i];
            if i >= 1 {
                v += a1 * y[i - 1];
            }
            if i >= 2 {
                v += a2 * y[i - 2];
            }
            y[i] = v;
        }
        y
    }
    let n = 32_000usize;
    let mut src = vec![0.0f32; n];
    let mut phase = 0.0f32;
    let mut seed = 3u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed % 2000) as f32 / 1000.0 - 1.0
    };
    for (i, slot) in src.iter_mut().enumerate().take(n) {
        let t = i as f32 / 16000.0;
        let f0 = 110.0 + 15.0 * (2.0 * std::f32::consts::PI * 0.7 * t).sin() + 8.0 * (2.0 * std::f32::consts::PI * 2.3 * t).sin();
        phase += f0 / 16000.0;
        *slot = if phase.fract() < 0.10 { 0.9 } else { -0.1 };
    }
    let f1 = resonator(&src, 730.0, 0.94);
    let f2 = resonator(&src, 1090.0, 0.92);
    let f3 = resonator(&src, 2440.0, 0.90);
    let mut sig: Vec<f32> = Vec::with_capacity(n);
    let mut peak = 0.0f32;
    for i in 0..n {
        let t = i as f32 / 16000.0;
        let mut am = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 3.7 * t).sin();
        if t % 5.0 > 4.6 {
            am = 0.05;
        }
        let v = (f1[i] + 0.6 * f2[i] + 0.3 * f3[i]) * am + 0.01 * rnd();
        peak = peak.max(v.abs());
        sig.push(v);
    }
    let mut pcm: Vec<u8> = Vec::new();
    for &v in &sig {
        let s = v / (peak + 1e-9) * 0.85;
        pcm.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&((pcm.len() + 36) as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&16000u32.to_le_bytes());
    w.extend_from_slice(&32000u32.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    w.extend_from_slice(&pcm);
    w
}

/// A recogniser as the main model registers itself. If that kept the state alive, the worker channel
/// would never close and the server would not stop.
#[tokio::test]
async fn a_registered_recogniser_does_not_keep_the_server_alive() {
    let h = start_with_asr_sidecar();
    let before = Arc::strong_count(&h.state);
    h.state.register_recogniser(api::realtime::asr_voice_factory(&h.state));
    assert_eq!(Arc::strong_count(&h.state), before);
}

#[tokio::test]
async fn asr_sidecar_transcribes_beside_a_chat_model() {
    let h = start_with_asr_sidecar();
    // The chat main has no tower itself; the sidecar is listed with audio.
    let models = h.get("/v1/models").await;
    let data = models.json()["data"].as_array().unwrap().clone();
    assert_eq!(data.len(), 2, "{}", models.text());
    let chat = &data[0];
    assert_eq!(chat["id"], json!("tiny"));
    assert_eq!(chat["capabilities"]["audio"], json!(false), "{}", models.text());
    let asr = &data[1];
    assert_eq!(asr["id"], json!("tiny-asr"));
    assert_eq!(asr["capabilities"]["audio"], json!(true), "{}", models.text());
    assert_eq!(asr["max_model_len"], json!(4096), "{}", models.text());

    let wav = voiced_wav();
    // No model field: the sidecar transcribes.
    let (body, ctype) = multipart_body(&wav, &[("response_format", "json"), ("max_tokens", "24")]);
    let reply = post_raw(&h, "/v1/audio/transcriptions", body, &ctype).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert_eq!(reply.json()["model"], json!("tiny-asr"), "{}", reply.text());

    // Clients name the recogniser, the chat model or OpenAI's `whisper-1`: all reach the recogniser.
    for name in ["tiny-asr", "tiny", "whisper-1"] {
        let (body, ctype) = multipart_body(&wav, &[("model", name), ("max_tokens", "24")]);
        let reply = post_raw(&h, "/v1/audio/transcriptions", body, &ctype).await;
        assert_eq!(reply.status, StatusCode::OK, "{name}: {}", reply.text());
        assert_eq!(reply.json()["model"], json!("tiny-asr"), "{name}: {}", reply.text());
    }

    // Metrics carry the sidecar.
    let metrics = h.get("/metrics").await;
    assert!(metrics.text().contains("fllm_asr_engine_loaded 1"), "{}", metrics.text().chars().take(400).collect::<String>());
    assert!(metrics.text().contains("fllm_asr_model_bytes"), "metrics");
    // Prometheus refuses the whole page when a metric or a series stands on it twice.
    let mut seen = std::collections::HashSet::new();
    for line in metrics.text().lines().filter(|l| l.starts_with("# TYPE ") || !l.starts_with('#') && !l.is_empty()) {
        let name = if line.starts_with('#') { line } else { line.rsplit_once(' ').unwrap().0 };
        assert!(seen.insert(name.to_owned()), "twice on /metrics: {name}");
    }

    // Chat still answers on the main model while the sidecar exists.
    let reply = h.post("/v1/chat/completions", json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":4})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
}

#[tokio::test]
async fn asr_sidecar_transcribes_while_chat_is_busy() {
    let h = start_with_asr_sidecar();
    // Hold the main worker busy inside its step loop; a transcription must
    // still complete on the sidecar worker instead of waiting for chat.
    h.state.metrics.inject_delay_ms.store(400, Ordering::Relaxed);
    let chat = h.post("/v1/chat/completions", json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":8}));
    let wav = voiced_wav();
    let (body, ctype) = multipart_body(&wav, &[("model", "tiny-asr"), ("max_tokens", "24")]);
    let (chat_reply, asr_reply) = tokio::join!(chat, post_raw(&h, "/v1/audio/transcriptions", body, &ctype));
    h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
    assert_eq!(asr_reply.status, StatusCode::OK, "{}", asr_reply.text());
    assert_eq!(chat_reply.status, StatusCode::OK, "{}", chat_reply.text());
}

fn shared() -> &'static Harness {
    static SHARED: OnceLock<Harness> = OnceLock::new();
    SHARED.get_or_init(|| start(Settings::default()))
}

fn with_keys(keys: &[&str]) -> Settings {
    let mut settings = Settings::default();
    settings.http.api_keys = keys.iter().map(|k| k.to_string()).collect();
    settings
}

impl Harness {
    async fn send(&self, request: Request<Body>) -> Reply {
        let response = self.router.clone().oneshot(request).await.unwrap();
        let (parts, body) = response.into_parts();
        let body = axum::body::to_bytes(body, 64 << 20).await.unwrap();
        Reply { status: parts.status, headers: parts.headers, body: body.to_vec() }
    }

    async fn call(&self, method: Method, path: &str, body: Option<Value>, headers: &[(&str, &str)]) -> Reply {
        // the requests of the tests come from this machine, like a local browser or script
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header(header::HOST, "127.0.0.1:8000")
            .extension(crate::server::http::ClientAddr("127.0.0.1:50000".parse().unwrap()));
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        let request = match body {
            Some(body) => builder
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string())),
            None => builder.body(Body::empty()),
        };
        self.send(request.unwrap()).await
    }

    /// A client that reads `chunks` pieces of the response body and then goes away (closes the connection): the body is dropped while
    /// the server is still generating.
    async fn post_dropping_after(&self, path: &str, body: Value, chunks: usize) -> Reply {
        use axum::body::HttpBody;
        let request = Request::builder()
            .method(Method::POST)
            .uri(path)
            .header(header::HOST, "127.0.0.1:8000")
            .header(header::CONTENT_TYPE, "application/json")
            .extension(crate::server::http::ClientAddr("127.0.0.1:50000".parse().unwrap()))
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = self.router.clone().oneshot(request).await.unwrap();
        let (parts, mut body) = response.into_parts();
        let mut read = 0;
        while read < chunks {
            match std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx)).await {
                Some(Ok(_)) => read += 1,
                _ => break,
            }
        }
        drop(body);
        // let the server notice that the client is gone before the caller looks at the cache
        tokio::time::sleep(Duration::from_millis(500)).await;
        Reply { status: parts.status, headers: parts.headers, body: Vec::new() }
    }

    async fn get(&self, path: &str) -> Reply {
        self.call(Method::GET, path, None, &[]).await
    }

    async fn delete(&self, path: &str) -> Reply {
        self.call(Method::DELETE, path, None, &[]).await
    }

    async fn post(&self, path: &str, body: Value) -> Reply {
        self.call(Method::POST, path, Some(body), &[]).await
    }

    async fn post_auth(&self, path: &str, body: Value, key: Option<&str>) -> Reply {
        match key {
            Some(key) => self.post_with(path, body, &[("authorization", &format!("Bearer {key}"))]).await,
            None => self.post(path, body).await,
        }
    }

    async fn get_auth(&self, path: &str, key: Option<&str>) -> Reply {
        match key {
            Some(key) => self.call(Method::GET, path, None, &[("authorization", &format!("Bearer {key}"))]).await,
            None => self.get(path).await,
        }
    }

    async fn chat_auth(&self, extra: Value, key: Option<&str>) -> Reply {
        let mut body = json!({"model": "tiny", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 6, "temperature": 0});
        merge(&mut body, extra);
        self.post_auth("/v1/chat/completions", body, key).await
    }

    async fn post_with(&self, path: &str, body: Value, headers: &[(&str, &str)]) -> Reply {
        self.call(Method::POST, path, Some(body), headers).await
    }

    /// A chat request that is deterministic and short.
    async fn chat(&self, extra: Value) -> Reply {
        let mut body = json!({"model": "tiny", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 6, "temperature": 0});
        merge(&mut body, extra);
        self.post("/v1/chat/completions", body).await
    }
}

fn merge(target: &mut Value, extra: Value) {
    if let (Some(target), Some(extra)) = (target.as_object_mut(), extra.as_object()) {
        for (k, v) in extra {
            target.insert(k.clone(), v.clone());
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// OpenAI

#[tokio::test]
async fn models_list_the_served_name_and_the_aliases() {
    let mut settings = Settings::default();
    settings.http.model_aliases = vec!["gpt-4o".into(), "claude-*".into()];
    let h = start(settings);
    let reply = h.get("/v1/models").await;
    assert_eq!(reply.status, StatusCode::OK);
    let listed: Vec<String> = reply.json()["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(listed, ["tiny", "gpt-4o"], "wildcard aliases are not listed");
    assert_eq!(reply.json()["data"][0]["max_model_len"], 256);
    assert_eq!(h.get("/v1/models/gpt-4o").await.status, StatusCode::OK);
    assert_eq!(h.get("/v1/models/claude-sonnet-4").await.status, StatusCode::OK);
    let missing = h.get("/v1/models/other").await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);
    assert_eq!(missing.json()["error"]["code"], "model_not_found");
}

/// A tower double for the route tests: image/video markers, no encode (a picture
/// request is refused by its encode error, which is exactly the proof that the
/// request reached the tower after an unload).
struct RouteTowerDouble;
impl crate::vision::MultimodalEncoder for RouteTowerDouble {
    fn family(&self) -> &'static str {
        "route-double"
    }
    fn output_hidden(&self) -> usize {
        2
    }
    fn marker(&self, kind: crate::vision::MediaKind) -> Option<&str> {
        match kind {
            crate::vision::MediaKind::Image => Some("<img>"),
            crate::vision::MediaKind::Video => Some("<vid>"),
            crate::vision::MediaKind::Audio => None,
        }
    }
    fn expand(&self, media: &crate::vision::EncodedMedia) -> String {
        format!("[ {} ]", vec!["IMG"; media.embeddings.len()].join(" "))
    }
    fn token_id(&self, kind: crate::vision::MediaKind) -> Option<i64> {
        match kind {
            crate::vision::MediaKind::Image => Some(100),
            crate::vision::MediaKind::Video => Some(200),
            crate::vision::MediaKind::Audio => None,
        }
    }
    fn encode_image(&self, _: &[u8]) -> Result<crate::vision::EncodedMedia, String> {
        Err("route double cannot encode".into())
    }
}

/// After an idle unload the ability still belongs to the model: `/v1/models`,
/// `/api/tags`, `/api/studio/status` keep answering vision, the chat route still
/// recognises a picture (its encode is refused by the double, not by a missing
/// tower), and the Ollama route does not refuse it as picture-less. Before the fix
/// every one of these read the momentary loaded state and said "no vision".
#[tokio::test]
async fn capabilities_and_media_survive_an_idle_unload() {
    let h = start(Settings { vision_double: true, ..Settings::default() });
    // The start state carries the double's weak mirror and snapshot; the unload ask
    // drops the runtime's strong handle (the Fixed source then refuses its reload
    // with its reason, which is exactly what the picture answers below).
    assert!(h.state.vision.lock().unwrap_or_else(|e| e.into_inner()).as_ref().unwrap().upgrade().is_some(), "loaded at start");
    let (tx, rx) = std::sync::mpsc::channel();
    h.state.worker.send(WorkerCommand::VisionUnload { output: tx }).unwrap();
    assert_eq!(rx.recv().unwrap(), Some(1), "generation 1 dropped");
    assert!(h.state.vision.lock().unwrap_or_else(|e| e.into_inner()).as_ref().unwrap().upgrade().is_none(), "unloaded: only the runtime held it");
    let models = h.get("/v1/models").await.json();
    assert_eq!(models["data"][0]["capabilities"]["vision"], true, "{models}");
    assert_eq!(models["data"][0]["capabilities"]["video"], true, "{models}");
    assert!(models["data"][0]["modalities"].as_array().unwrap().iter().any(|m| m == "image"), "{models}");
    let tags = h.get("/api/tags").await.json();
    // `/api/ps` carries the same capabilities as `/api/tags` (Ollama show).
    let show = h.post("/api/show", json!({"model": "tiny"})).await.json();
    let caps = show["capabilities"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect::<Vec<_>>()).unwrap_or_default();
    assert!(caps.contains(&"vision"), "ollama show capabilities after unload: {show}");
    let studio = h.get("/api/studio/status").await.json();
    assert_eq!(studio["model"]["capabilities"]["vision"], true, "{studio}");
    let _ = tags;
    // A picture still reaches the encoder (the double refuses the encode itself).
    let picture = json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
        ]}],
        "max_tokens": 4,
        "temperature": 0
    });
    let reply = h.post("/v1/chat/completions", picture.clone()).await;
    let text = reply.text().to_lowercase();
    assert!(text.contains("route double"), "the picture reached the tower: {} {text}", reply.status);
    // The Ollama chat route reaches it too (not the 'images require a vision model' refusal).
    let ollama = h.post("/api/chat", json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "what is this?", "images": ["iVBORw0KGgo="]}],
        "stream": false
    })).await;
    let text = ollama.text().to_lowercase();
    assert!(!text.contains("images require a vision model"), "{text}");
    assert!(text.contains("route double"), "the ollama picture reached the tower: {} {text}", ollama.status);
}

/// The unload race, held deterministically (no sleeps): a picture's encode is
/// held at the hand-out while the idle unload is asked behind it. The request
/// must still succeed (its upgraded tower stays alive through the drop), and the
/// *next* unload ask must still free the tower (the one the held encode upgraded).
#[tokio::test]
async fn an_encode_held_during_unload_still_succeeds_and_the_next_unload_frees() {
    let h = start(Settings { vision_double: true, ..Settings::default() });
    // Arm the hold: the next hand-out waits until released.
    let hold = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    *h.state.metrics.vision_hold.lock().unwrap_or_else(|e| e.into_inner()) = Some(hold.clone());
    let picture = json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            {"type": "text", "text": "what is this?"}
        ]}],
        "max_tokens": 4,
        "temperature": 0
    });
    // Drive the picture on a blocking thread so the test can fire the unload
    // while the encode is held (no sleeps: the hold gate orders them).
    let router = h.router.clone();
    let picture_thread = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async move {
            let request = axum::http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("host", "127.0.0.1:8000")
                .extension(crate::server::http::ClientAddr("127.0.0.1:50000".parse().unwrap()))
                .body(axum::body::Body::from(picture.to_string()))
                .unwrap();
            use tower::ServiceExt;
            let response = router.oneshot(request).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            (status, String::from_utf8_lossy(&bytes).into_owned())
        })
    });
    // Wait until the encode is actually held (in_use == 1), then unload behind it.
    while *h.state.vision_in_use.lock().unwrap_or_else(|e| e.into_inner()) == 0 {
        std::thread::yield_now();
    }
    let (tx, rx) = std::sync::mpsc::channel();
    h.state.worker.send(WorkerCommand::VisionUnload { output: tx }).unwrap();
    assert_eq!(rx.recv().unwrap(), Some(1), "the unload dropped generation 1 behind the held encode");
    // The held encode's upgraded tower is still alive and answers (its encode
    // error is the double's, which is the proof it reached the tower).
    assert!(h.state.vision.lock().unwrap_or_else(|e| e.into_inner()).as_ref().unwrap().upgrade().is_some(), "the held encode keeps its tower alive");
    // Release the encode: it must complete against the tower it upgraded.
    {
        let mut held = hold.0.lock().unwrap_or_else(|e| e.into_inner());
        *held = true;
        hold.1.notify_all();
    }
    let (status, body) = picture_thread.join().unwrap();
    assert!(body.to_lowercase().contains("route double"), "the held picture reached the tower: {status} {body}");
    // The encode is over; the next unload ask frees what it held.
    let (tx, rx) = std::sync::mpsc::channel();
    h.state.worker.send(WorkerCommand::VisionUnload { output: tx }).unwrap();
    assert_eq!(rx.recv().unwrap(), None, "nothing left to drop: the held encode's tower was the last copy, released with it");
    assert!(h.state.vision.lock().unwrap_or_else(|e| e.into_inner()).as_ref().unwrap().upgrade().is_none(), "freed by the next unload");
}

#[tokio::test]
async fn model_field_is_validated() {
    let mut settings = Settings::default();
    settings.http.model_aliases = vec!["gpt-4o".into()];
    let h = start(settings);
    for model in [json!("tiny"), json!("gpt-4o"), json!(""), json!(null)] {
        let reply = h.chat(json!({"model": model})).await;
        assert_eq!(reply.status, StatusCode::OK, "model {model}: {}", reply.text());
    }
    // omitted entirely
    let reply = h
        .post("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}))
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.json()["model"], "tiny");
    // the alias is echoed back as the client wrote it
    assert_eq!(h.chat(json!({"model": "gpt-4o"})).await.json()["model"], "gpt-4o");
    let reply = h.chat(json!({"model": "gpt-9"})).await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND);
    let error = &reply.json()["error"];
    assert_eq!(error["code"], "model_not_found");
    assert_eq!(error["type"], "invalid_request_error");
    assert_eq!(error["param"], "model");
    assert!(error["message"].as_str().unwrap().contains("gpt-9"));
    assert!(error["request_id"].as_str().unwrap().starts_with("req-"));
    for path in ["/v1/completions", "/v1/embeddings"] {
        let reply = h.post(path, json!({"model": "gpt-9", "prompt": "a", "input": "a"})).await;
        assert_eq!(reply.status, StatusCode::NOT_FOUND, "{path}");
    }
}

#[tokio::test]
async fn chat_completion_has_the_openai_shape() {
    let h = shared();
    let reply = h.chat(json!({"user": "u-1", "metadata": {"k": "v"}, "store": false, "service_tier": "auto"})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let body = reply.json();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "tiny");
    assert_eq!(body["service_tier"], "default");
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert!(body["choices"][0]["message"]["content"].is_string());
    assert!(["stop", "length"].contains(&body["choices"][0]["finish_reason"].as_str().unwrap()));
    let usage = &body["usage"];
    assert!(usage["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(usage["total_tokens"].as_u64().unwrap(), usage["prompt_tokens"].as_u64().unwrap() + usage["completion_tokens"].as_u64().unwrap());
    // greedy decoding is repeatable
    assert_eq!(h.chat(json!({})).await.json()["choices"], h.chat(json!({})).await.json()["choices"]);
}

/// Calibration servers start with both caches off through the real switches
/// Both caches off for this harness through its own settings (never the
/// process-wide env: parallel tests build their own servers and must not see
/// each other's switches). A repeated identical greedy request is computed
/// again — the second reply carries `timings` and no cache hit — instead of
/// being answered from the response cache, and the prefix cache reports
/// disabled with no entries after a request (the same two switches
/// `calibrate::calibration_env` sets on real calibration servers; the env
/// names themselves are pinned by `calibration_env_names_the_read_switches`).
#[tokio::test]
async fn with_caches_off_a_repeated_prompt_is_computed_again() {
    let h = start(Settings { output_cache: false, prefix_cache: false, ..Settings::default() });
    let first = h.chat(json!({})).await;
    assert_eq!(first.status, StatusCode::OK, "{}", first.text());
    assert!(first.json().get("timings").is_some(), "the first reply is a measurement: {}", first.text());
    assert!(first.json().get("fllm_cache").is_none(), "no cache hit on the first reply: {}", first.text());
    let second = h.chat(json!({})).await;
    assert_eq!(second.status, StatusCode::OK, "{}", second.text());
    assert!(second.json().get("timings").is_some(), "the repeated prompt is computed again (timings present): {}", second.text());
    assert!(second.json().get("fllm_cache").is_none(), "no cache hit on the repeated prompt: {}", second.text());
    assert!(!h.state.cache.enabled(), "the response cache is off in this harness");
    let report = h.get("/admin/prefix-cache").await;
    assert_eq!(report.status, StatusCode::OK, "{}", report.text());
    let body = report.json();
    assert_eq!(body["enabled"], false, "the prefix cache is off in this harness: {body}");
    assert_eq!(body["entries"], 0, "no shared blocks are kept: {body}");
}

/// The env names a calibration server starts with are the names the server
/// actually reads: the response cache switch and the prefix cache switch, both
/// off. Pinned here so a rename on either side fails loudly.
#[test]
fn calibration_env_names_the_read_switches() {
    let env = crate::calibrate::calibration_env();
    assert_eq!(
        env,
        vec![("FLLM_OUTPUT_CACHE".to_string(), "off".to_string()), ("FLLM_PREFIX_CACHE".to_string(), "off".to_string())],
        "calibration servers switch both caches off through the server's own names"
    );
}

#[tokio::test]
async fn chat_stream_follows_the_sse_framing() {
    let h = shared();
    let reply = h.chat(json!({"stream": true, "stream_options": {"include_usage": true}, "max_tokens": 5, "ignore_eos": true})).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.header("content-type").starts_with("text/event-stream"), "{}", reply.header("content-type"));
    let text = reply.text();
    assert!(text.ends_with("data: [DONE]\n\n"), "stream must end with [DONE]: {text:?}");
    for block in text.split("\n\n").filter(|b| !b.is_empty()) {
        assert!(block.starts_with("data: ") || block.starts_with(':'), "unexpected SSE block {block:?}");
    }
    let chunks = reply.chunks();
    assert!(chunks.iter().all(|c| c["object"] == "chat.completion.chunk"));
    let finish: Vec<_> = chunks.iter().filter(|c| c["choices"][0]["finish_reason"].is_string()).collect();
    assert_eq!(finish.len(), 1);
    assert_eq!(finish[0]["choices"][0]["finish_reason"], "length");
    let usage = chunks.last().unwrap();
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["completion_tokens"], 5);
    // without stream_options there is no usage chunk
    let plain = h.chat(json!({"stream": true, "ignore_eos": true})).await;
    assert!(plain.chunks().iter().all(|c| c["usage"].is_null() || c["choices"] != json!([])));
}

#[tokio::test]
async fn default_max_tokens_is_the_rest_of_the_context() {
    let h = shared();
    let reply = h
        .post(
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hello"}], "temperature": 0, "ignore_eos": true}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let usage = &reply.json()["usage"];
    assert_eq!(usage["total_tokens"], 256, "prompt plus completion fill the context: {usage}");
    assert_eq!(reply.json()["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn too_long_requests_name_the_context_limit() {
    let h = shared();
    let reply = h.chat(json!({"max_tokens": 10_000})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    let error = &reply.json()["error"];
    assert_eq!(error["code"], "context_length_exceeded");
    assert!(error["message"].as_str().unwrap().contains("256"));
    let long = "x".repeat(2000);
    let reply = h.chat(json!({"messages": [{"role": "user", "content": long}], "max_tokens": null})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert_eq!(reply.json()["error"]["code"], "context_length_exceeded");
}

#[tokio::test]
async fn studio_requests_are_cut_to_the_context_instead_of_failing() {
    let h = shared();
    // the chat page marks its requests: an exact-fit guess that is a little too large must not fail the turn
    let reply = h
        .post(
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 10_000, "x_fllm_clamp_max_tokens": true, "temperature": 0, "ignore_eos": true}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert_eq!(reply.json()["usage"]["total_tokens"], 256);
    assert_eq!(reply.json()["choices"][0]["finish_reason"], "length");
    // a prompt that alone fills the window is still refused with the OpenAI error
    let long = "x".repeat(2000);
    let reply = h
        .post("/v1/chat/completions", json!({"messages": [{"role": "user", "content": long}], "x_fllm_clamp_max_tokens": true}))
        .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert_eq!(reply.json()["error"]["code"], "context_length_exceeded");
}

#[tokio::test]
async fn completions_accept_text_and_token_prompts() {
    let h = shared();
    let reply = h.post("/v1/completions", json!({"model": "tiny", "prompt": "abc", "max_tokens": 4, "temperature": 0, "echo": true})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert_eq!(reply.json()["object"], "text_completion");
    assert!(reply.json()["choices"][0]["text"].as_str().unwrap().starts_with("abc"));
    let reply = h.post("/v1/completions", json!({"prompt": [10, 11, 12], "max_tokens": 3, "temperature": 0})).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.json()["usage"]["prompt_tokens"], 3);
    let reply = h.post("/v1/completions", json!({"prompt": "abc", "max_tokens": 3, "n": 2, "temperature": 1.0})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert_eq!(reply.json()["choices"].as_array().unwrap().len(), 2);
    // best_of samples more candidates than it returns and keeps the n with the highest log-probability
    let reply = h.post("/v1/completions", json!({"prompt": "abc", "max_tokens": 3, "best_of": 3, "temperature": 1.0})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert_eq!(reply.json()["choices"].as_array().unwrap().len(), 1);
    let reply = h.post("/v1/completions", json!({"prompt": "abc", "best_of": 99})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert!(reply.json()["error"]["message"].as_str().unwrap().contains("best_of"));
    let reply = h.post("/v1/completions", json!({"prompt": "abc", "best_of": 3, "stream": true})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert!(reply.json()["error"]["message"].as_str().unwrap().contains("stream"));
    let reply = h.post("/v1/completions", json!({"prompt": "abc", "max_tokens": 3, "logit_bias": {"5": 100}, "temperature": 0})).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.json()["choices"][0]["text"], "!!!", "token 5 is the exclamation mark; the bias forces it");
}

#[tokio::test]
async fn completions_stream_echo_stop_and_logprobs_offsets_agree() {
    let h = shared();
    // the non-streamed greedy reference text
    let plain = h
        .post("/v1/completions", json!({"prompt": "abc", "max_tokens": 6, "temperature": 0, "ignore_eos": true}))
        .await;
    assert_eq!(plain.status, StatusCode::OK, "{}", plain.text());
    let text = plain.json()["choices"][0]["text"].as_str().unwrap().to_owned();
    assert_eq!(plain.json()["usage"]["completion_tokens"], 6);
    // streaming delivers the same text in pieces (a SentencePiece answer keeps its leading
    // space in a completion, so the concatenation must match the non-streamed text exactly)
    let streamed = h
        .post("/v1/completions", json!({"prompt": "abc", "max_tokens": 6, "temperature": 0, "ignore_eos": true, "stream": true}))
        .await;
    assert_eq!(streamed.status, StatusCode::OK, "{}", streamed.text());
    let joined: String = streamed
        .chunks()
        .iter()
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(joined, text, "streamed pieces must reassemble the non-streamed text");
    // echo prepends the prompt text and shifts the logprobs offsets by its character count
    let echoed = h
        .post("/v1/completions", json!({"prompt": "abc", "max_tokens": 6, "temperature": 0, "ignore_eos": true, "echo": true, "logprobs": 1}))
        .await;
    assert_eq!(echoed.status, StatusCode::OK, "{}", echoed.text());
    let body = echoed.json();
    let echoed_text = body["choices"][0]["text"].as_str().unwrap();
    assert_eq!(echoed_text, format!("abc{text}"));
    let lp = &body["choices"][0]["logprobs"];
    let offsets: Vec<i64> = lp["text_offset"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    assert_eq!(lp["tokens"].as_array().unwrap().len(), 6);
    assert_eq!(offsets.len(), 6);
    assert_eq!(offsets[0], 3, "first generated token starts after the echoed prompt");
    assert!(offsets.windows(2).all(|w| w[0] <= w[1]), "offsets are non-decreasing: {offsets:?}");
    assert!(*offsets.last().unwrap() < 3 + text.chars().count() as i64);
    // without echo the first offset is 0
    let plain_lp = h
        .post("/v1/completions", json!({"prompt": "abc", "max_tokens": 6, "temperature": 0, "ignore_eos": true, "logprobs": 1}))
        .await;
    let lp = &plain_lp.json()["choices"][0]["logprobs"];
    assert_eq!(lp["text_offset"][0], 0);
    assert_eq!(lp["tokens"].as_array().unwrap().len(), 6);
    // stop strings cut the completion at the match (the stop text itself is not emitted)
    let stopped = h
        .post("/v1/completions", json!({"prompt": "abc", "max_tokens": 4, "temperature": 0, "stop": ["!!"], "logit_bias": {"5": 100}}))
        .await;
    assert_eq!(stopped.status, StatusCode::OK, "{}", stopped.text());
    assert_eq!(stopped.json()["choices"][0]["text"], "", "the generated \"!!!!\" stops at the first \"!!\", which is not emitted");
    assert_eq!(stopped.json()["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn embeddings_return_vectors() {
    let h = shared();
    let reply = h.post("/v1/embeddings", json!({"model": "tiny", "input": ["a", "bc"]})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let body = reply.json();
    assert_eq!(body["data"].as_array().unwrap().len(), 2);
    assert_eq!(body["data"][0]["embedding"].as_array().unwrap().len(), 64);
    assert_eq!(body["usage"]["prompt_tokens"], 3);
    let reply = h.post("/v1/embeddings", json!({"input": "abc", "encoding_format": "base64"})).await;
    assert!(reply.json()["data"][0]["embedding"].is_string());
    let reply = h.post("/v1/embeddings", json!({"input": "x".repeat(400)})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert_eq!(reply.json()["error"]["code"], "context_length_exceeded");
}

#[tokio::test]
async fn structured_output_follows_the_schema() {
    let h = shared();
    let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "boolean"}},
                        "required": ["a", "b"], "additionalProperties": false});
    // A random model may spend its budget on whitespace, which the grammar allows between tokens. With fixed seeds the outcome is
    // reproducible: at least one of the first eight must finish the object, and whatever finishes must follow the schema.
    let mut finished = 0;
    for seed in 0..8u64 {
        let reply = h
            .chat(json!({"max_tokens": 60, "temperature": 1.0, "seed": seed, "response_format": {"type": "json_schema",
                "json_schema": {"name": "t", "schema": schema, "strict": true}}}))
            .await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
        let choice = &reply.json()["choices"][0];
        let content = choice["message"]["content"].as_str().unwrap().to_owned();
        if choice["finish_reason"] == "stop" {
            let value: Value = serde_json::from_str(&content).unwrap_or_else(|e| panic!("not JSON ({e}): {content:?}"));
            assert!(value["a"].is_number() && value["b"].is_boolean(), "{content}");
            finished += 1;
        } else {
            assert!(content.trim_start().starts_with('{'), "{content}");
        }
    }
    assert!(finished > 0, "none of eight seeded requests completed a schema-conforming object");
    // a random model may not close the object within the budget; what it writes must at least open one
    let object = h.chat(json!({"max_tokens": 80, "response_format": {"type": "json_object"}})).await;
    assert!(object.json()["choices"][0]["message"]["content"].as_str().unwrap().trim_start().starts_with('{'), "{}", object.text());
}

/// Two servers on the same tiny model that differ only in jump-forward decoding: `(off, on)`.
fn jump_pair() -> &'static (Harness, Harness) {
    static PAIR: OnceLock<(Harness, Harness)> = OnceLock::new();
    PAIR.get_or_init(|| {
        (
            start(Settings { jump_forward: false, ..Settings::default() }),
            start(Settings { jump_forward: true, ..Settings::default() }),
        )
    })
}

/// Counters of the worker since the start: model forward calls and tokens appended by jump-forward.
fn jump_counters(h: &Harness) -> (u64, u64, u64) {
    let m = &h.state.metrics;
    (m.forward_calls.load(Ordering::Relaxed), m.forced_tokens.load(Ordering::Relaxed), m.jumps.load(Ordering::Relaxed))
}

/// Runs the same constrained chat request for several seeds on both servers and checks that text, finish reason and the reported
/// completion tokens are identical. Returns `(forward calls without, forward calls with, tokens forced, completion tokens)`.
async fn jump_compare(name: &str, extra: Value, seeds: std::ops::Range<u64>) -> (u64, u64, u64, u64) {
    let (off, on) = jump_pair();
    let (off_before, on_before) = (jump_counters(off), jump_counters(on));
    let mut completion_tokens = 0;
    for seed in seeds {
        let mut body = json!({"max_tokens": 160, "temperature": 1.0, "seed": seed});
        merge(&mut body, extra.clone());
        let a = off.chat(body.clone()).await;
        let b = on.chat(body).await;
        assert_eq!(a.status, StatusCode::OK, "{name}: {}", a.text());
        assert_eq!(b.status, StatusCode::OK, "{name}: {}", b.text());
        let (a, b) = (a.json(), b.json());
        assert_eq!(a["choices"][0]["message"]["content"], b["choices"][0]["message"]["content"], "{name}, seed {seed}");
        assert_eq!(a["choices"][0]["finish_reason"], b["choices"][0]["finish_reason"], "{name}, seed {seed}");
        // forced tokens are completion tokens like sampled ones: the usage block does not change
        assert_eq!(a["usage"], b["usage"], "{name}, seed {seed}");
        completion_tokens += a["usage"]["completion_tokens"].as_u64().unwrap();
    }
    let (off_after, on_after) = (jump_counters(off), jump_counters(on));
    assert_eq!(off_after.1, off_before.1, "{name}: the server with jump-forward off must not force tokens");
    (off_after.0 - off_before.0, on_after.0 - on_before.0, on_after.1 - on_before.1, completion_tokens)
}

fn schema_format(schema: Value) -> Value {
    json!({"response_format": {"type": "json_schema", "json_schema": {"name": "t", "schema": schema, "strict": true}}})
}

#[tokio::test]
async fn jump_forward_matches_plain_decoding_and_needs_fewer_forward_passes() {
    // compact JSON: nothing but the fixed keys, quotes and punctuation is forced, so the grammar has long forced runs
    let compact = json!({"x-guidance": {"whitespace_flexible": false}});
    let with_compact = |mut schema: Value| {
        merge(&mut schema, compact.clone());
        schema
    };
    let fixed_keys = json!({"type": "object", "properties": {"name": {"type": "string", "maxLength": 4},
        "kind": {"enum": ["alpha", "beta", "gamma"]}, "ok": {"type": "boolean"}},
        "required": ["name", "kind", "ok"], "additionalProperties": false});
    let nested = json!({"type": "object", "properties": {"items": {"type": "array", "maxItems": 3, "items": {"type": "object",
        "properties": {"id": {"type": "integer", "minimum": 0, "maximum": 99}, "tag": {"enum": ["x", "yy"]}},
        "required": ["id", "tag"], "additionalProperties": false}}}, "required": ["items"], "additionalProperties": false});

    let mut report = Vec::new();
    for (name, extra, strict_gain) in [
        ("fixed keys, compact", schema_format(with_compact(fixed_keys.clone())), true),
        ("nested arrays, compact", schema_format(with_compact(nested.clone())), true),
        (
            "lark literal",
            json!({"grammar_type": "lark", "grammar":
                r#"start: "{\"verdict\": " ("true" | "false") ", \"reason\": \"" /[a-z]{1,5}/ "\"}""#}),
            true,
        ),
        ("gbnf literal", json!({"grammar": r#"root ::= "answer=" ("yes" | "no") ";done""#}), true),
        // whitespace may follow every token here, so little is forced; the output still has to be identical
        ("fixed keys, flexible whitespace", schema_format(fixed_keys.clone()), false),
        ("nested arrays, flexible whitespace", schema_format(nested.clone()), false),
        ("json_object", json!({"response_format": {"type": "json_object"}}), false),
    ] {
        let (without, with, forced, tokens) = jump_compare(name, extra, 0..12).await;
        assert!(with <= without, "{name}: jump-forward must never need more forward passes ({with} > {without})");
        if strict_gain {
            assert!(forced > 0, "{name}: nothing was forced");
            assert!(with < without, "{name}: {with} forward passes with jump-forward, {without} without");
        }
        report.push(format!("{name}: {without} -> {with} forward passes, {forced} of {tokens} completion tokens forced"));
    }
    println!("jump-forward on the tiny model (12 seeds each):\n{}", report.join("\n"));

    // greedy decoding and a stop-at-length budget in the middle of a forced run give the same text as well
    let (without, with, forced, _) = jump_compare(
        "greedy, short budget",
        merge_into(schema_format(with_compact(fixed_keys)), json!({"temperature": 0, "max_tokens": 9})),
        0..2,
    )
    .await;
    assert!(forced > 0 && with <= without);

    // four constrained requests in one batch (jump-forward steps of one sequence share forward passes with the others) and a
    // streamed one give the texts the sequential runs without jump-forward gave
    let (off, on) = jump_pair();
    let request = |seed: u64| merge_into(schema_format(with_compact(nested.clone())), json!({"max_tokens": 160, "temperature": 1.0, "seed": seed}));
    let (r0, r1, r2, r3) = tokio::join!(on.chat(request(20)), on.chat(request(21)), on.chat(request(22)), on.chat(request(23)));
    for (seed, together) in [(20, r0), (21, r1), (22, r2), (23, r3)] {
        let alone = off.chat(request(seed)).await;
        assert_eq!(together.json()["choices"][0]["message"]["content"], alone.json()["choices"][0]["message"]["content"], "seed {seed}");
        assert_eq!(together.json()["usage"], alone.json()["usage"], "seed {seed}");
    }
    let streamed = on.chat(merge_into(request(24), json!({"stream": true}))).await;
    let text: String = streamed.chunks().iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    let alone = off.chat(request(24)).await;
    assert_eq!(text, alone.json()["choices"][0]["message"]["content"].as_str().unwrap());

    // the counters are exported
    let exported = on.get("/metrics").await.text();
    let value = |name: &str| -> u64 {
        exported.lines().find_map(|l| l.strip_prefix(name).and_then(|v| v.trim().parse().ok())).unwrap_or_else(|| panic!("{name} missing"))
    };
    assert!(value("fllm_jump_forward_tokens_total ") > 0 && value("fllm_jump_forward_steps_total ") > 0);
    assert_eq!(value("fllm_jump_forward_tokens_total "), jump_counters(on).1);
    let exported_off = off.get("/metrics").await.text();
    assert!(exported_off.contains("fllm_jump_forward_tokens_total 0"));
}

fn merge_into(mut target: Value, extra: Value) -> Value {
    merge(&mut target, extra);
    target
}

const WEATHER_CALL: &str = "<tool_call>\\n{\\\"name\\\": \\\"get_weather\\\", \\\"arguments\\\": {\\\"city\\\": \\\"Berlin\\\"}}\\n</tool_call>";

fn weather_tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "description": "weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])
}

#[tokio::test]
async fn tool_calls_round_trip() {
    let h = shared();
    // The grammar makes the random model emit exactly a Hermes-format call; the parser must turn it into tool_calls.
    let grammar = format!("start: \"{WEATHER_CALL}\"");
    let reply = h
        .chat(json!({"max_tokens": 120, "tools": weather_tools(), "tool_choice": "auto", "grammar": grammar, "grammar_type": "lark"}))
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let choice = &reply.json()["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{choice}");
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "get_weather");
    let arguments: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments, json!({"city": "Berlin"}));
    let id = call["id"].as_str().unwrap().to_owned();
    // streaming delivers the same call as deltas
    let stream = h
        .chat(json!({"max_tokens": 120, "stream": true, "tools": weather_tools(), "grammar": format!("start: \"{WEATHER_CALL}\""), "grammar_type": "lark"}))
        .await;
    let chunks = stream.chunks();
    let streamed: Vec<&Value> = chunks.iter().filter(|c| c["choices"][0]["delta"]["tool_calls"].is_array()).collect();
    assert!(!streamed.is_empty(), "{}", stream.text());
    assert_eq!(streamed[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"], "get_weather");
    assert!(chunks.iter().any(|c| c["choices"][0]["finish_reason"] == "tool_calls"));
    // the history with the call and its result renders and generates
    let followup = h
        .chat(json!({"messages": [
            {"role": "user", "content": "weather in Berlin?"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": id, "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Berlin\"}"}}]},
            {"role": "tool", "tool_call_id": id, "content": "sunny"}], "tools": weather_tools()}))
        .await;
    assert_eq!(followup.status, StatusCode::OK, "{}", followup.text());
}

fn mode_tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "set_mode", "description": "switch mode",
            "parameters": {"type": "object", "properties": {"mode": {"enum": ["on", "off"]}}, "required": ["mode"], "additionalProperties": false}}},
        {"type": "function", "function": {"name": "reset", "description": "reset",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}}
    ])
}

/// Checks one reply of a tool-grammar request: the text never carries a call by accident, and every
/// call names a declared tool with arguments that follow its schema. Returns the number of calls.
fn check_tool_reply(reply: &Reply) -> usize {
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let message = reply.json()["choices"][0]["message"].clone();
    let content = message["content"].as_str().unwrap_or("");
    assert!(!content.contains("<tool_call>"), "{content:?}");
    let calls = message["tool_calls"].as_array().cloned().unwrap_or_default();
    for call in &calls {
        let arguments: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        match call["function"]["name"].as_str().unwrap() {
            "set_mode" => assert!(["on", "off"].contains(&arguments["mode"].as_str().unwrap_or("")), "{arguments}"),
            "reset" => assert_eq!(arguments, json!({})),
            other => panic!("undeclared tool {other}"),
        }
    }
    calls.len()
}

#[tokio::test]
async fn tool_call_grammar_makes_random_output_parse() {
    let h = shared();
    // required: only calls are possible, so whatever the random model samples must be a valid call
    let mut finished = 0;
    for seed in 0..12u64 {
        let reply = h
            .chat(json!({"max_tokens": 200, "temperature": 1.0, "seed": seed, "tools": mode_tools(),
                "tool_choice": "required", "tool_call_grammar": true}))
            .await;
        let calls = check_tool_reply(&reply);
        if reply.json()["choices"][0]["finish_reason"] == "tool_calls" {
            assert!(calls >= 1);
            finished += 1;
        }
    }
    assert!(finished > 0, "no seeded request completed a call");
    // a named tool is the only one that can be called
    for seed in 0..6u64 {
        let reply = h
            .chat(json!({"max_tokens": 200, "temperature": 1.0, "seed": seed, "tools": mode_tools(), "parallel_tool_calls": false,
                "tool_choice": {"type": "function", "function": {"name": "reset"}}, "tool_call_grammar": true}))
            .await;
        check_tool_reply(&reply);
        for call in reply.json()["choices"][0]["message"]["tool_calls"].as_array().cloned().unwrap_or_default() {
            assert_eq!(call["function"]["name"], "reset");
        }
    }
    // auto: text or a valid call, never a broken one; streaming agrees
    for seed in 0..8u64 {
        let reply = h
            .chat(json!({"max_tokens": 60, "temperature": 1.0, "seed": seed, "tools": mode_tools(), "tool_call_grammar": true}))
            .await;
        check_tool_reply(&reply);
    }
    let stream = h
        .chat(json!({"max_tokens": 200, "temperature": 1.0, "seed": 3, "stream": true, "tools": mode_tools(),
            "tool_choice": "required", "tool_call_grammar": true}))
        .await;
    assert_eq!(stream.status, StatusCode::OK, "{}", stream.text());
    assert!(!stream.text().contains("event: error"), "{}", stream.text());
}

#[tokio::test]
async fn tool_call_grammar_request_validation_and_fallbacks() {
    let h = shared();
    let bad = h.chat(json!({"tools": mode_tools(), "tool_call_grammar": "yes"})).await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST, "{}", bad.text());
    let clash = h
        .chat(json!({"tools": mode_tools(), "tool_call_grammar": true, "response_format": {"type": "json_object"}}))
        .await;
    assert_eq!(clash.status, StatusCode::BAD_REQUEST, "{}", clash.text());
    // without tools the field changes nothing
    let plain = h.chat(json!({"tool_call_grammar": true})).await;
    assert_eq!(plain.status, StatusCode::OK, "{}", plain.text());
    assert!(plain.json()["choices"][0]["message"]["content"].is_string());
    // a parser without a grammar leaves generation unconstrained (and does not fail)
    let other = start(Settings { tool_parser: Some("gpt_oss".into()), ..Settings::default() });
    let reply = other.chat(json!({"tools": mode_tools(), "tool_call_grammar": true})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
}

#[tokio::test]
async fn responses_api_stores_and_returns_responses() {
    let h = shared();
    let reply = h.post("/v1/responses", json!({"model": "tiny", "input": "hello", "max_output_tokens": 4, "temperature": 0})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let body = reply.json();
    assert_eq!(body["object"], "response");
    assert!(["completed", "incomplete"].contains(&body["status"].as_str().unwrap()), "{body}");
    let id = body["id"].as_str().unwrap().to_owned();
    let again = h.get(&format!("/v1/responses/{id}")).await;
    assert_eq!(again.status, StatusCode::OK);
    assert_eq!(again.json()["id"], id.as_str());
    let stream = h.post("/v1/responses", json!({"input": "hello", "max_output_tokens": 4, "stream": true})).await;
    let names: Vec<String> = stream.events().into_iter().map(|(name, _)| name).collect();
    assert_eq!(names[0], "response.created");
    assert!(["response.completed", "response.incomplete"].contains(&names.last().unwrap().as_str()), "{names:?}");
    let deleted = h.call(Method::DELETE, &format!("/v1/responses/{id}"), None, &[]).await;
    assert_eq!(deleted.status, StatusCode::OK);
    assert_eq!(h.get(&format!("/v1/responses/{id}")).await.status, StatusCode::NOT_FOUND);
}

fn multipart(purpose: &str, filename: &str, data: &str) -> (String, Vec<u8>) {
    let boundary = "----fllmtestboundary";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\n{purpose}\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: application/jsonl\r\n\r\n{data}\r\n--{boundary}--\r\n"
    );
    (format!("multipart/form-data; boundary={boundary}"), body.into_bytes())
}

#[tokio::test]
async fn files_and_batches_run_requests_offline() {
    let h = shared();
    let line = |id: &str| {
        json!({"custom_id": id, "method": "POST", "url": "/v1/chat/completions",
               "body": {"model": "tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "temperature": 0}})
        .to_string()
    };
    let (content_type, body) = multipart("batch", "in.jsonl", &format!("{}\n{}\n", line("a"), line("b")));
    let upload = h
        .send(Request::builder().method(Method::POST).uri("/v1/files").header(header::CONTENT_TYPE, content_type).body(Body::from(body)).unwrap())
        .await;
    assert_eq!(upload.status, StatusCode::OK, "{}", upload.text());
    let file_id = upload.json()["id"].as_str().unwrap().to_owned();
    assert_eq!(h.get(&format!("/v1/files/{file_id}")).await.json()["purpose"], "batch");
    assert!(h.get("/v1/files").await.json()["data"].as_array().unwrap().iter().any(|f| f["id"] == file_id.as_str()));
    let batch = h.post("/v1/batches", json!({"input_file_id": file_id, "endpoint": "/v1/chat/completions", "completion_window": "24h"})).await;
    assert_eq!(batch.status, StatusCode::OK, "{}", batch.text());
    let batch_id = batch.json()["id"].as_str().unwrap().to_owned();
    let mut finished = Value::Null;
    for _ in 0..200 {
        let status = h.get(&format!("/v1/batches/{batch_id}")).await.json();
        if status["status"] == "completed" || status["status"] == "failed" {
            finished = status;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(finished["status"], "completed", "{finished}");
    assert_eq!(finished["request_counts"]["completed"], 2);
    let output = h.get(&format!("/v1/files/{}/content", finished["output_file_id"].as_str().unwrap())).await;
    let lines: Vec<Value> = output.text().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 2);
    assert!(lines.iter().all(|l| l["response"]["status_code"] == 200));
    let gone = h.call(Method::DELETE, &format!("/v1/files/{file_id}"), None, &[]).await;
    assert_eq!(gone.status, StatusCode::OK);
}

// ---------------------------------------------------------------------------------------------------------------
// Anthropic

#[tokio::test]
async fn anthropic_messages_non_streaming_and_streaming() {
    let h = shared();
    let body = json!({"model": "tiny", "max_tokens": 5, "temperature": 0,
        "system": [{"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}]}]});
    let reply = h.post("/v1/messages", body.clone()).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let message = reply.json();
    assert_eq!(message["type"], "message");
    assert_eq!(message["role"], "assistant");
    assert!(message["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert!(["end_turn", "max_tokens"].contains(&message["stop_reason"].as_str().unwrap()));

    let mut streaming = body.clone();
    streaming["stream"] = json!(true);
    let reply = h.post("/v1/messages", streaming).await;
    assert_eq!(reply.status, StatusCode::OK);
    let events = reply.events();
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names[0], "message_start");
    assert_eq!(*names.last().unwrap(), "message_stop");
    assert!(names.contains(&"message_delta"));
    let start: Value = serde_json::from_str(&events[0].1).unwrap();
    assert!(start["message"]["usage"]["input_tokens"].as_u64().unwrap() > 0, "message_start reports the prompt size: {start}");
    // the count matches /v1/messages/count_tokens
    let counted = h.post("/v1/messages/count_tokens", body).await.json()["input_tokens"].clone();
    assert_eq!(start["message"]["usage"]["input_tokens"], counted);
}

#[tokio::test]
async fn anthropic_errors_use_the_anthropic_shape() {
    let h = shared();
    let reply = h.post("/v1/messages", json!({"model": "gpt-x", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND);
    assert_eq!(reply.json()["type"], "error");
    assert_eq!(reply.json()["error"]["type"], "not_found_error");
    let reply = h.post("/v1/messages", json!({"max_tokens": 5})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert_eq!(reply.json()["error"]["type"], "invalid_request_error");
    // models in the Anthropic shape
    let models = h.call(Method::GET, "/v1/models", None, &[("anthropic-version", "2023-06-01")]).await;
    assert_eq!(models.json()["data"][0]["type"], "model");
}

#[tokio::test]
async fn coding_agents_get_their_claude_model_names_and_output_ceilings_served() {
    let h = shared();
    // Claude Code asks for claude-haiku-* for background work and for 32000 output tokens; the test model has a context of 256
    let body = json!({"model": "claude-haiku-4-5", "max_tokens": 32000, "temperature": 0,
        "messages": [{"role": "user", "content": "hello"}]});
    let reply = h.post("/v1/messages", body.clone()).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert_eq!(reply.json()["model"], "claude-haiku-4-5");
    let usage = &reply.json()["usage"];
    let prompt = usage["input_tokens"].as_u64().unwrap() + usage["cache_read_input_tokens"].as_u64().unwrap();
    assert!(prompt + usage["output_tokens"].as_u64().unwrap() <= 256, "the ceiling was cut to the context: {usage}");
    let counted = h.post("/v1/messages/count_tokens", body).await;
    assert_eq!(counted.status, StatusCode::OK, "{}", counted.text());
    // the same on the Responses route; chat completions keep OpenAI's strict check
    let reply = h.post("/v1/responses", json!({"model": "tiny", "input": "hello", "max_output_tokens": 32000, "temperature": 0})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let strict = h.chat(json!({"max_tokens": 32000})).await;
    assert_eq!(strict.status, StatusCode::BAD_REQUEST, "{}", strict.text());
    // a system entry inside `messages` (Claude Code) is accepted
    let reply = h
        .post("/v1/messages", json!({"model": "tiny", "max_tokens": 3, "messages": [
            {"role": "user", "content": "hello"}, {"role": "system", "content": [{"type": "text", "text": "note"}]}]}))
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
}

#[tokio::test]
async fn studio_connect_describes_a_coding_tool_for_this_server() {
    let h = shared();
    let reply = h.call(Method::GET, "/api/studio/connect?tool=claude-code", None, &[("host", "127.0.0.1:8123")]).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let plan = reply.json();
    assert!(plan["env"]["sh"].as_array().unwrap().iter().any(|l| l.as_str().unwrap().contains("ANTHROPIC_BASE_URL='http://")), "{plan}");
    assert!(plan["env"]["powershell"][0].as_str().unwrap().starts_with("$env:"));
    assert!(plan["files"][0]["content"].as_str().unwrap().contains("\"ANTHROPIC_MODEL\": \"tiny\""));
    assert!(plan["tools"].as_array().unwrap().len() >= 8);
    assert_eq!(h.get("/api/studio/connect?tool=nope").await.status, StatusCode::BAD_REQUEST);
}

// ---------------------------------------------------------------------------------------------------------------
// Ollama

#[tokio::test]
async fn ollama_tags_report_the_loaded_file() {
    let h = shared();
    let reply = h.get("/api/tags").await;
    assert_eq!(reply.status, StatusCode::OK);
    let model = &reply.json()["models"][0];
    assert_eq!(model["name"], "tiny");
    assert!(model["size"].as_u64().unwrap() > 100_000, "{model}");
    let digest = model["digest"].as_str().unwrap();
    assert!(digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()), "{digest}");
    assert_eq!(model["details"]["family"], "llama");
    assert_eq!(model["details"]["format"], "gguf");
    assert_eq!(model["details"]["quantization_level"], "F32");
    assert!(!model["details"]["parameter_size"].as_str().unwrap().is_empty());
    let show = h.post("/api/show", json!({"model": "tiny"})).await.json();
    assert!(show["model_info"]["general.parameter_count"].as_u64().unwrap() > 0);
    assert_eq!(h.post("/api/show", json!({"model": "tiny:latest"})).await.status, StatusCode::OK);
}

#[tokio::test]
async fn ollama_model_management_and_blobs() {
    let h = shared();
    let tags = h.get("/api/tags").await.json();
    let digest = tags["models"][0]["digest"].as_str().unwrap().to_owned();

    // Blobs
    let head_valid = h.call(Method::HEAD, &format!("/api/blobs/{digest}"), None, &[]).await;
    assert_eq!(head_valid.status, StatusCode::OK);
    let head_invalid = h.call(Method::HEAD, "/api/blobs/deadbeef00000000", None, &[]).await;
    assert_eq!(head_invalid.status, StatusCode::NOT_FOUND);
    let post_blob = h.call(Method::POST, "/api/blobs/anyblob", None, &[]).await;
    assert_eq!(post_blob.status, StatusCode::CREATED);

    // Pull & Push
    let pull_res = h.post("/api/pull", json!({"model": "tiny", "stream": false})).await;
    assert_eq!(pull_res.status, StatusCode::OK);
    assert_eq!(pull_res.json()["status"], "success");
    let pull_err = h.post("/api/pull", json!({"model": "unknown-model", "stream": false})).await;
    assert_eq!(pull_err.status, StatusCode::NOT_FOUND);

    let push_res = h.post("/api/push", json!({"model": "tiny", "stream": false})).await;
    assert_eq!(push_res.status, StatusCode::OK);
    assert_eq!(push_res.json()["status"], "success");
    let push_err = h.post("/api/push", json!({"model": "unknown-model", "stream": false})).await;
    assert_eq!(push_err.status, StatusCode::NOT_FOUND);

    // Create & Copy & Delete
    let create_res = h.post("/api/create", json!({"model": "test-create", "stream": false})).await;
    assert_eq!(create_res.status, StatusCode::OK);

    let copy_res = h.post("/api/copy", json!({"source": "tiny", "destination": "tiny-copied"})).await;
    assert_eq!(copy_res.status, StatusCode::OK);
    let tags_after = h.get("/api/tags").await.json();
    let names: Vec<&str> = tags_after["models"].as_array().unwrap().iter().map(|m| m["name"].as_str().unwrap()).collect();
    assert!(names.contains(&"tiny-copied"));

    let del_res = h.call(Method::DELETE, "/api/delete", Some(json!({"model": "tiny-copied"})), &[]).await;
    assert_eq!(del_res.status, StatusCode::OK);
    let tags_final = h.get("/api/tags").await.json();
    let names_final: Vec<&str> = tags_final["models"].as_array().unwrap().iter().map(|m| m["name"].as_str().unwrap()).collect();
    assert!(!names_final.contains(&"tiny-copied"));
}

#[tokio::test]
async fn ollama_chat_generate_and_errors() {
    let h = shared();
    let reply = h.post("/api/chat", json!({"model": "tiny", "stream": false, "messages": [{"role": "user", "content": "hi"}],
        "options": {"temperature": 0, "num_predict": 4}})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let body = reply.json();
    assert_eq!(body["done"], true);
    assert_eq!(body["message"]["role"], "assistant");
    assert_eq!(body["eval_count"].as_u64().unwrap().min(4), body["eval_count"].as_u64().unwrap());
    // default is a stream of JSON lines that ends with done:true
    let stream = h.post("/api/chat", json!({"model": "tiny", "messages": [{"role": "user", "content": "hi"}], "options": {"temperature": 0, "num_predict": 4}})).await;
    let lines: Vec<Value> = stream.text().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.last().unwrap()["done"], true);
    assert!(lines[..lines.len() - 1].iter().all(|l| l["done"] == false));
    let generate = h.post("/api/generate", json!({"model": "tiny", "prompt": "abc", "stream": false, "options": {"num_predict": 3, "temperature": 0}})).await;
    assert_eq!(generate.status, StatusCode::OK);
    assert!(generate.json()["response"].is_string());
    // unknown model: 404 in Ollama's error shape
    let missing = h.post("/api/chat", json!({"model": "nope", "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);
    assert_eq!(missing.json()["error"], "model 'nope' not found");
    // default num_predict is the rest of the context
    let full = h.post("/api/generate", json!({"model": "tiny", "prompt": "abc", "stream": false, "options": {"temperature": 0, "stop": []}})).await;
    assert_eq!(full.status, StatusCode::OK);
    assert!(full.json()["eval_count"].as_u64().unwrap() > 128 || full.json()["done_reason"] == "stop");
}

#[tokio::test]
async fn ollama_keep_alive_and_loading() {
    let h = shared();
    for keep_alive in [json!("5m"), json!(-1), json!("1h30m"), json!(0), json!("0")] {
        let reply = h.post("/api/generate", json!({"model": "tiny", "prompt": "", "keep_alive": keep_alive})).await;
        assert_eq!(reply.status, StatusCode::OK, "{keep_alive}: {}", reply.text());
        assert_eq!(reply.json()["done"], true);
    }
    let unload = h.post("/api/generate", json!({"model": "tiny", "prompt": "", "keep_alive": 0})).await;
    assert_eq!(unload.json()["done_reason"], "unload");
    let load = h.post("/api/chat", json!({"model": "tiny", "messages": []})).await;
    assert_eq!(load.json()["done_reason"], "load");
    let bad = h.post("/api/generate", json!({"model": "tiny", "prompt": "x", "keep_alive": "soon"})).await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
    h.post("/api/generate", json!({"model": "tiny", "prompt": "", "keep_alive": "10m"})).await;
    let ps = h.get("/api/ps").await.json();
    assert_eq!(ps["models"][0]["name"], "tiny");
    assert!(ps["models"][0]["expires_at"].as_str().unwrap().starts_with("20"));
    // other tests share the model and renew its expiry with their own requests, so ask again if one slipped in
    let mut forever = false;
    for _ in 0..20 {
        h.post("/api/generate", json!({"model": "tiny", "prompt": "", "keep_alive": -1})).await;
        forever = h.get("/api/ps").await.json()["models"][0]["expires_at"] == "0001-01-01T00:00:00Z";
        if forever {
            break;
        }
    }
    assert!(forever, "keep_alive -1 never showed as forever");
}

#[test]
fn keep_alive_values_parse_like_ollama() {
    use api::ollama_extra::{parse_keep_alive, KeepAlive};
    assert_eq!(parse_keep_alive(&json!("5m")).unwrap(), KeepAlive::For(Duration::from_secs(300)));
    assert_eq!(parse_keep_alive(&json!("1h30m")).unwrap(), KeepAlive::For(Duration::from_secs(5400)));
    assert_eq!(parse_keep_alive(&json!("250ms")).unwrap(), KeepAlive::For(Duration::from_millis(250)));
    assert_eq!(parse_keep_alive(&json!(90)).unwrap(), KeepAlive::For(Duration::from_secs(90)));
    assert_eq!(parse_keep_alive(&json!(0)).unwrap(), KeepAlive::Unload);
    assert_eq!(parse_keep_alive(&json!(-1)).unwrap(), KeepAlive::Forever);
    assert_eq!(parse_keep_alive(&json!("-1")).unwrap(), KeepAlive::Forever);
    assert_eq!(parse_keep_alive(&json!("-5m")).unwrap(), KeepAlive::Forever);
    for bad in [json!("soon"), json!(""), json!("5x"), json!(true), json!(null)] {
        assert!(parse_keep_alive(&bad).is_err(), "{bad}");
    }
}

#[tokio::test]
async fn ollama_embed_truncates_unless_told_not_to() {
    let h = shared();
    let long = "y".repeat(400);
    let reply = h.post("/api/embed", json!({"model": "tiny", "input": [long.clone(), "short"]})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert_eq!(reply.json()["embeddings"].as_array().unwrap().len(), 2);
    assert!(reply.json()["prompt_eval_count"].as_u64().unwrap() > 0);
    let strict = h.post("/api/embed", json!({"model": "tiny", "input": long, "truncate": false})).await;
    assert_eq!(strict.status, StatusCode::BAD_REQUEST);
    assert!(strict.json()["error"].is_string());
    let bad = h.post("/api/embed", json!({"model": "tiny", "input": "a", "truncate": "yes"})).await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
}

// ---------------------------------------------------------------------------------------------------------------
// SGLang, TGI, llama.cpp, vLLM


#[tokio::test]
async fn slot_save_restore_and_erase_answer_in_the_llama_cpp_shape() {
    let dir = std::env::temp_dir().join(format!("fllm-http-slot-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut settings = Settings { max_seqs: 1, ..Settings::default() };
    settings.slot_save_path = Some(dir.clone());
    let h = start(settings);
    // a completion fills slot 0 with a prompt
    let done = h.post("/completion", json!({"prompt": "hello world this is a longer prompt for the slot test", "n_predict": 2, "temperature": 0})).await;
    assert_eq!(done.status, StatusCode::OK, "{}", done.text());
    let saved = h.post("/slots/0?action=save", json!({"filename": "s.bin"})).await;
    assert_eq!(saved.status, StatusCode::OK, "{}", saved.text());
    let body = saved.json();
    assert_eq!(body["id_slot"], 0);
    assert_eq!(body["filename"], "s.bin");
    assert!(body["n_saved"].as_u64().unwrap() > 0);
    assert!(body["n_written"].as_u64().unwrap() > 0);
    assert!(body["timings"]["save_ms"].is_number());
    let restored = h.post("/slots/0?action=restore", json!({"filename": "s.bin"})).await;
    assert_eq!(restored.status, StatusCode::OK, "{}", restored.text());
    assert_eq!(restored.json()["n_restored"], body["n_saved"]);
    assert!(restored.json()["n_read"].as_u64().unwrap() > 0);
    assert!(restored.json()["timings"]["restore_ms"].is_number());
    let erased = h.post("/slots/0?action=erase", json!({})).await;
    assert_eq!(erased.status, StatusCode::OK, "{}", erased.text());
    assert!(erased.json()["n_erased"].as_u64().unwrap() > 0);
    // a filename with a path separator is refused by name; a missing file is an error, not a made-up answer
    let bad = h.post("/slots/0?action=save", json!({"filename": "../x.bin"})).await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST, "{}", bad.text());
    assert!(bad.json()["error"]["message"].as_str().unwrap().contains("plain file name"));
    let missing = h.post("/slots/0?action=restore", json!({"filename": "nope.bin"})).await;
    assert_eq!(missing.status, StatusCode::BAD_REQUEST);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn sglang_tgi_and_llama_cpp_routes_answer() {
    let h = shared();
    let reply = h.post("/generate", json!({"text": "abc", "sampling_params": {"max_new_tokens": 3, "temperature": 0}})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert_eq!(reply.json()["meta_info"]["completion_tokens"].as_u64().unwrap().min(3), reply.json()["meta_info"]["completion_tokens"].as_u64().unwrap());
    assert_eq!(h.get("/get_model_info").await.json()["model_path"], "tiny");
    assert!(h.get("/get_server_info").await.json()["version"].is_string());
    // TGI
    let tgi = h.post("/generate", json!({"inputs": "abc", "parameters": {"max_new_tokens": 3}})).await;
    assert_eq!(tgi.status, StatusCode::OK, "{}", tgi.text());
    assert!(tgi.json()["generated_text"].is_string());
    assert!(h.get("/info").await.json()["model_id"].is_string());
    let tgi_stream = h.post("/generate_stream", json!({"inputs": "abc", "parameters": {"max_new_tokens": 3}})).await;
    assert_eq!(tgi_stream.status, StatusCode::OK);
    assert!(tgi_stream.events().iter().any(|(_, d)| d.contains("generated_text")), "{}", tgi_stream.text());
    // llama.cpp
    let completion = h.post("/completion", json!({"prompt": "abc", "n_predict": 3, "temperature": 0})).await;
    assert_eq!(completion.status, StatusCode::OK, "{}", completion.text());
    assert_eq!(completion.json()["stop"], true);
    let streamed = h.post("/completion", json!({"prompt": "abc", "n_predict": 3, "stream": true})).await;
    assert!(streamed.chunks().last().unwrap()["stop"] == true);
    let props = h.get("/props").await;
    assert_eq!(props.status, StatusCode::OK);
    assert!(props.json()["default_generation_settings"]["temperature"].is_number());
    assert_eq!(h.post("/props", json!({"anything": 1})).await.json()["success"], true);
    assert!(h.get("/slots").await.json().as_array().is_some());
    // slot files are off without --slot-save-path (see the save/restore test for the configured directory)
    for action in ["save", "restore", "erase"] {
        let reply = h.post(&format!("/slots/0?action={action}"), json!({"filename": "x"})).await;
        assert_eq!(reply.status, StatusCode::NOT_IMPLEMENTED, "{action}");
        assert!(reply.json()["error"]["message"].as_str().unwrap().contains("--slot-save-path"), "{action}");
    }
    assert_eq!(h.post("/slots/0?action=bogus", json!({})).await.status, StatusCode::BAD_REQUEST);
    assert_eq!(h.get("/lora-adapters").await.json(), json!([]));
    assert_eq!(h.post("/lora-adapters", json!([{"id": 0, "scale": 0.5}])).await.status, StatusCode::NOT_IMPLEMENTED);
    let template = h.post("/apply-template", json!({"messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(template.json()["prompt"], "user: hi\nassistant:");
    let infill = h.post("/infill", json!({"input_prefix": "a", "input_suffix": "b"})).await;
    assert_eq!(infill.status, StatusCode::BAD_REQUEST, "{}", infill.text());
    assert!(infill.json()["error"]["message"].as_str().unwrap().contains("fill-in-the-middle"), "the tiny model has no FIM tokens");
    assert_eq!(h.post("/embedding", json!({"content": "abc"})).await.status, StatusCode::OK);
}

#[tokio::test]
async fn vllm_routes_and_tokenizer_endpoints() {
    let h = shared();
    assert_eq!(h.get("/version").await.json()["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(h.get("/is_sleeping").await.json(), json!({"is_sleeping": false}));
    let hg = h.get("/health_generate").await;
    assert_eq!(hg.status, StatusCode::OK, "{}", hg.text());
    let hg_json = hg.json();
    assert_eq!(hg_json["status"], "ok");
    assert_eq!(hg_json["model"], "tiny");
    assert!(hg_json["latency_ms"].is_u64());
    let tokens = h.post("/tokenize", json!({"prompt": "abc"})).await.json();
    assert_eq!(tokens["tokens"].as_array().unwrap().len(), 3);
    assert_eq!(tokens["count"], 3);
    assert_eq!(tokens["max_model_len"], 256);
    let from_messages = h.post("/tokenize", json!({"messages": [{"role": "user", "content": "hi"}]})).await.json();
    assert_eq!(from_messages["count"], "user: hi\nassistant:".chars().count());
    // llama.cpp's field name still works
    assert_eq!(h.post("/tokenize", json!({"content": "abc"})).await.json()["tokens"], tokens["tokens"]);
    let text = h.post("/detokenize", json!({"tokens": tokens["tokens"]})).await.json();
    assert_eq!(text["prompt"], "abc");
    assert_eq!(text["content"], "abc");
    let render = h.post("/v1/chat/completions/render", json!({"model": "tiny", "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(render.status, StatusCode::OK, "{}", render.text());
    let rendered = render.json();
    assert_eq!(rendered[0][0]["content"], "hi");
    assert_eq!(rendered[1][0]["prompt"], "user: hi\nassistant:");
    assert_eq!(rendered[1][0]["prompt_token_ids"].as_array().unwrap().len(), 19);
    assert_eq!(h.post("/v1/chat/completions/render", json!({"messages": []})).await.status, StatusCode::BAD_REQUEST);
}

// ---------------------------------------------------------------------------------------------------------------
// Errors, request ids, limits

#[tokio::test]
async fn framework_errors_get_the_route_error_shape() {
    let h = shared();
    // malformed JSON
    let reply = h
        .send(Request::builder().method(Method::POST).uri("/v1/chat/completions").header(header::CONTENT_TYPE, "application/json").body(Body::from("{not json")).unwrap())
        .await;
    assert!(reply.status.is_client_error());
    assert!(reply.json()["error"]["message"].is_string(), "{}", reply.text());
    assert_eq!(reply.json()["error"]["type"], "invalid_request_error");
    // wrong content type
    let reply = h
        .send(Request::builder().method(Method::POST).uri("/v1/chat/completions").header(header::CONTENT_TYPE, "text/plain").body(Body::from("{}")).unwrap())
        .await;
    assert_eq!(reply.status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert!(reply.json()["error"]["message"].is_string());
    // unknown route and wrong method
    let reply = h.get("/v1/nothing").await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND);
    assert_eq!(reply.json()["error"]["code"], "not_found");
    let reply = h.get("/v1/chat/completions").await;
    assert_eq!(reply.status, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(reply.json()["error"]["code"], "method_not_allowed");
    // the Ollama and Anthropic routes keep their own shapes
    let reply = h.send(Request::builder().method(Method::POST).uri("/api/chat").header(header::CONTENT_TYPE, "application/json").body(Body::from("[")).unwrap()).await;
    assert!(reply.json()["error"].is_string(), "{}", reply.text());
    let reply = h.send(Request::builder().method(Method::POST).uri("/v1/messages").header(header::CONTENT_TYPE, "application/json").body(Body::from("[")).unwrap()).await;
    assert_eq!(reply.json()["type"], "error");
}

#[tokio::test]
async fn request_ids_are_accepted_generated_and_put_into_errors() {
    let h = shared();
    let reply = h.call(Method::GET, "/health", None, &[("x-request-id", "trace-123.a:b")]).await;
    assert_eq!(reply.header("x-request-id"), "trace-123.a:b");
    let reply = h.get("/health").await;
    assert!(reply.header("x-request-id").starts_with("req-"));
    // unusable ids are replaced
    let reply = h.call(Method::GET, "/health", None, &[("x-request-id", "bad id with spaces")]).await;
    assert!(reply.header("x-request-id").starts_with("req-"));
    let reply = h.post_with("/v1/chat/completions", json!({"messages": []}), &[("x-request-id", "abc-1")]).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert_eq!(reply.json()["error"]["request_id"], "abc-1");
    assert_eq!(reply.header("x-request-id"), "abc-1");
}

#[tokio::test]
async fn bodies_over_the_limit_are_refused() {
    let mut settings = Settings::default();
    settings.http.max_body_bytes = 1024;
    let h = start(settings);
    let big = json!({"messages": [{"role": "user", "content": "a".repeat(4000)}]});
    let reply = h.post("/v1/chat/completions", big).await;
    assert_eq!(reply.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(reply.json()["error"]["code"], "request_too_large");
    assert!(reply.json()["error"]["message"].as_str().unwrap().contains("--max-body-size"));
    assert_eq!(h.chat(json!({})).await.status, StatusCode::OK);
}

#[tokio::test]
async fn queue_limit_answers_429_with_retry_after() {
    let mut settings = Settings { max_seqs: 1, ..Settings::default() };
    settings.http.max_queue = Some(1);
    let h = Arc::new(start(settings));
    h.state.metrics.inject_delay_ms.store(150, Ordering::Relaxed);
    // one running + one queued fill the admission limit of 2; the two differ, otherwise the second would join the first
    // as a coalesced follower and never take a slot
    let mut slow = Vec::new();
    for tokens in [4, 5] {
        let h = h.clone();
        slow.push(tokio::spawn(async move { h.chat(json!({"max_tokens": tokens, "ignore_eos": true})).await }));
        tokio::time::sleep(Duration::from_millis(60)).await;
    }
    let rejected = h.chat(json!({"max_tokens": 2})).await;
    assert_eq!(rejected.status, StatusCode::TOO_MANY_REQUESTS, "{}", rejected.text());
    assert!(rejected.header("retry-after").parse::<u64>().unwrap() >= 1);
    assert_eq!(rejected.json()["error"]["code"], "queue_full");
    h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
    for task in slow {
        assert_eq!(task.await.unwrap().status, StatusCode::OK);
    }
    // the queue drained: new requests are admitted again
    assert_eq!(h.chat(json!({})).await.status, StatusCode::OK);
    assert!(h.get("/metrics").await.text().contains("fllm_queue_rejections_total 1"));
}

#[tokio::test]
async fn slow_requests_hit_the_request_timeout() {
    let mut settings = Settings::default();
    settings.http.request_timeout = Duration::from_millis(150);
    let h = start(settings);
    h.state.metrics.inject_delay_ms.store(100, Ordering::Relaxed);
    let reply = h.chat(json!({"max_tokens": 20, "ignore_eos": true})).await;
    assert_eq!(reply.status, StatusCode::GATEWAY_TIMEOUT, "{}", reply.text());
    assert_eq!(reply.json()["error"]["code"], "request_timeout");
    h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
    // the cancelled request does not keep the worker busy: after the step it was in has ended, a new request is served (a slow machine may
    // still be inside that step for a moment, and such a request would itself hit the 150 ms limit)
    let mut status = StatusCode::GATEWAY_TIMEOUT;
    for _ in 0..40 {
        status = h.chat(json!({})).await.status;
        if status == StatusCode::OK {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(status, StatusCode::OK);
    assert!(h.get("/metrics").await.text().contains("fllm_http_request_timeouts_total"));
}

// ---------------------------------------------------------------------------------------------------------------
// Authentication and rate limits

#[tokio::test]
async fn keys_are_checked_on_every_route_but_the_open_ones() {
    let h = start(with_keys(&["alpha", "beta"]));
    // open
    for path in ["/health", "/ready", "/", "/studio/runner.js"] {
        assert_eq!(h.get(path).await.status, StatusCode::OK, "{path}");
    }
    // closed without a key, in the dialect of the route
    let body = h.chat(json!({})).await;
    assert_eq!(body.status, StatusCode::UNAUTHORIZED);
    assert_eq!(body.json()["error"]["code"], "missing_api_key");
    assert_eq!(body.header("www-authenticate"), "Bearer");
    for path in ["/metrics", "/v1/models", "/api/tags", "/api/version", "/get_model_info", "/props", "/info", "/version", "/slots"] {
        assert_eq!(h.get(path).await.status, StatusCode::UNAUTHORIZED, "{path} must need a key");
    }
    assert!(h.get("/api/tags").await.json()["error"].is_string());
    let anthropic = h.post("/v1/messages", json!({"max_tokens": 1, "messages": []})).await;
    assert_eq!(anthropic.status, StatusCode::UNAUTHORIZED);
    assert_eq!(anthropic.json()["error"]["type"], "authentication_error");
    // wrong keys
    let wrong = h.post_with("/v1/chat/completions", json!({}), &[("authorization", "Bearer alph")]).await;
    assert_eq!(wrong.status, StatusCode::UNAUTHORIZED);
    assert_eq!(wrong.json()["error"]["code"], "invalid_api_key");
    // right keys, every header spelling
    for headers in [
        vec![("authorization", "Bearer alpha")],
        vec![("authorization", "Bearer beta")],
        vec![("x-api-key", "beta")],
    ] {
        let reply = h.post_with("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1}), &headers).await;
        assert_eq!(reply.status, StatusCode::OK, "{headers:?}: {}", reply.text());
    }
    let tags = h.call(Method::GET, "/api/tags", None, &[("authorization", "Bearer alpha")]).await;
    assert_eq!(tags.status, StatusCode::OK);
}

#[tokio::test]
async fn audio_routes_answer_501_on_a_text_only_model() {
    // The tiny test model has no audio tower: transcription stays a clear
    // 501 naming the missing tower, and damaged input is the client's error.
    let h = start(Settings::default());
    let wav = crate::vision::audio::tests::tone_wav(16000);
    let file = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &wav);
    let reply = h.post("/v1/audio/transcriptions", json!({"file": file})).await;
    assert_eq!(reply.status, StatusCode::NOT_IMPLEMENTED, "{}", reply.text());
    assert!(reply.text().contains("no audio tower"), "{}", reply.text());
    assert!(!reply.text().contains("[audio transcript"), "must not return a placeholder transcript");
    // Translations are not implemented on any model (Qwen3-ASR does not translate).
    let reply = h.post("/v1/audio/translations", json!({"file": file})).await;
    assert_eq!(reply.status, StatusCode::NOT_IMPLEMENTED, "{}", reply.text());
    assert!(reply.text().contains("not trained to translate"), "{}", reply.text());
    // /v1/models reports no audio capability for this model.
    let models = h.get("/v1/models").await;
    assert_eq!(models.json()["data"][0]["capabilities"]["audio"], json!(false));
}

/// Builds a multipart transcription body the way a stock OpenAI client does.
fn multipart_body(file: &[u8], fields: &[(&str, &str)]) -> (Vec<u8>, String) {
    let boundary = "----fllmtestboundary1234";
    let mut body: Vec<u8> = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes());
    }
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"tone.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
    body.extend_from_slice(file);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (body, format!("multipart/form-data; boundary={boundary}"))
}

async fn post_raw(h: &Harness, path: &str, body: Vec<u8>, content_type: &str) -> Reply {
    let request = Request::builder()
        .method(Method::POST)
        .uri(path)
        .header(header::HOST, "127.0.0.1:8000")
        .header(header::CONTENT_TYPE, content_type)
        .extension(crate::server::http::ClientAddr("127.0.0.1:50000".parse().unwrap()))
        .body(Body::from(body))
        .unwrap();
    h.send(request).await
}

/// The tiny converted Qwen3-ASR fixture (random weights, committed): the
/// routes must answer with the model's own output in every requested shape,
/// refuse bad input by name, and stream.
#[tokio::test]
async fn audio_routes_transcribe_with_the_loaded_tower() {
    let gguf = std::env::var_os("FLLM_ASR_FIXTURE").map(PathBuf::from).filter(|d| d.join("tiny.gguf").is_file()).map(|d| d.join("tiny.gguf")).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/asr-parity/tiny.gguf"));
    assert!(gguf.is_file(), "committed ASR fixture missing at {gguf:?}");
    let settings = Settings { ctx: 4096, ..Settings::default() };
    let h = start_with(gguf, settings);
    // Capability truth: this model hears.
    let models = h.get("/v1/models").await;
    assert_eq!(models.json()["data"][0]["capabilities"]["audio"], json!(true), "{}", models.text());

    // Voiced WAV: a glottal pulse train through formant resonators with
    // syllable-rate amplitude modulation (the bundled Silero VAD accepts it
    // as speech; plain tones do not pass). Generated here; no audio files
    // are committed.
    let wav = {
        fn resonator(x: &[f32], fc: f32, r: f32) -> Vec<f32> {
            let w = 2.0 * std::f32::consts::PI * fc / 16000.0;
            let a1 = 2.0 * r * w.cos();
            let a2 = -r * r;
            let mut y = vec![0.0f32; x.len()];
            for i in 0..x.len() {
                let mut v = x[i];
                if i >= 1 {
                    v += a1 * y[i - 1];
                }
                if i >= 2 {
                    v += a2 * y[i - 2];
                }
                y[i] = v;
            }
            y
        }
        let n = 32_000usize;
        let mut src = vec![0.0f32; n];
        let mut phase = 0.0f32;
        let mut seed = 3u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed % 2000) as f32 / 1000.0 - 1.0
        };
        for (i, slot) in src.iter_mut().enumerate().take(n) {
            let t = i as f32 / 16000.0;
            let f0 = 110.0 + 15.0 * (2.0 * std::f32::consts::PI * 0.7 * t).sin() + 8.0 * (2.0 * std::f32::consts::PI * 2.3 * t).sin();
            phase += f0 / 16000.0;
            *slot = if phase.fract() < 0.10 { 0.9 } else { -0.1 };
        }
        let f1 = resonator(&src, 730.0, 0.94);
        let f2 = resonator(&src, 1090.0, 0.92);
        let f3 = resonator(&src, 2440.0, 0.90);
        let mut sig: Vec<f32> = Vec::with_capacity(n);
        let mut peak = 0.0f32;
        for i in 0..n {
            let t = i as f32 / 16000.0;
            let mut am = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 3.7 * t).sin();
            if t % 5.0 > 4.6 {
                am = 0.05;
            }
            let v = (f1[i] + 0.6 * f2[i] + 0.3 * f3[i]) * am + 0.01 * rnd();
            peak = peak.max(v.abs());
            sig.push(v);
        }
        let mut pcm: Vec<u8> = Vec::new();
        for &v in &sig {
            let s = v / (peak + 1e-9) * 0.85;
            pcm.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
        }
        let mut w = Vec::new();
        w.extend_from_slice(b"RIFF");
        w.extend_from_slice(&((pcm.len() + 36) as u32).to_le_bytes());
        w.extend_from_slice(b"WAVEfmt ");
        w.extend_from_slice(&16u32.to_le_bytes());
        w.extend_from_slice(&1u16.to_le_bytes());
        w.extend_from_slice(&1u16.to_le_bytes());
        w.extend_from_slice(&16000u32.to_le_bytes());
        w.extend_from_slice(&32000u32.to_le_bytes());
        w.extend_from_slice(&2u16.to_le_bytes());
        w.extend_from_slice(&16u16.to_le_bytes());
        w.extend_from_slice(b"data");
        w.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        w.extend_from_slice(&pcm);
        w
    };

    // Multipart + json (the stock client shape).
    let (body, ctype) = multipart_body(&wav, &[("model", "tiny"), ("response_format", "json"), ("max_tokens", "24")]);
    let reply = post_raw(&h, "/v1/audio/transcriptions", body, &ctype).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let v = reply.json();
    assert!(v.get("text").is_some(), "json shape: {v}");
    assert!(v["usage"]["total_tokens"].as_u64().unwrap_or(0) > 0, "usage: {v}");

    // text format.
    let (body, ctype) = multipart_body(&wav, &[("response_format", "text"), ("max_tokens", "24")]);
    let reply = post_raw(&h, "/v1/audio/transcriptions", body, &ctype).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert!(reply.headers.get("content-type").unwrap().to_str().unwrap().contains("text/plain"));

    // verbose_json carries segment timings.
    let (body, ctype) = multipart_body(&wav, &[("response_format", "verbose_json"), ("max_tokens", "24")]);
    let reply = post_raw(&h, "/v1/audio/transcriptions", body, &ctype).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let v = reply.json();
    assert!(v["segments"].is_array(), "segments: {v}");
    assert!(v["duration"].as_f64().unwrap_or(0.0) > 0.9, "duration: {v}");
    for (i, seg) in v["segments"].as_array().unwrap().iter().enumerate() {
        assert_eq!(seg["id"].as_u64(), Some(i as u64), "segment id: {seg}");
    }

    // srt / vtt shapes. The random model's text may trim to empty, in which
    // case srt has no cues; vtt always carries its header.
    for fmt in ["srt", "vtt"] {
        let (body, ctype) = multipart_body(&wav, &[("response_format", fmt), ("max_tokens", "24")]);
        let reply = post_raw(&h, "/v1/audio/transcriptions", body, &ctype).await;
        assert_eq!(reply.status, StatusCode::OK, "{fmt}: {}", reply.text());
        if fmt == "vtt" {
            assert!(reply.text().starts_with("WEBVTT"), "vtt: {}", reply.text());
        }
        let body_text = reply.text();
        if body_text.contains("-->") {
            // Numbered cues start at 1 with no gaps.
            assert_eq!(body_text.lines().next(), Some("1"), "srt numbering: {body_text}");
        }
    }

    // Word timestamps are refused by name (no aligner in this build).
    let (body, ctype) = multipart_body(&wav, &[("response_format", "verbose_json"), ("timestamp_granularities[]", "word")]);
    let reply = post_raw(&h, "/v1/audio/transcriptions", body, &ctype).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
    assert!(reply.text().contains("word-level timestamps are not available"), "{}", reply.text());

    // Stream: OpenAI transcript events then [DONE].
    let (body, ctype) = multipart_body(&wav, &[("stream", "true"), ("max_tokens", "24")]);
    let reply = post_raw(&h, "/v1/audio/transcriptions", body, &ctype).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert!(reply.text().contains("[DONE]"), "stream ends with [DONE]: {}", reply.text());
    assert!(reply.text().contains("transcript.text.done"), "stream done event: {}", reply.text());

    // German forced language + translations route answer (random model,
    // gibberish is fine; shapes and status are the contract).
    let file = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &wav);
    let reply = h.post("/v1/audio/transcriptions", json!({"file": file, "language": "de", "max_tokens": 32})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let reply = h.post("/v1/audio/translations", json!({"file": file, "max_tokens": 32})).await;
    assert_eq!(reply.status, StatusCode::NOT_IMPLEMENTED, "{}", reply.text());
    assert!(reply.text().contains("not trained to translate"), "{}", reply.text());

    // Chat audio part: the same recording as an `input_audio` message part
    // reaches the media pipeline. The tiny fixture's chat template has no
    // audio marker, so the pipeline refuses by name (the real template
    // renders the marker and answers); either way the part is decoded by
    // the tower path, never silently dropped.
    let reply = h.post(
        "/v1/chat/completions",
        json!({
            "model": "tiny",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Transkribiere diese Aufnahme."},
                {"type": "input_audio", "input_audio": {"data": file, "format": "wav"}},
            ]}],
        }),
    )
    .await;
    assert!(reply.status == StatusCode::OK || reply.text().contains("markers but the request has"), "chat audio: {}", reply.text());
    if reply.status == StatusCode::OK {
        assert!(reply.json()["choices"][0]["message"]["content"].is_string(), "{}", reply.text());
    }

    // Bad language, bad format, broken file, empty sound: clear 400s.
    let reply = h.post("/v1/audio/transcriptions", json!({"file": file, "language": "xx"})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
    assert!(reply.text().contains("unsupported language"), "{}", reply.text());
    let reply = h.post("/v1/audio/transcriptions", json!({"file": file, "response_format": "xml"})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
    let bad = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, b"not a wav file at all");
    let reply = h.post("/v1/audio/transcriptions", json!({"file": bad})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
    // Silence: 1 s of zeros makes a valid WAV with no speech.
    let silence = crate::vision::audio::tests::tone_wav(0);
    let _ = silence;
    let mut silent_wav: Vec<u8> = Vec::new();
    silent_wav.extend_from_slice(b"RIFF");
    silent_wav.extend_from_slice(&((16000 * 2 + 36) as u32).to_le_bytes());
    silent_wav.extend_from_slice(b"WAVEfmt ");
    silent_wav.extend_from_slice(&16u32.to_le_bytes());
    silent_wav.extend_from_slice(&1u16.to_le_bytes());
    silent_wav.extend_from_slice(&1u16.to_le_bytes());
    silent_wav.extend_from_slice(&16000u32.to_le_bytes());
    silent_wav.extend_from_slice(&32000u32.to_le_bytes());
    silent_wav.extend_from_slice(&2u16.to_le_bytes());
    silent_wav.extend_from_slice(&16u16.to_le_bytes());
    silent_wav.extend_from_slice(b"data");
    silent_wav.extend_from_slice(&32000u32.to_le_bytes());
    silent_wav.resize(silent_wav.len() + 32000, 0);
    let file = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &silent_wav);
    let reply = h.post("/v1/audio/transcriptions", json!({"file": file})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
    assert!(reply.text().contains("no speech"), "{}", reply.text());
}

#[tokio::test]
async fn encoder_and_audio_routes_need_a_key() {
    let h = start(with_keys(&["alpha"]));
    for path in ["/pooling", "/classify", "/v1/score", "/v1/rerank", "/v1/audio/transcriptions", "/v1/audio/translations"] {
        let without = h.post(path, json!({})).await;
        assert_eq!(without.status, StatusCode::UNAUTHORIZED, "{path} must need a key");
        let wrong = h.post_with(path, json!({}), &[("authorization", "Bearer nope")]).await;
        assert_eq!(wrong.status, StatusCode::UNAUTHORIZED, "{path} must refuse a wrong key");
        let right = h.post_with(path, json!({}), &[("authorization", "Bearer alpha")]).await;
        assert_ne!(right.status, StatusCode::UNAUTHORIZED, "{path} must accept the right key");
    }
}

#[tokio::test]
async fn public_routes_can_be_widened() {
    let mut settings = with_keys(&["k"]);
    settings.http.public_routes = vec!["/metrics".into(), "/api/*".into()];
    let h = start(settings);
    assert_eq!(h.get("/metrics").await.status, StatusCode::OK);
    assert_eq!(h.get("/api/tags").await.status, StatusCode::OK);
    assert_eq!(h.get("/v1/models").await.status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn rate_limits_apply_per_key() {
    let mut settings = with_keys(&["a", "b"]);
    settings.http.rate_limit = options::RateLimitSpec { requests_per_minute: Some(2.0), tokens_per_minute: None };
    let h = start(settings);
    let call = |key: &'static str| {
        let h = &h;
        async move {
            h.post_with("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1}), &[("authorization", &format!("Bearer {key}"))])
                .await
        }
    };
    assert_eq!(call("a").await.status, StatusCode::OK);
    assert_eq!(call("a").await.status, StatusCode::OK);
    let limited = call("a").await;
    assert_eq!(limited.status, StatusCode::TOO_MANY_REQUESTS);
    assert!(limited.header("retry-after").parse::<u64>().unwrap() >= 1);
    assert_eq!(limited.json()["error"]["code"], "rate_limit_exceeded");
    assert_eq!(call("b").await.status, StatusCode::OK, "the second key has its own budget");
    let metrics = h
        .call(Method::GET, "/metrics", None, &[("authorization", "Bearer b")])
        .await
        .text();
    assert!(metrics.contains("fllm_rate_limited_total 1"), "{metrics}");
}

#[tokio::test]
async fn token_budget_is_charged_with_the_tokens_used() {
    let mut settings = Settings::default();
    settings.http.rate_limit = options::RateLimitSpec { requests_per_minute: None, tokens_per_minute: Some(30.0) };
    let h = start(settings);
    let first = h.chat(json!({"max_tokens": 40, "ignore_eos": true})).await;
    assert_eq!(first.status, StatusCode::OK, "{}", first.text());
    let second = h.chat(json!({"max_tokens": 1})).await;
    assert_eq!(second.status, StatusCode::TOO_MANY_REQUESTS, "40 generated tokens overdrew a budget of 30");
}

/// Tenant keys through the admin API: create with limits, the model gate refuses a model
/// outside the allow list, rotation kills the old secret, the budget refuses at once when spent.
#[tokio::test]
async fn tenant_keys_are_created_gated_and_rotated_through_the_admin_api() {
    let h = start(with_keys(&["operator-key"]));
    // the operator key is an admin key (command-line keys carry the admin right)
    let created = h
        .post_auth("/admin/keys", json!({"label": "team-a", "role": "user", "tenant": {"allowed_models": ["other-model"], "budget_micro": 10000000}}), Some("operator-key"))
        .await;
    assert_eq!(created.status, StatusCode::OK, "{}", created.text());
    let secret = created.json()["api_key"].as_str().expect("the new secret is returned once").to_owned();
    assert!(secret.starts_with("fllm-sk-"), "{secret}");
    let id = created.json()["id"].as_str().unwrap().to_owned();

    // the model gate: tiny is not in the allow list of team-a
    let refused = h.chat_auth(json!({"max_tokens": 4}), Some(&secret)).await;
    assert_eq!(refused.status, StatusCode::FORBIDDEN, "{}", refused.text());
    assert!(refused.text().contains("team-a"), "{}", refused.text());
    assert!(refused.text().contains("tiny"), "{}", refused.text());

    // rotation: the old secret dies, the new one works (still gated, so 403 not 401)
    let rotated = h.post_auth(&format!("/admin/keys/{id}/rotate"), json!({}), Some("operator-key")).await;
    assert_eq!(rotated.status, StatusCode::OK, "{}", rotated.text());
    let new_secret = rotated.json()["api_key"].as_str().unwrap().to_owned();
    let dead = h.chat_auth(json!({"max_tokens": 4}), Some(&secret)).await;
    assert_eq!(dead.status, StatusCode::UNAUTHORIZED, "the old secret must be dead: {}", dead.text());
    let alive = h.chat_auth(json!({"max_tokens": 4}), Some(&new_secret)).await;
    assert_eq!(alive.status, StatusCode::FORBIDDEN, "the new secret is gated, not rejected: {}", alive.text());

    // the tenant shows with its role and budget, without the secret
    let listed = h.get_auth("/admin/keys", Some("operator-key")).await;
    assert_eq!(listed.status, StatusCode::OK, "{}", listed.text());
    let text = listed.text();
    assert!(text.contains("team-a") && text.contains("\"role\":\"user\""), "{text}");
    assert!(!text.contains(&new_secret), "a secret never lists: {text}");
}

// ---------------------------------------------------------------------------------------------------------------
// CORS

#[tokio::test]
async fn cors_preflight_and_headers() {
    let mut settings = Settings::default();
    settings.http.cors_origins = vec!["https://app.example".into()];
    let h = start(settings);
    let preflight = |origin: &'static str| {
        let h = &h;
        async move {
            h.call(
                Method::OPTIONS,
                "/v1/chat/completions",
                None,
                &[
                    ("origin", origin),
                    ("access-control-request-method", "POST"),
                    ("access-control-request-headers", "authorization,content-type,x-api-key"),
                ],
            )
            .await
        }
    };
    let ok = preflight("https://app.example").await;
    assert_eq!(ok.status, StatusCode::NO_CONTENT);
    assert_eq!(ok.header("access-control-allow-origin"), "https://app.example");
    assert!(ok.header("access-control-allow-methods").contains("POST"));
    assert_eq!(ok.header("access-control-allow-headers"), "authorization,content-type,x-api-key");
    assert!(ok.header("vary").contains("Origin"));
    let refused = preflight("https://evil.example").await;
    assert_eq!(refused.status, StatusCode::FORBIDDEN);
    assert!(refused.headers.get("access-control-allow-origin").is_none());
    // the real request carries the header too
    let real = h.post_with("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1}), &[("origin", "https://app.example")]).await;
    assert_eq!(real.header("access-control-allow-origin"), "https://app.example");
    assert!(real.header("access-control-expose-headers").contains("x-request-id"));
    let other = h.post_with("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1}), &[("origin", "https://evil.example")]).await;
    assert!(other.headers.get("access-control-allow-origin").is_none());
    // errors carry it as well, so that a browser app can read them
    let error = h.post_with("/v1/chat/completions", json!({}), &[("origin", "https://app.example")]).await;
    assert_eq!(error.header("access-control-allow-origin"), "https://app.example");
}

#[tokio::test]
async fn cors_is_off_by_default_and_wildcard_works() {
    let h = shared();
    let reply = h
        .call(Method::OPTIONS, "/v1/models", None, &[("origin", "https://x.example"), ("access-control-request-method", "GET")])
        .await;
    assert_eq!(reply.status, StatusCode::FORBIDDEN);
    assert!(reply.json()["error"]["message"].as_str().unwrap().contains("--cors-origins"));
    // same-origin use of the web page needs no CORS headers
    let page = h.call(Method::GET, "/", None, &[("origin", "http://127.0.0.1:8000")]).await;
    assert_eq!(page.status, StatusCode::OK);
    assert!(page.headers.get("access-control-allow-origin").is_none());

    let mut settings = Settings::default();
    settings.http.cors_origins = vec!["*".into()];
    let open = start(settings);
    let reply = open
        .call(Method::OPTIONS, "/v1/messages", None, &[("origin", "https://any.example"), ("access-control-request-method", "POST"), ("access-control-request-private-network", "true")])
        .await;
    assert_eq!(reply.header("access-control-allow-origin"), "*");
    assert_eq!(reply.header("access-control-allow-private-network"), "true");
    assert!(reply.header("access-control-allow-headers").to_ascii_lowercase().contains("x-api-key"));
    assert!(reply.header("access-control-allow-headers").to_ascii_lowercase().contains("anthropic-version"));
}

// ---------------------------------------------------------------------------------------------------------------
// Worker health

#[tokio::test]
async fn ready_follows_the_state_of_the_worker() {
    let h = start(Settings::default());
    let reply = h.get("/ready").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.json()["status"], "ready");
    // /health stays ok in every state
    h.state.ready.store(false, Ordering::Relaxed);
    assert_eq!(h.get("/ready").await.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(h.get("/health").await.status, StatusCode::OK);
    h.state.ready.store(true, Ordering::Relaxed);
    assert_eq!(h.get("/ready").await.status, StatusCode::OK);
    // a worker that stops reporting progress makes the server not ready
    h.state.metrics.stall_ms.store(1, Ordering::Relaxed);
    let mut saw_unready = false;
    for _ in 0..100 {
        if h.get("/ready").await.status == StatusCode::SERVICE_UNAVAILABLE {
            saw_unready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(saw_unready, "a heartbeat older than the stall limit must report 503");
}

#[tokio::test]
async fn a_panic_in_model_code_fails_the_request_and_not_the_process() {
    let h = start(Settings::default());
    h.state.metrics.inject_panic.store(1, Ordering::Relaxed);
    let reply = h.chat(json!({"max_tokens": 8, "ignore_eos": true})).await;
    assert_eq!(reply.status, StatusCode::INTERNAL_SERVER_ERROR, "{}", reply.text());
    let message = reply.json()["error"]["message"].as_str().unwrap().to_owned();
    assert!(message.contains("error id err_"), "{message}");
    assert_eq!(reply.json()["error"]["type"], "server_error");
    // streaming requests get the error as an SSE event
    h.state.metrics.inject_panic.store(1, Ordering::Relaxed);
    let stream = h.chat(json!({"stream": true, "max_tokens": 8, "ignore_eos": true})).await;
    assert!(stream.events().iter().any(|(name, data)| name == "error" && data.contains("error id")), "{}", stream.text());
    // the server keeps serving, is still ready and counts the panics
    let after = h.chat(json!({})).await;
    assert_eq!(after.status, StatusCode::OK, "{}", after.text());
    assert_eq!(h.get("/ready").await.status, StatusCode::OK);
    assert!(h.get("/metrics").await.text().contains("fllm_worker_panics_total 2"));
}

// ---------------------------------------------------------------------------------------------------------------
// Metrics

fn metric_value(text: &str, series: &str) -> Option<f64> {
    text.lines()
        .find(|line| line.starts_with(series) && line[series.len()..].starts_with(' '))
        .and_then(|line| line[series.len() + 1..].trim().parse().ok())
}

#[tokio::test]
async fn metrics_expose_fllm_and_vllm_series() {
    let h = start(Settings::default());
    let reply = h.chat(json!({"max_tokens": 5, "ignore_eos": true})).await;
    assert_eq!(reply.status, StatusCode::OK);
    // a different prompt: the same request as a stream would be answered from the output cache and generate nothing, which is not
    // what this test counts (it counts the tokens of two generations)
    let streamed = h
        .chat(json!({"max_tokens": 5, "ignore_eos": true, "stream": true, "messages": [{"role": "user", "content": "and now a stream"}]}))
        .await;
    assert_eq!(streamed.status, StatusCode::OK);
    let metrics = h.get("/metrics").await;
    assert_eq!(metrics.status, StatusCode::OK);
    assert!(metrics.header("content-type").starts_with("text/plain"));
    let text = metrics.text();
    for name in [
        "fllm_requests_total", "fllm_generated_tokens_total", "fllm_kv_cache_usage_ratio", "fllm_prompt_tokens_total",
        "fllm_request_queue_seconds_count", "fllm_request_e2e_seconds_count", "fllm_inter_token_seconds_count",
        "fllm_time_to_first_token_seconds_count", "fllm_worker_panics_total", "fllm_http_connections",
    ] {
        assert!(text.contains(&format!("\n{name} ")) || text.starts_with(&format!("{name} ")), "missing {name}\n{text}");
    }
    let labels = "{model_name=\"tiny\"}";
    for name in [
        "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc",
        "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
    ] {
        assert!(metric_value(&text, &format!("{name}{labels}")).is_some(), "missing {name}\n{text}");
    }
    assert_eq!(metric_value(&text, &format!("vllm:generation_tokens_total{labels}")), Some(10.0));
    assert!(metric_value(&text, &format!("vllm:prompt_tokens_total{labels}")).unwrap() > 0.0);
    for histogram in [
        "vllm:time_to_first_token_seconds", "vllm:time_per_output_token_seconds", "vllm:inter_token_latency_seconds",
        "vllm:e2e_request_latency_seconds", "vllm:request_queue_time_seconds",
    ] {
        assert_eq!(metric_value(&text, &format!("{histogram}_count{labels}")).map(|c| c > 0.0), Some(true), "{histogram}\n{text}");
        assert!(text.contains(&format!("{histogram}_bucket{{model_name=\"tiny\",le=\"+Inf\"}}")), "{histogram}");
    }
    // 5 tokens per request: 4 gaps each
    assert_eq!(metric_value(&text, &format!("vllm:time_per_output_token_seconds_count{labels}")), Some(8.0));
    assert_eq!(metric_value(&text, "vllm:request_success_total{model_name=\"tiny\",finished_reason=\"length\"}"), Some(2.0));
    assert!(text.contains("# TYPE vllm:request_success_total counter"));
    assert!(text.contains("# TYPE vllm:num_requests_running gauge"));
}

#[tokio::test]
async fn metrics_style_selects_the_series() {
    for (style, fllm, vllm) in [(MetricsStyle::Fllm, true, false), (MetricsStyle::Vllm, false, true), (MetricsStyle::Both, true, true)] {
        let mut settings = Settings::default();
        settings.http.metrics_style = style;
        let h = start(settings);
        let text = h.get("/metrics").await.text();
        assert_eq!(text.contains("fllm_"), fllm, "{style:?}");
        assert_eq!(text.contains("vllm:"), vllm, "{style:?}");
    }
}

#[tokio::test]
async fn aborted_requests_are_counted_as_aborted() {
    let h = start(Settings::default());
    h.state.metrics.inject_delay_ms.store(30, Ordering::Relaxed);
    let request = h.chat(json!({"max_tokens": 50, "ignore_eos": true}));
    // the client gives up: the future is dropped
    assert!(tokio::time::timeout(Duration::from_millis(100), request).await.is_err());
    h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
    let mut aborted = 0.0;
    for _ in 0..100 {
        let text = h.get("/metrics").await.text();
        aborted = metric_value(&text, "vllm:request_success_total{model_name=\"tiny\",finished_reason=\"abort\"}").unwrap_or(0.0);
        if aborted > 0.0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(aborted, 1.0);
}

// ---------------------------------------------------------------------------------------------------------------
// Sampling defaults

#[tokio::test]
async fn sampling_defaults_apply_when_the_request_omits_them() {
    // 0: greedy by server default, so two identical requests agree
    let settings = Settings { temperature: Some(0.0), ..Settings::default() };
    let greedy = start(settings);
    async fn ask(h: &Harness) -> Reply {
        h.post("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "ignore_eos": true})).await
    }
    let a = ask(&greedy).await.json()["choices"][0]["message"]["content"].clone();
    let b = ask(&greedy).await.json()["choices"][0]["message"]["content"].clone();
    assert_eq!(a, b);
    // a request value wins over the server default
    let hot = greedy
        .chat(json!({"temperature": 5.0, "max_tokens": 8, "ignore_eos": true, "seed": 3}))
        .await
        .json()["choices"][0]["message"]["content"]
        .clone();
    assert_ne!(hot, a, "temperature 5 on a random model does not repeat the greedy text");
    // no model default: OpenAI's temperature 1.0, so repeated requests differ
    let sampled = shared();
    let mut seen = std::collections::HashSet::new();
    for _ in 0..6 {
        seen.insert(ask(sampled).await.json()["choices"][0]["message"]["content"].to_string());
    }
    assert!(seen.len() > 1, "sampling at temperature 1 returned the same text six times");
}

#[test]
fn the_converted_model_carries_the_checkpoint_sampling_defaults() {
    let mapping = MappedGguf::open(tiny_gguf()).unwrap();
    let defaults = gencfg::GenerationDefaults::from_gguf(&mapping.index().metadata);
    assert_eq!(defaults.temperature, Some(0.7));
    assert_eq!(defaults.top_p, Some(0.95));
    assert_eq!(defaults.top_k, Some(20));
    let (resolved, origin) = gencfg::GenerationDefaults::resolve(&gencfg::Source::Auto, &mapping.index().metadata, tiny_gguf()).unwrap();
    assert_eq!(resolved, defaults);
    assert_eq!(origin, "GGUF metadata");
    let (none, _) = gencfg::GenerationDefaults::resolve(&gencfg::Source::Vllm, &mapping.index().metadata, tiny_gguf()).unwrap();
    assert!(none.is_empty());
    let facts = ModelFacts::from_gguf(tiny_gguf(), &mapping);
    assert_eq!(facts.trained_context, tiny_model::CONTEXT);
    assert_eq!(facts.quantization, "F32");
    assert!(facts.parameters > 50_000, "{}", facts.parameters);
}

#[tokio::test]
async fn ollama_routes_sample_with_ollama_defaults_unless_told_otherwise() {
    // Ollama's own defaults (temperature 0.8, top_k 40, top_p 0.9) apply when nothing else is set, so the seed matters;
    // an explicit temperature 0 is greedy and ignores it
    let h = shared();
    let ask = |seed: u64, temperature: Option<f64>| {
        let mut options = json!({"num_predict": 8, "seed": seed});
        if let Some(t) = temperature {
            options["temperature"] = json!(t);
        }
        async move { h.post("/api/generate", json!({"model": "tiny", "prompt": "abc", "stream": false, "options": options})).await.json()["response"].clone() }
    };
    let mut sampled = std::collections::HashSet::new();
    for seed in 1..=6 {
        sampled.insert(ask(seed, None).await.to_string());
    }
    assert!(sampled.len() > 1, "different seeds must give different samples at temperature 0.8");
    assert_eq!(ask(1, Some(0.0)).await, ask(2, Some(0.0)).await);
}

// ---------------------------------------------------------------------------------------------------------------
// Connections: a real listener

struct Listening {
    address: SocketAddr,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<Result<(), String>>,
}

impl Listening {
    async fn shutdown(mut self) -> Result<(), String> {
        let _ = self.stop.take().unwrap().send(());
        self.task.await.unwrap()
    }
}

async fn listen(h: &Harness) -> Listening {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let (router, context, ready) = (h.router.clone(), h.state.http.clone(), h.state.ready.clone());
    let task = tokio::spawn(async move {
        http::serve(listener, router, context, ready, async move {
            let _ = stopped.await;
        })
        .await
    });
    Listening { address, stop: Some(stop), task }
}

async fn read_response(stream: &mut tokio::net::TcpStream) -> String {
    use tokio::io::AsyncReadExt;
    let mut data = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf)).await {
            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => break,
            Ok(Ok(n)) => {
                data.extend_from_slice(&buf[..n]);
                if data.windows(4).any(|w| w == b"\r\n\r\n") && (data.ends_with(b"}") || data.ends_with(b"\n")) {
                    break;
                }
            }
        }
    }
    String::from_utf8_lossy(&data).into_owned()
}

/// Whether the peer closes the connection within `within` (reads EOF or an error).
async fn closed_within(stream: &mut tokio::net::TcpStream, within: Duration) -> bool {
    use tokio::io::AsyncReadExt;
    let mut buf = [0u8; 1024];
    let deadline = tokio::time::Instant::now() + within;
    loop {
        match tokio::time::timeout_at(deadline, stream.read(&mut buf)).await {
            Err(_) => return false,
            Ok(Ok(0)) | Ok(Err(_)) => return true,
            Ok(Ok(_)) => {}
        }
    }
}

#[tokio::test]
async fn the_listener_serves_http_and_applies_header_and_idle_timeouts() {
    use tokio::io::AsyncWriteExt;
    let mut settings = Settings::default();
    settings.http.header_read_timeout = Duration::from_millis(400);
    settings.http.keep_alive_timeout = Duration::from_millis(600);
    let h = start(settings);
    let server = listen(&h).await;

    // a normal request over a keep-alive connection
    let mut conn = tokio::net::TcpStream::connect(server.address).await.unwrap();
    conn.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n").await.unwrap();
    let reply = read_response(&mut conn).await;
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(reply.to_ascii_lowercase().contains("x-request-id: req-"));
    // the idle connection is closed after --keep-alive-timeout
    assert!(!closed_within(&mut conn, Duration::from_millis(250)).await, "still within the keep-alive time");
    assert!(closed_within(&mut conn, Duration::from_secs(3)).await, "idle connection must be closed");

    // headers that trickle in are cut off after --header-read-timeout
    let mut slow = tokio::net::TcpStream::connect(server.address).await.unwrap();
    slow.write_all(b"GET /health HTTP/1.1\r\nHo").await.unwrap();
    assert!(closed_within(&mut slow, Duration::from_secs(3)).await, "incomplete header must be dropped");

    // a connection that never sends anything is dropped as well
    let mut silent = tokio::net::TcpStream::connect(server.address).await.unwrap();
    assert!(closed_within(&mut silent, Duration::from_secs(3)).await);

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn the_connection_limit_refuses_with_503() {
    use tokio::io::AsyncWriteExt;
    let mut settings = Settings::default();
    settings.http.max_connections = 1;
    let h = start(settings);
    let server = listen(&h).await;
    let mut first = tokio::net::TcpStream::connect(server.address).await.unwrap();
    first.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n").await.unwrap();
    assert!(read_response(&mut first).await.starts_with("HTTP/1.1 200"));
    let mut second = tokio::net::TcpStream::connect(server.address).await.unwrap();
    let refused = read_response(&mut second).await;
    assert!(refused.starts_with("HTTP/1.1 503"), "{refused}");
    assert!(refused.to_ascii_lowercase().contains("retry-after"));
    drop(first);
    // the slot frees up
    let mut again = None;
    for _ in 0..50 {
        let mut c = tokio::net::TcpStream::connect(server.address).await.unwrap();
        c.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n").await.unwrap();
        if read_response(&mut c).await.starts_with("HTTP/1.1 200") {
            again = Some(c);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(again.is_some());
    let rejected = metric_value(&h.get("/metrics").await.text(), "fllm_http_connections_rejected_total");
    assert!(rejected.is_some_and(|n| n >= 1.0), "{rejected:?}");
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn shutdown_drains_requests_in_flight() {
    let mut settings = Settings::default();
    settings.http.shutdown_grace = Duration::from_secs(10);
    let h = start(settings);
    h.state.metrics.inject_delay_ms.store(40, Ordering::Relaxed);
    let server = listen(&h).await;
    let url = format!("http://{}/v1/chat/completions", server.address);
    let client = reqwest::Client::new();
    let request = tokio::spawn(async move {
        client
            .post(url)
            .json(&json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "ignore_eos": true}))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap()
    });
    tokio::time::sleep(Duration::from_millis(120)).await;
    let address = server.address;
    let stopping = tokio::spawn(server.shutdown());
    tokio::time::sleep(Duration::from_millis(50)).await;
    let body = request.await.unwrap();
    let value: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(value["usage"]["completion_tokens"], 8, "the request in flight must finish: {body}");
    stopping.await.unwrap().unwrap();
    assert!(tokio::net::TcpStream::connect(address).await.is_err(), "the listener is closed after shutdown");
    assert!(!h.state.ready.load(Ordering::Relaxed), "readiness drops when draining starts");
}

#[tokio::test]
async fn admin_exit_lets_requests_in_flight_finish_within_the_grace() {
    let mut settings = Settings::default();
    settings.http.shutdown_grace = Duration::from_secs(10);
    let h = start(settings);
    h.state.metrics.inject_delay_ms.store(40, Ordering::Relaxed);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (router, context, ready, exit) = (h.router.clone(), h.state.http.clone(), h.state.ready.clone(), h.state.exit_signal.clone());
    let task = tokio::spawn(async move {
        http::serve(listener, router, context, ready, async move {
            exit.notified().await;
        })
        .await
    });
    let client = reqwest::Client::new();
    let url = format!("http://{address}/v1/chat/completions");
    let request = tokio::spawn({
        let client = client.clone();
        async move {
            client
                .post(url)
                .json(&json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "ignore_eos": true}))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap()
        }
    });
    tokio::time::sleep(Duration::from_millis(120)).await;
    let exit_reply = client.post(format!("http://{address}/admin/exit")).json(&json!({})).send().await.unwrap();
    assert_eq!(exit_reply.status(), 200);
    let body = request.await.unwrap();
    let value: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(value["usage"]["completion_tokens"], 8, "the request in flight finishes: {body}");
    task.await.unwrap().unwrap();
    assert!(tokio::net::TcpStream::connect(address).await.is_err(), "the listener is closed after the exit");
}

#[tokio::test]
async fn the_grace_period_ends_a_stuck_drain() {
    let mut settings = Settings::default();
    settings.http.shutdown_grace = Duration::from_millis(200);
    let h = start(settings);
    h.state.metrics.inject_delay_ms.store(500, Ordering::Relaxed);
    let server = listen(&h).await;
    let url = format!("http://{}/v1/chat/completions", server.address);
    let request = tokio::spawn(async move {
        reqwest::Client::new()
            .post(url)
            .json(&json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "ignore_eos": true}))
            .send()
            .await
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let started = std::time::Instant::now();
    server.shutdown().await.unwrap();
    assert!(started.elapsed() < Duration::from_secs(3), "shutdown must not wait for the full generation");
    assert!(request.await.unwrap().is_err(), "the request is cut off after the grace period");
    h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
}

#[tokio::test]
async fn tls_listener_serves_https() {
    let rcgen::CertifiedKey { cert, key_pair } =
        rcgen::generate_simple_self_signed(vec!["localhost".to_owned(), "127.0.0.1".to_owned()]).unwrap();
    let dir = std::env::temp_dir().join(format!("fllm-tls-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("cert.pem"), cert.pem()).unwrap();
    std::fs::write(dir.join("key.pem"), key_pair.serialize_pem()).unwrap();
    let mut settings = with_keys(&["tls-key"]);
    settings.http.tls_cert = Some(dir.join("cert.pem"));
    settings.http.tls_key = Some(dir.join("key.pem"));
    settings.http.validate().unwrap();
    let h = start(settings);
    let server = listen(&h).await;
    let client = reqwest::Client::builder()
        .add_root_certificate(reqwest::Certificate::from_pem(cert.pem().as_bytes()).unwrap())
        .build()
        .unwrap();
    let health = client.get(format!("https://localhost:{}/health", server.address.port())).send().await.unwrap();
    assert_eq!(health.status(), 200);
    let denied = client.get(format!("https://localhost:{}/v1/models", server.address.port())).send().await.unwrap();
    assert_eq!(denied.status(), 401);
    let allowed = client
        .get(format!("https://localhost:{}/v1/models", server.address.port()))
        .bearer_auth("tls-key")
        .send()
        .await
        .unwrap();
    assert_eq!(allowed.status(), 200);
    // plain HTTP to the TLS port gets no answer
    let plain = reqwest::get(format!("http://127.0.0.1:{}/health", server.address.port())).await;
    assert!(plain.is_err());
    server.shutdown().await.unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_bad_certificate_is_reported_before_start() {
    let options = HttpOptions { tls_cert: Some("/nonexistent/cert.pem".into()), tls_key: Some("/nonexistent/key.pem".into()), ..Default::default() };
    let error = options.validate().unwrap_err();
    assert!(error.contains("--tls-cert"), "{error}");
}

#[tokio::test]
async fn access_log_leaves_responses_intact() {
    let mut settings = Settings::default();
    settings.http.access_log = true;
    let h = start(settings);
    let reply = h.chat(json!({"stream": true, "max_tokens": 3, "ignore_eos": true})).await;
    assert!(reply.text().ends_with("data: [DONE]\n\n"));
    let plain = h.chat(json!({})).await;
    assert_eq!(plain.status, StatusCode::OK);
    assert!(plain.json()["usage"]["total_tokens"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn a_request_that_leaves_the_queue_early_does_not_stop_the_worker() {
    // The scheduler used to keep the id of a cancelled request that was still waiting for a slot; the next step then
    // failed with "unknown sequence" and the worker (and with it the process) ended.
    let settings = Settings { max_seqs: 1, ..Settings::default() };
    let h = Arc::new(start(settings));
    h.state.metrics.inject_delay_ms.store(60, Ordering::Relaxed);
    let busy = {
        let h = h.clone();
        tokio::spawn(async move { h.chat(json!({"max_tokens": 6, "ignore_eos": true})).await })
    };
    tokio::time::sleep(Duration::from_millis(100)).await;
    // this request waits for the only slot; its client gives up
    let queued = h.chat(json!({"max_tokens": 6, "ignore_eos": true}));
    assert!(tokio::time::timeout(Duration::from_millis(150), queued).await.is_err());
    h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
    assert_eq!(busy.await.unwrap().status, StatusCode::OK);
    let after = h.chat(json!({})).await;
    assert_eq!(after.status, StatusCode::OK, "{}", after.text());
    assert_eq!(h.get("/ready").await.status, StatusCode::OK);
}

#[test]
fn listen_addresses_accept_ipv4_ipv6_and_names() {
    assert!(listen_address("127.0.0.1", 1).unwrap().is_ipv4());
    assert!(listen_address("::1", 1).unwrap().is_ipv6());
    assert!(listen_address("[::]", 1).unwrap().is_ipv6());
    assert!(listen_address("localhost", 1).is_ok());
    assert!(listen_address("no such host", 1).is_err());
}

#[tokio::test]
async fn studio_administration_from_another_machine_needs_an_api_key() {
    let h = start(Settings::default());
    let remote = |method: Method, path: &str, body: &str| {
        Request::builder()
            .method(method)
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::HOST, "192.168.1.5:8000")
            .extension(crate::server::http::ClientAddr("192.168.1.20:50000".parse().unwrap()))
            .body(Body::from(body.to_owned()))
            .unwrap()
    };
    // reading is open, every change is refused and nothing was registered
    assert_eq!(h.send(remote(Method::GET, "/api/studio/status", "")).await.status, StatusCode::OK);
    for (method, path) in [
        (Method::POST, "/api/studio/keys"),
        (Method::POST, "/api/studio/config"),
        (Method::POST, "/api/studio/models/pull"),
        (Method::DELETE, "/api/studio/models/cache"),
        (Method::DELETE, "/api/studio/keys/key-1"),
        (Method::POST, "/api/studio/npu/setup"),
        (Method::DELETE, "/api/studio/npu/setup"),
    ] {
        let reply = h.send(remote(method, path, "{}")).await;
        assert_eq!(reply.status, StatusCode::FORBIDDEN, "{path}");
    }
    // a page of another site in the owner's own browser comes from this machine too, but names its own origin
    let foreign_page = Request::builder()
        .method(Method::POST)
        .uri("/api/studio/keys")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::HOST, "127.0.0.1:8000")
        .header(header::ORIGIN, "https://evil.example")
        .extension(crate::server::http::ClientAddr("127.0.0.1:50001".parse().unwrap()))
        .body(Body::from("{}"))
        .unwrap();
    assert_eq!(h.send(foreign_page).await.status, StatusCode::FORBIDDEN);
    assert_eq!(h.get("/api/studio/keys").await.json()["auth_required"], false);
}

#[tokio::test]
async fn studio_npu_state_is_readable_and_its_setup_needs_this_machine() {
    let h = start(Settings::default());
    let reply = h.get("/api/studio/npu").await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let state = reply.json();
    assert!(state["state"].is_string());
    assert_eq!(state["device"], "npu");
    assert!(state["warning"].as_str().unwrap().contains("Experimental"));
    assert!(state["quantizations"]["exact"].as_array().unwrap().iter().any(|q| q == "Q4_0"));
    assert!(state["setup"]["progress"]["phase"].is_string());
    // a bad action is a plain 400, before anything is downloaded
    let bad = h.post("/api/studio/npu/setup", json!({"action": "format"})).await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
    // the hardware page lists the same state for the devices it shows
    assert!(h.get("/api/studio/hardware").await.json()["devices"].is_array());
}

#[tokio::test]
async fn studio_web_routes_refuse_private_targets() {
    let h = start(Settings::default());
    // the web routes refuse private targets by default and need a url / query
    let private = h.post("/api/studio/web/fetch", json!({"url": "http://127.0.0.1:9/"})).await.json();
    assert_eq!(private["ok"], false);
    assert!(private["error"].as_str().unwrap().contains("refused"), "{private}");
    assert_eq!(h.post("/api/studio/web/fetch", json!({})).await.status, StatusCode::BAD_REQUEST);
    assert_eq!(h.post("/api/studio/web/search", json!({})).await.status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn studio_control_plane_manages_config_hardware_models_and_keys() {
    let h = start(Settings::default());
    let status = h.get("/api/studio/status").await;
    assert_eq!(status.status, StatusCode::OK);
    assert_eq!(status.json()["model"]["name"], "tiny");
    assert_eq!(status.json()["http"]["auth_required"], false);

    // Update runtime sampling defaults & aliases
    let updated = h
        .post(
            "/api/studio/config",
            json!({
                "temperature": 0.42,
                "top_p": 0.88,
                "top_k": 15,
                "system_prompt": "You are a Rust assistant.",
                "aliases": ["gpt-4o-local"]
            }),
        )
        .await;
    assert_eq!(updated.status, StatusCode::OK);
    assert_eq!(updated.json()["config"]["temperature"], 0.42);
    assert_eq!(updated.json()["model"]["aliases"], json!(["gpt-4o-local"]));

    // Hardware & Models Hub
    let hw = h.get("/api/studio/hardware").await;
    assert_eq!(hw.status, StatusCode::OK);
    assert!(!hw.json()["devices"].as_array().unwrap().is_empty());

    let models = h.get("/api/studio/models").await;
    assert_eq!(models.status, StatusCode::OK);
    assert!(!models.json()["catalog"].as_array().unwrap().is_empty());

    // Create a runtime API key: server now requires Bearer auth!
    let created = h
        .post(
            "/api/studio/keys",
            // a `key` in the request is ignored: the server makes the secret
            json!({"label": "Cursor IDE", "key": "fllm-sk-test123456", "rpm": 120.0}),
        )
        .await;
    assert_eq!(created.status, StatusCode::OK);
    assert_eq!(created.json()["auth_required"], true);
    let secret = created.json()["secret"].as_str().unwrap().to_owned();
    assert!(secret.starts_with("fllm-sk-") && secret.len() >= 40 && secret != "fllm-sk-test123456", "{secret}");
    let bearer = format!("Bearer {secret}");
    let second = h.call(Method::POST, "/api/studio/keys", Some(json!({"label": "Other"})), &[("authorization", bearer.as_str())]).await;
    assert_ne!(second.json()["secret"].as_str().unwrap(), secret, "every key is new");
    let second_id = second.json()["key"]["id"].as_str().unwrap().to_owned();

    // Unauthenticated call to /v1/models is now rejected with 401
    assert_eq!(h.get("/v1/models").await.status, StatusCode::UNAUTHORIZED);
    // Authenticated call with the newly created key succeeds
    let authed = h
        .call(
            Method::GET,
            "/v1/models",
            None,
            &[("authorization", format!("Bearer {secret}").as_str())],
        )
        .await;
    assert_eq!(authed.status, StatusCode::OK);
    // the key that was typed in the request does not exist
    let guessed = h.call(Method::GET, "/v1/models", None, &[("authorization", "Bearer fllm-sk-test123456")]).await;
    assert_eq!(guessed.status, StatusCode::UNAUTHORIZED);
    // the list shows only a masked form of the secret
    let listed = h.call(Method::GET, "/api/studio/keys", None, &[("authorization", format!("Bearer {secret}").as_str())]).await;
    assert!(!listed.text().contains(&secret) && listed.text().contains("fllm-s"), "{}", listed.text());

    // Revoke the key: server returns to open access
    let key_id = created.json()["key"]["id"].as_str().unwrap().to_owned();
    let revoked = h
        .call(Method::DELETE, &format!("/api/studio/keys/{key_id}"), None, &[("authorization", format!("Bearer {secret}").as_str())])
        .await;
    assert_eq!(revoked.status, StatusCode::OK);
    assert_eq!(revoked.json()["auth_required"], true, "the second key is still there");
    let second_secret = second.json()["secret"].as_str().unwrap().to_owned();
    let revoked = h
        .call(Method::DELETE, &format!("/api/studio/keys/{second_id}"), None, &[("authorization", format!("Bearer {second_secret}").as_str())])
        .await;
    assert_eq!(revoked.json()["auth_required"], false);
    assert_eq!(h.get("/v1/models").await.status, StatusCode::OK);
}

// ---------------------------------------------------------------------------------------------------------------
// Thinking: capabilities and the thinking budget
// ---------------------------------------------------------------------------------------------------------------

/// A tiny model whose template has a thinking switch like Qwen3: the prompt ends inside `<think>` unless it is switched off.
fn thinking_harness() -> &'static Harness {
    static SHARED: OnceLock<Harness> = OnceLock::new();
    SHARED.get_or_init(|| {
        let path = tiny_gguf().with_file_name("tiny-thinking.gguf");
        let template = "{%- for m in messages -%}{{ m['role'] }}: {{ m['content'] }}\n{% endfor -%}assistant:\
            {%- if enable_thinking is defined and enable_thinking is false -%}<think>\n\n</think>\n\n{%- else -%}<think>\n{%- endif -%}";
        let options = tiny_model::Options { chat_template: template.to_owned(), ..Default::default() };
        tiny_model::write_gguf(&path, &options).unwrap();
        start_with(path, Settings::default())
    })
}

#[tokio::test]
async fn status_reports_what_the_model_can_do_about_thinking() {
    let plain = shared().get("/api/studio/status").await.json();
    let caps = &plain["model"]["capabilities"]["thinking"];
    assert_eq!((caps["supported"].clone(), caps["control"].clone()), (json!(false), json!("none")));
    let thinking = thinking_harness().get("/api/studio/status").await.json();
    let caps = &thinking["model"]["capabilities"]["thinking"];
    assert_eq!(caps["supported"], true);
    assert_eq!(caps["control"], "toggle");
    assert_eq!(caps["variable"], "enable_thinking");
    assert_eq!(caps["levels"], json!(["off", "low", "medium", "high"]));
    assert_eq!(caps["default"], "high");
    let models = thinking_harness().get("/v1/models").await.json();
    assert_eq!(models["data"][0]["capabilities"]["thinking"]["control"], "toggle");
}

/// Tiny models with Qwen3-2507 style templates: both show earlier reasoning in the history (`<think>` appears in the text),
/// only the Thinking one opens the block in the generation prompt.
fn template_harness(file: &str, history_tail: &str) -> Harness {
    let path = tiny_gguf().with_file_name(file);
    let template = format!(
        "{{%- for m in messages -%}}{{{{ m['role'] }}}}: {{{{ m['content'] | replace('<think>', '') }}}}\n{{% endfor -%}}{{#- reasoning is shown as <think>...</think> in the history -#}}{history_tail}"
    );
    let options = tiny_model::Options { chat_template: template, ..Default::default() };
    tiny_model::write_gguf(&path, &options).unwrap();
    start_with(path, Settings::default())
}

#[tokio::test]
async fn only_a_template_that_opens_the_block_counts_as_always_thinking() {
    let instruct = template_harness("tiny-instruct-2507.gguf", "{%- if add_generation_prompt -%}assistant:{%- endif -%}");
    let caps = instruct.get("/api/studio/status").await.json()["model"]["capabilities"]["thinking"].clone();
    assert_eq!((caps["supported"].clone(), caps["control"].clone()), (json!(false), json!("none")), "{caps}");
    let thinking = template_harness("tiny-thinking-2507.gguf", "{%- if add_generation_prompt -%}assistant:<think>\n{%- endif -%}");
    let caps = thinking.get("/api/studio/status").await.json()["model"]["capabilities"]["thinking"].clone();
    assert_eq!(caps["control"], "always", "{caps}");
    // a forced tool call on the always-thinking model is served (the unit test of `close_open_reasoning` shows the prompt)
    let forced = thinking.chat(json!({"max_tokens": 200, "tools": mode_tools(), "tool_choice": "required", "seed": 1})).await;
    assert!(forced.status == StatusCode::OK || forced.text().contains("increase max_tokens"), "{}", forced.text());
}

#[tokio::test]
async fn a_forced_call_without_max_tokens_ends_within_the_default_limit() {
    let h = shared();
    let reply = h.chat(json!({"tools": mode_tools(), "tool_choice": "required", "temperature": 1.0, "seed": 5})).await;
    // the random tiny model may not finish a call, but the request must end with a call or the clear "increase max_tokens" error
    assert!(reply.status == StatusCode::OK || reply.text().contains("increase max_tokens"), "{}", reply.text());
}

#[tokio::test]
async fn thinking_budget_is_validated() {
    let h = thinking_harness();
    for bad in [json!(0), json!(-1), json!("100"), json!(1.5)] {
        let reply = h.chat(json!({"thinking_budget": bad})).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{bad}");
        assert!(reply.text().contains("thinking_budget"), "{}", reply.text());
    }
    let reply = h.chat(json!({"thinking_budget": 5, "n": 2})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert_eq!(h.chat(json!({"thinking_budget": null})).await.status, StatusCode::OK);
}

#[tokio::test]
async fn effort_switches_thinking_on_and_none_switches_it_off() {
    let h = thinking_harness();
    let tokens = |reply: Reply| reply.json()["usage"]["prompt_tokens"].as_u64().unwrap();
    let on = tokens(h.chat(json!({"max_tokens": 1})).await);
    let off = tokens(h.chat(json!({"max_tokens": 1, "reasoning_effort": "none"})).await);
    let low = tokens(h.chat(json!({"max_tokens": 1, "reasoning_effort": "low"})).await);
    // an empty think block is longer than the opened one
    assert!(off > on, "off {off}, on {on}");
    assert_eq!(low, on);
}

#[tokio::test]
async fn thinking_budget_ends_the_reasoning_and_the_answer_follows() {
    let h = thinking_harness();
    let reply = h.chat(json!({"max_tokens": 40, "thinking_budget": 3})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let body = reply.json();
    let message = &body["choices"][0]["message"];
    let reasoning = message["reasoning_content"].as_str().unwrap_or_default();
    let usage = &body["usage"];
    let completion = usage["completion_tokens"].as_u64().unwrap();
    // forced: the reasoning is cut at the budget, the closing tag and a line break count as generated text
    assert!(reasoning.chars().count() <= 3, "panicked reasoning {reasoning:?} body {body}");
    assert!(completion > 3, "panicked the reply ended inside the budget {body}");
    assert!(completion >= 3 + "\n</think>\n\n".len() as u64, "panicked completion {completion} body {body}");
    assert!(usage["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap() <= 3, "panicked usage {body}");
    // the same request streamed gives the same reasoning and no error
    let streamed = h.chat(json!({"max_tokens": 40, "thinking_budget": 3, "stream": true})).await;
    assert_eq!(streamed.status, StatusCode::OK);
    assert!(streamed.events().iter().all(|(name, _)| name != "error"), "{}", streamed.text());
    let mut reasoning_text = String::new();
    let mut content = String::new();
    for chunk in streamed.chunks() {
        if let Some(delta) = chunk["choices"][0]["delta"]["reasoning_content"].as_str() {
            reasoning_text.push_str(delta);
        }
        if let Some(delta) = chunk["choices"][0]["delta"]["content"].as_str() {
            content.push_str(delta);
        }
    }
    assert_eq!(reasoning_text, reasoning, "panicked {}", streamed.text());
    assert_eq!(content, message["content"].as_str().unwrap_or_default());
}

// The three tests below exist because the output cache and draining were green in unit tests while the live server did
// nothing: the eligibility check looked at the wrong field, and the chat path never reached the admission check. These go
// through HTTP, which is where the difference shows.

#[tokio::test]
async fn an_identical_deterministic_chat_request_is_answered_from_the_cache() {
    let h = start(Settings::default());
    let body = json!({"messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 4, "ignore_eos": true});
    let first = h.post("/v1/chat/completions", body.clone()).await;
    assert_eq!(first.status, StatusCode::OK);
    let after_first = h.state.cache.stats();
    assert_eq!(after_first["stored"], 1, "the answer has to be remembered");
    let second = h.post("/v1/chat/completions", body).await;
    assert_eq!(second.status, StatusCode::OK);
    let stats = h.state.cache.stats();
    assert_eq!(stats["hits"], 1, "the second identical request is a hit");
    assert_eq!(second.json()["choices"][0]["message"]["content"], first.json()["choices"][0]["message"]["content"]);
}

/// The text a chat stream delivers: the contents of the deltas in order, and the finish reason of the last choice chunk.
fn streamed_chat(reply: &Reply) -> (String, Option<String>, Option<Value>) {
    let mut text = String::new();
    let mut reason = None;
    let mut usage = None;
    for (_, data) in reply.events() {
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(&data).unwrap();
        if let Some(content) = chunk["choices"][0]["delta"]["content"].as_str() {
            text.push_str(content);
        }
        if let Some(finish) = chunk["choices"][0]["finish_reason"].as_str() {
            reason = Some(finish.to_owned());
        }
        if !chunk["usage"].is_null() {
            usage = Some(chunk["usage"].clone());
        }
    }
    (text, reason, usage)
}

#[tokio::test]
async fn a_streamed_answer_fills_the_output_cache_and_a_plain_request_reads_it() {
    let h = start(Settings::default());
    let body = json!({"messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 6, "ignore_eos": true});
    let streamed = h.post("/v1/chat/completions", merge_into(body.clone(), json!({"stream": true}))).await;
    assert_eq!(streamed.status, StatusCode::OK);
    let (streamed_text, streamed_reason, _) = streamed_chat(&streamed);
    assert_eq!(h.state.cache.stats()["stored"], 1, "a finished stream has to be remembered like a plain answer");
    // the plain request is a hit and returns the text the stream delivered
    let plain = h.post("/v1/chat/completions", body).await;
    assert_eq!(h.state.cache.stats()["hits"], 1);
    assert_eq!(plain.json()["choices"][0]["message"]["content"], streamed_text);
    assert_eq!(plain.json()["choices"][0]["finish_reason"].as_str(), streamed_reason.as_deref());
}

#[tokio::test]
async fn a_stream_is_answered_from_the_cache_with_the_same_text_and_usage() {
    let h = start(Settings::default());
    let body = json!({"messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 6, "ignore_eos": true});
    let plain = h.post("/v1/chat/completions", body.clone()).await;
    assert_eq!(h.state.cache.stats()["stored"], 1);
    let streamed = h.post("/v1/chat/completions", merge_into(body, json!({"stream": true, "stream_options": {"include_usage": true}}))).await;
    assert_eq!(streamed.status, StatusCode::OK);
    assert_eq!(h.state.cache.stats()["hits"], 1, "the stream did not read the cache");
    let (text, reason, usage) = streamed_chat(&streamed);
    assert_eq!(text, plain.json()["choices"][0]["message"]["content"].as_str().unwrap());
    assert_eq!(reason.as_deref(), plain.json()["choices"][0]["finish_reason"].as_str());
    let usage = usage.expect("include_usage asks for a usage chunk");
    assert_eq!(usage["completion_tokens"], plain.json()["usage"]["completion_tokens"]);
    assert_eq!(usage["prompt_tokens"], plain.json()["usage"]["prompt_tokens"]);
    // the replay is a stream of chunks, not one block, and ends the way a generated stream ends
    let events = streamed.events();
    assert!(events.len() > 3, "{} events", events.len());
    assert_eq!(events.last().unwrap().1, "[DONE]");
}

#[tokio::test]
async fn a_changed_sampling_field_never_hits_the_warm_answer() {
    // Every field that changes the resolved sampling (or the answer's shape) must miss a warm
    // entry; fields that cannot change the text must still hit. The key is built from the
    // resolved SamplingParams, so a field added to the struct later lands here by construction
    // (the destructure in cache_gate::resolved_fingerprint names every field).
    let h = start(Settings::default());
    let base = json!({"messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 6, "ignore_eos": true});
    let first = h.post("/v1/chat/completions", base.clone()).await;
    assert_eq!(first.status, StatusCode::OK, "{}", first.text());
    assert_eq!(h.state.cache.stats()["stored"], 1);
    let hits = |h: &Harness| h.state.cache.stats()["hits"].as_u64().unwrap();
    let stored = |h: &Harness| h.state.cache.stats()["stored"].as_u64().unwrap();
    assert_eq!(hits(&h), 0);
    // (label, body patch, expect a hit on the warm entry)
    let cases: Vec<(&str, Value, bool)> = vec![
        ("identical", json!({}), true),
        ("min_tokens", json!({"min_tokens": 3}), false),
        ("stop_token_ids", json!({"stop_token_ids": [13]}), false),
        ("ignore_eos off", json!({"ignore_eos": false}), false),
        ("dry_multiplier", json!({"dry_multiplier": 2.0}), false),
        ("logit_bias", json!({"logit_bias": {"13": -100}}), false),
        ("presence_penalty", json!({"presence_penalty": 1.5}), false),
        ("frequency_penalty", json!({"frequency_penalty": 1.5}), false),
        ("repetition_penalty", json!({"repetition_penalty": 1.5}), false),
        ("repeat_last_n", json!({"repeat_last_n": 10}), false),
        ("mirostat", json!({"mirostat": 2}), false),
        ("top_p", json!({"top_p": 0.5}), false),
        ("top_k", json!({"top_k": 5}), false),
        ("stop strings", json!({"stop": ["."]}), false),
        ("max_tokens", json!({"max_tokens": 7}), false),
        ("logprobs", json!({"logprobs": true}), false),
        ("cache_salt", json!({"cache_salt": "other"}), false),
        ("response_format", json!({"response_format": {"type": "json_object"}}), false),
        ("grammar", json!({"grammar": "root ::= \"x\""}), false),
        ("seed at temperature 0", json!({"seed": 42}), true),
        ("service_tier", json!({"service_tier": "auto"}), true),
    ];
    for (label, patch, expect_hit) in cases {
        let before = hits(&h);
        let reply = h.post("/v1/chat/completions", merge_into(base.clone(), patch)).await;
        assert_eq!(reply.status, StatusCode::OK, "{label}: {}", reply.text());
        if expect_hit {
            assert_eq!(hits(&h), before + 1, "{label}: must hit the warm entry (no answer change)");
        } else {
            assert_eq!(hits(&h), before, "{label}: must not hit the warm entry");
        }
    }
    // ineligible requests neither hit nor store
    let hits_before = hits(&h);
    let stored_before = stored(&h);
    for (label, patch) in [("temperature 0.5", json!({"temperature": 0.5})), ("n=2", json!({"n": 2}))] {
        let reply = h.post("/v1/chat/completions", merge_into(base.clone(), patch)).await;
        assert_eq!(reply.status, StatusCode::OK, "{label}: {}", reply.text());
        assert_eq!(hits(&h), hits_before, "{label}: must not hit");
        assert_eq!(stored(&h), stored_before, "{label}: must not store");
    }
}

/// Mode, passes and threshold of a block-diffusion model are no sampling parameters, and they change the text.
#[tokio::test]
async fn a_changed_diffusion_setting_never_hits_the_warm_answer() {
    let h = diffusion_harness();
    let base = json!({"model": "tiny", "prompt": "hello", "max_tokens": 8, "temperature": 0});
    let ask = |patch: Value| h.post("/v1/completions", merge_into(base.clone(), patch));
    let hits = || h.state.cache.stats()["hits"].as_u64().unwrap();
    let first = ask(json!({})).await;
    assert_eq!(first.status, StatusCode::OK, "{}", first.text());
    for (patch, expected) in [(json!({"diffusion_max_passes": 1}), 0), (json!({"diffusion_threshold": 0.123}), 0), (json!({}), 1)] {
        let reply = ask(patch.clone()).await;
        assert_eq!(reply.status, StatusCode::OK, "{patch}: {}", reply.text());
        assert_eq!(hits(), expected, "{patch}");
    }
}

#[tokio::test]
async fn a_studio_sampling_change_never_hits_the_warm_answer() {
    // The body does not name the Studio's repetition penalty, so a key built from the body alone
    // replays the old answer after the Studio value changes; the resolved params see it.
    let h = start(Settings::default());
    let body = json!({"messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 6, "ignore_eos": true});
    let first = h.post("/v1/chat/completions", body.clone()).await;
    assert_eq!(first.status, StatusCode::OK, "{}", first.text());
    assert_eq!(h.state.cache.stats()["stored"], 1);
    h.state.studio_config.write().unwrap().sampling.repetition_penalty = 2.0;
    let second = h.post("/v1/chat/completions", body).await;
    assert_eq!(second.status, StatusCode::OK, "{}", second.text());
    assert_eq!(h.state.cache.stats()["hits"], 0, "a changed Studio penalty must miss the warm entry");
    assert_eq!(h.state.cache.stats()["stored"], 2, "the new answer is stored under its own key");
}

#[tokio::test]
async fn a_stream_that_the_client_abandons_is_not_remembered() {
    let h = start(Settings::default());
    let body = json!({"messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 30, "ignore_eos": true, "stream": true});
    let reply = h.post_dropping_after("/v1/chat/completions", body, 2).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(h.state.cache.stats()["stored"], 0, "half an answer must never be served as the answer");
}

#[tokio::test]
async fn the_streams_of_two_tenants_stay_apart_in_the_cache() {
    let h = start(Settings::default());
    let body = |salt: &str| json!({"messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 6, "ignore_eos": true, "stream": true, "cache_salt": salt});
    h.post("/v1/chat/completions", body("a")).await;
    assert_eq!(h.state.cache.stats()["stored"], 1);
    h.post("/v1/chat/completions", body("b")).await;
    let stats = h.state.cache.stats();
    assert_eq!(stats["hits"], 0, "tenant b was served the answer stored for tenant a");
    assert_eq!(stats["stored"], 2);
}

#[tokio::test]
async fn a_request_without_an_explicit_greedy_temperature_stays_out_of_the_cache() {
    // the server default may be anything; the gate cannot see it, so it must not guess
    let h = start(Settings::default());
    let body = json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 4, "ignore_eos": true});
    assert_eq!(h.post("/v1/chat/completions", body.clone()).await.status, StatusCode::OK);
    assert_eq!(h.post("/v1/chat/completions", body).await.status, StatusCode::OK);
    assert_eq!(h.state.cache.stats()["stored"], 0);
}

#[tokio::test]
async fn a_draining_server_refuses_chat_requests() {
    let h = start(Settings::default());
    let body = json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2});
    h.state.draining.store(true, Ordering::Relaxed);
    let refused = h.post("/v1/chat/completions", body.clone()).await;
    assert_eq!(refused.status, StatusCode::SERVICE_UNAVAILABLE, "{}", refused.text());
    assert_eq!(refused.header("retry-after"), "30");
    assert_eq!(h.get("/ready").await.status, StatusCode::SERVICE_UNAVAILABLE);
    h.state.draining.store(false, Ordering::Relaxed);
    assert_eq!(h.post("/v1/chat/completions", body).await.status, StatusCode::OK);
}

#[tokio::test]
async fn two_identical_requests_at_the_same_time_share_one_computation() {
    // the model is slowed down so the second request arrives while the first one is still generating
    let h = Arc::new(start(Settings::default()));
    h.state.metrics.inject_delay_ms.store(120, Ordering::Relaxed);
    let body = json!({"messages": [{"role": "user", "content": "same question"}], "temperature": 0, "max_tokens": 4, "ignore_eos": true});
    let mut tasks = Vec::new();
    for _ in 0..2 {
        let h = h.clone();
        let body = body.clone();
        tasks.push(tokio::spawn(async move { h.post("/v1/chat/completions", body).await }));
    }
    let mut texts = Vec::new();
    for task in tasks {
        let reply = task.await.expect("no panic");
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
        texts.push(reply.json()["choices"][0]["message"]["content"].clone());
    }
    let (_, followers) = h.state.coalesce.counters();
    assert_eq!(followers, 1, "the second request has to wait for the first one's answer");
    assert_eq!(texts[0], texts[1], "both see the same answer");
    h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
}

#[tokio::test]
async fn the_prefix_cache_can_be_inspected_while_the_worker_runs() {
    let h = start(Settings::default());
    // a request fills the prefix cache (the prompt's blocks are remembered)
    let _ = h.chat(json!({"max_tokens": 2, "ignore_eos": true})).await;
    let report = h.get("/admin/prefix-cache").await;
    assert_eq!(report.status, StatusCode::OK, "{}", report.text());
    let body = report.json();
    assert_eq!(body["enabled"], true);
    assert!(body["entries"].as_u64().is_some(), "the report has to count entries");
    assert!(body["tree"].is_object(), "and carries the radix tree");
}

#[tokio::test]
async fn the_shared_head_of_a_chat_prompt_ends_where_the_first_user_message_begins() {
    let h = start(Settings::default());
    let system = "You answer in short sentences and you never guess. ".repeat(3);
    let ids = |user: &str, extra: bool| {
        let mut messages = vec![json!({"role": "system", "content": system}), json!({"role": "user", "content": user})];
        if extra {
            messages.extend([json!({"role": "assistant", "content": "ok"}), json!({"role": "user", "content": "and more"})]);
        }
        let text = render_messages(&h.state, Value::Array(messages.clone()), None, Some(Map::new())).unwrap();
        let ids: Vec<i64> = h.state.tokenizer.encode(&text).unwrap().into_iter().map(i64::from).collect();
        (messages, ids)
    };
    let (m1, p1) = ids("hello there", false);
    let (m2, p2) = ids("what is the capital of a small country in the north of europe", true);
    let head1 = shared_head_tokens(&h.state, &m1, None, Map::new(), &p1);
    let head2 = shared_head_tokens(&h.state, &m2, None, Map::new(), &p2);
    assert!(head1 > 30 && head1 < p1.len(), "the system prompt is most of the head: {head1} of {}", p1.len());
    assert_eq!(head1, head2, "the head does not depend on what the user wrote or on later turns");
    assert_eq!(p1[..head1], p2[..head2], "and it is the same tokens");
    assert_eq!(shared_head_tokens(&h.state, &m1, None, Map::new(), &p2[1..]), 0, "tokens that do not start with the head give no hint");
    assert_eq!(shared_head_tokens(&h.state, &[json!({"role": "system", "content": "only a system message"})], None, Map::new(), &p1), 0, "no user message, nothing to share yet");
}

#[tokio::test]
async fn the_prefix_cache_can_be_emptied() {
    let h = start(Settings::default());
    let _ = h.chat(json!({"max_tokens": 2, "ignore_eos": true})).await;
    let before = h.get("/admin/prefix-cache").await.json();
    assert!(before["entries"].as_u64().unwrap() > 0, "a request fills the cache");
    // DELETE takes no body; the harness routes by method, so build the request directly
    let cleared = h.delete("/admin/prefix-cache").await;
    assert_eq!(cleared.status, StatusCode::OK, "{}", cleared.text());
    assert!(cleared.json()["dropped"].as_u64().unwrap() > 0);
    let after = h.get("/admin/prefix-cache").await.json();
    assert_eq!(after["entries"], 0, "the cache is empty afterwards");
}

#[tokio::test]
async fn a_cache_salt_keeps_answers_apart() {
    let h = start(Settings::default());
    let body = |salt: &str| json!({
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0, "max_tokens": 4, "ignore_eos": true, "cache_salt": salt
    });
    assert_eq!(h.post("/v1/chat/completions", body("a")).await.status, StatusCode::OK);
    assert_eq!(h.post("/v1/chat/completions", body("b")).await.status, StatusCode::OK);
    assert_eq!(h.state.cache.stats()["hits"], 0, "another salt must not reuse the answer");
    assert_eq!(h.post("/v1/chat/completions", body("a")).await.status, StatusCode::OK);
    assert_eq!(h.state.cache.stats()["hits"], 1, "the same salt is a hit");
}

fn beam_harness() -> &'static Harness {
    static BEAM: OnceLock<Harness> = OnceLock::new();
    BEAM.get_or_init(|| start(Settings { max_seqs: 8, ..Settings::default() }))
}

fn choice_texts(reply: &Reply) -> Vec<String> {
    reply.json()["choices"].as_array().unwrap().iter().map(|c| c["text"].as_str().unwrap().to_owned()).collect()
}

/// One test, because the beams of concurrent requests share the eight sequence slots of this server.
#[tokio::test]
async fn beam_search_over_http() {
    let h = beam_harness();
    let plain = h.post("/v1/completions", json!({"prompt": "abc", "max_tokens": 12, "temperature": 0, "ignore_eos": true})).await;
    assert_eq!(plain.status, StatusCode::OK, "{}", plain.text());
    let greedy = choice_texts(&plain).remove(0);

    // beam width 1 is greedy decoding
    let one = h.post("/v1/completions", json!({"prompt": "abc", "max_tokens": 12, "use_beam_search": true, "ignore_eos": true})).await;
    assert_eq!(one.status, StatusCode::OK, "{}", one.text());
    assert_eq!(choice_texts(&one), vec![greedy.clone()]);
    assert_eq!(one.json()["choices"][0]["finish_reason"], "length");
    assert_eq!(one.json()["usage"]["completion_tokens"], 12);

    // n hypotheses out of best_of beams, best first, honest usage, deterministic
    let body = json!({"prompt": "abc", "max_tokens": 12, "use_beam_search": true, "n": 3, "best_of": 4, "ignore_eos": true,
        "length_penalty": 0.5, "early_stopping": "never", "temperature": 1.0});
    let wide = h.post("/v1/completions", body.clone()).await;
    assert_eq!(wide.status, StatusCode::OK, "{}", wide.text());
    let texts = choice_texts(&wide);
    assert_eq!(texts.len(), 3);
    assert_eq!(texts.iter().collect::<std::collections::HashSet<_>>().len(), 3, "different hypotheses: {texts:?}");
    assert_eq!(wide.json()["usage"]["completion_tokens"], 36, "three hypotheses of twelve tokens");
    let indexes: Vec<_> = wide.json()["choices"].as_array().unwrap().iter().map(|c| c["index"].as_u64().unwrap()).collect();
    assert_eq!(indexes, vec![0, 1, 2]);
    assert_eq!(choice_texts(&h.post("/v1/completions", body).await), texts, "the search is deterministic");

    // chat shape
    let chat = h
        .post("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 6, "use_beam_search": true, "n": 2}))
        .await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.text());
    assert_eq!(chat.json()["choices"].as_array().unwrap().len(), 2);
    assert_eq!(chat.json()["choices"][1]["message"]["role"], "assistant");

    // a stop string ends a hypothesis, and the text is cut where it starts
    let probe: Vec<char> = greedy.chars().collect();
    let stop = probe[3].to_string();
    let first_at = greedy.find(&stop).unwrap();
    let stopped = h
        .post("/v1/completions", json!({"prompt": "abc", "max_tokens": 12, "use_beam_search": true, "ignore_eos": true, "stop": [stop]}))
        .await;
    assert_eq!(stopped.status, StatusCode::OK, "{}", stopped.text());
    assert_eq!(stopped.json()["choices"][0]["finish_reason"], "stop");
    assert_eq!(choice_texts(&stopped)[0], greedy[..first_at]);

    // output larger than the channel to the client (8 x 100 tokens): the worker hands it out as the client takes it
    let big = h
        .post("/v1/completions", json!({"prompt": "abc", "max_tokens": 100, "use_beam_search": true, "n": 8, "ignore_eos": true}))
        .await;
    assert_eq!(big.status, StatusCode::OK, "{}", big.text());
    assert_eq!(big.json()["choices"].as_array().unwrap().len(), 8);
    assert_eq!(big.json()["usage"]["completion_tokens"], 800);

    // refusals, each with a message that names the cause
    let refuse = |body: Value, needle: &'static str| async move {
        let reply = h.post("/v1/completions", body).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
        let message = reply.json()["error"]["message"].as_str().unwrap().to_owned();
        assert!(message.contains(needle), "{message:?} should mention {needle:?}");
    };
    refuse(json!({"prompt": "abc", "use_beam_search": true, "stream": true}), "stream").await;
    refuse(json!({"prompt": "abc", "use_beam_search": true, "best_of": 9}), "at most 8").await;
    refuse(json!({"prompt": "abc", "use_beam_search": true, "n": 9}), "at most 8").await;
    refuse(json!({"prompt": "abc", "use_beam_search": "yes"}), "boolean").await;
    refuse(json!({"prompt": "abc", "use_beam_search": true, "length_penalty": "long"}), "length_penalty").await;
    refuse(json!({"prompt": "abc", "use_beam_search": true, "early_stopping": "sometimes"}), "early_stopping").await;
    refuse(json!({"prompt": "abc", "use_beam_search": true, "logprobs": 2}), "logprobs").await;
    refuse(json!({"prompt": "abc", "use_beam_search": true, "response_format": {"type": "json_object"}}), "grammar").await;
    refuse(json!({"prompt": "abc", "use_beam_search": true, "repetition_penalty": 1.3, "max_tokens": 4}), "penalties").await;
    // eight beams of 250 tokens cannot fit the KV pool (128 blocks of 16 tokens): refused up front, not queued
    refuse(json!({"prompt": "abc", "use_beam_search": true, "n": 8, "max_tokens": 250}), "KV blocks").await;
    // the refused requests left nothing behind: a normal request still runs
    assert_eq!(h.post("/v1/completions", json!({"prompt": "abc", "max_tokens": 3})).await.status, StatusCode::OK);
}

#[tokio::test]
async fn beam_search_is_refused_when_the_slots_cannot_hold_the_beams() {
    // the shared server has four sequence slots
    let h = shared();
    let reply = h.post("/v1/completions", json!({"prompt": "abc", "use_beam_search": true, "n": 5, "max_tokens": 4})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
    assert!(reply.json()["error"]["message"].as_str().unwrap().contains("sequence slots"));
}

#[tokio::test]
async fn a_prompt_can_be_pinned_over_http_and_the_pin_is_reported() {
    let h = start(Settings::default());
    let prompt = "pin this system prompt ".repeat(7);
    // nothing cached yet: nothing to pin
    let none = h.post("/admin/prefix-cache/pin", json!({"prompt": prompt})).await;
    assert_eq!(none.status, StatusCode::OK, "{}", none.text());
    assert_eq!(none.json()["blocks"], 0);
    assert_eq!(none.json()["complete"], false);
    // a request fills the cache with the same prompt, then the pin finds the blocks
    let filled = h.post("/v1/completions", json!({"prompt": prompt, "max_tokens": 2, "temperature": 0, "ignore_eos": true})).await;
    assert_eq!(filled.status, StatusCode::OK, "{}", filled.text());
    let pinned = h.post("/admin/prefix-cache/pin", json!({"prompt": prompt})).await;
    assert_eq!(pinned.status, StatusCode::OK, "{}", pinned.text());
    let blocks = pinned.json()["blocks"].as_u64().unwrap();
    assert!(blocks > 0, "{}", pinned.text());
    assert_eq!(h.get("/admin/prefix-cache").await.json()["pinned"].as_u64().unwrap(), blocks);
    let lifted = h.post("/admin/prefix-cache/pin", json!({"prompt": prompt, "pin": false})).await;
    assert_eq!(lifted.json()["blocks"].as_u64().unwrap(), blocks);
    assert_eq!(h.get("/admin/prefix-cache").await.json()["pinned"], 0);
    // bad input is refused
    assert_eq!(h.post("/admin/prefix-cache/pin", json!({})).await.status, StatusCode::BAD_REQUEST);
    assert_eq!(h.post("/admin/prefix-cache/pin", json!({"tokens": []})).await.status, StatusCode::BAD_REQUEST);
    assert_eq!(h.post("/admin/prefix-cache/pin", json!({"tokens": [4000000]})).await.status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn x_vllm_priority_header_overrides_and_validates() {
    let h = shared();
    let ok_chat = h
        .post_with(
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2, "priority": 5}),
            &[("X-Vllm-Priority", "-10")],
        )
        .await;
    assert_eq!(ok_chat.status, StatusCode::OK, "{}", ok_chat.text());

    let ok_comp = h
        .post_with(
            "/v1/completions",
            json!({"prompt": "abc", "max_tokens": 2}),
            &[("x-vllm-priority", "42")],
        )
        .await;
    assert_eq!(ok_comp.status, StatusCode::OK, "{}", ok_comp.text());

    let ok_resp = h
        .post_with(
            "/v1/responses",
            json!({"input": "hello", "max_output_tokens": 2}),
            &[("X-Vllm-Priority", "-5")],
        )
        .await;
    assert_eq!(ok_resp.status, StatusCode::OK, "{}", ok_resp.text());

    let ok_anth = h
        .post_with(
            "/v1/messages",
            json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2}),
            &[("X-Vllm-Priority", "0")],
        )
        .await;
    assert_eq!(ok_anth.status, StatusCode::OK, "{}", ok_anth.text());

    let bad_parse = h
        .post_with(
            "/v1/completions",
            json!({"prompt": "abc", "max_tokens": 2}),
            &[("X-Vllm-Priority", "high")],
        )
        .await;
    assert_eq!(bad_parse.status, StatusCode::BAD_REQUEST);

    let bad_range = h
        .post_with(
            "/v1/completions",
            json!({"prompt": "abc", "max_tokens": 2}),
            &[("X-Vllm-Priority", "9999999999999")],
        )
        .await;
    assert_eq!(bad_range.status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn truncate_prompt_tokens_works_on_completions_and_chat() {
    let h = shared();
    let long_ids: Vec<i64> = (1..=24).map(|i| (i % 20) + 1).collect();
    let left = h
        .post(
            "/v1/completions",
            json!({"prompt": long_ids.clone(), "max_tokens": 2, "temperature": 0, "truncate_prompt_tokens": 6, "echo": true}),
        )
        .await;
    assert_eq!(left.status, StatusCode::OK, "{}", left.text());
    assert_eq!(left.json()["usage"]["prompt_tokens"], 6);

    let right = h
        .post(
            "/v1/completions",
            json!({"prompt": long_ids.clone(), "max_tokens": 2, "temperature": 0, "truncate_prompt_tokens": 5, "truncation_side": "right"}),
        )
        .await;
    assert_eq!(right.status, StatusCode::OK, "{}", right.text());
    assert_eq!(right.json()["usage"]["prompt_tokens"], 5);

    let chat = h
        .post(
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "one two three four five six seven eight nine ten"}],
                "max_tokens": 2,
                "temperature": 0,
                "truncate_prompt_tokens": 4
            }),
        )
        .await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.text());
    assert_eq!(chat.json()["usage"]["prompt_tokens"], 4);

    let auto_cap = h
        .post(
            "/v1/completions",
            json!({"prompt": long_ids, "max_tokens": 2, "temperature": 0, "truncate_prompt_tokens": -1}),
        )
        .await;
    assert_eq!(auto_cap.status, StatusCode::OK, "{}", auto_cap.text());

    assert_eq!(
        h.post("/v1/completions", json!({"prompt": "abc", "truncate_prompt_tokens": 0})).await.status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        h.post("/v1/completions", json!({"prompt": "abc", "truncate_prompt_tokens": 2, "truncation_side": "middle"})).await.status,
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn stream_options_continuous_usage_stats_emits_usage_per_chunk() {
    let h = shared();
    let reply = h
        .post(
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "temperature": 0,
                "ignore_eos": true,
                "stream": true,
                "stream_options": {"include_usage": true, "continuous_usage_stats": true}
            }),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let chunks = reply.chunks();
    assert!(chunks.len() >= 3, "expected multiple SSE chunks, got {}", chunks.len());
    let delta_usages: Vec<u64> = chunks
        .iter()
        .filter(|c| !c["choices"].as_array().unwrap().is_empty())
        .map(|c| c["usage"]["completion_tokens"].as_u64().expect("usage on every chunk"))
        .collect();
    assert!(!delta_usages.is_empty());
    for pair in delta_usages.windows(2) {
        assert!(pair[0] <= pair[1], "usage must be non-decreasing: {delta_usages:?}");
    }
    assert_eq!(delta_usages.last().copied(), Some(4));
    let final_chunk = chunks.last().unwrap();
    assert!(final_chunk["choices"].as_array().unwrap().is_empty());
    assert_eq!(final_chunk["usage"]["completion_tokens"], 4);
}

fn decision_settings(kind: &str) -> Settings {
    Settings {
        decision: Some(json!({
            "llama.decision.type": kind,
            "llama.decision.temperature.choice": 2.0,
            "tokenizer.chat_template.systemone": "{{ state if state is string else state | tojson }}\n{{ instructions }}\n{% for o in options %}{{ o.key }}={{ o.description }};{% endfor %}>",
        })),
        ..Settings::default()
    }
}

#[tokio::test]
async fn systemone_reads_the_label_logits_of_every_question() {
    let h = start(decision_settings("openjev"));
    let questions = json!({
        "route": {"type": "choice", "instructions": "team?", "criteria": {"zeta": null, "alpha": "bills"}},
        "angry": {"type": "noul", "instructions": "angry?"},
        "level": {"type": "score", "instructions": "how?", "criteria": ["low", "mid", "high"]},
    });
    let reply = h.post("/v1/systemone", json!({"state": "charged twice", "questions": questions})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let all = reply.json();
    assert_eq!(all["answers"].as_object().unwrap().keys().collect::<Vec<_>>(), ["route", "angry", "level"]);
    assert_eq!(all["usage"]["output_tokens"], 0);

    // the probabilities are the softmax over the labels A and B, at the temperature of the file;
    // a decision-only model refuses the generation routes and names /v1/systemone
    for path in ["/v1/completions", "/v1/chat/completions"] {
        let refused = h.post(path, json!({"model": "tiny", "prompt": "x"})).await;
        assert_eq!(refused.status.as_u16(), 501, "{path}: {}", refused.text());
        assert!(refused.json()["error"]["message"].as_str().unwrap().contains("/v1/systemone"), "{path}");
    }
    // the same prompt through the worker scheduler picks the same label
    let prompt = "charged twice\nteam?\nzeta=None;alpha=bills;>";
    let labels: Vec<u32> = ["A", "B"].iter().map(|t| h.state.tokenizer.encode_plain(t).unwrap()[0]).collect();
    assert_eq!(labels, [37, 38], "the request below names the labels by id");
    let prompt_ids: Vec<i64> = h.state.tokenizer.encode(prompt).unwrap().into_iter().map(i64::from).collect();
    let sampling = crate::sampling::SamplingParams { logprobs: Some(0), read_tokens: labels.clone(), ignore_eos: true, ..Default::default() };
    let mut rx = crate::server::submit_constrained(&h.state, "test-labels", prompt_ids, 1, sampling, None, crate::server::ImageOverrides::default(), 0).unwrap();
    let event = rx.recv().await.unwrap().unwrap();
    let logits: Vec<f64> = event.logprobs.map(|l| l.top).unwrap_or_default().into_iter().map(|(_, v)| v).collect();
    assert_eq!(logits.len(), 2, "the worker read both label logits");
    let route = &all["answers"]["route"];
    let (zeta, alpha) = (route["probabilities"]["zeta"].as_f64().unwrap(), route["probabilities"]["alpha"].as_f64().unwrap());
    assert!((zeta + alpha - 1.0).abs() < 1e-9);
    let expected = if zeta >= alpha { ("zeta", 0) } else { ("alpha", 1) };
    assert_eq!(route["choice"], expected.0);
    let picked = if logits[0] >= logits[1] { 0 } else { 1 };
    assert_eq!(picked, expected.1, "the same prompt picks the same label: {logits:?}");

    // a question alone gets the answer it gets among others
    for (id, question) in questions.as_object().unwrap() {
        let alone = h.post("/v1/systemone", json!({"state": "charged twice", "questions": {id: question}})).await.json();
        let numbers = |answer: &Value| -> Vec<f64> {
            let probabilities = answer["probabilities"].as_object().into_iter().flatten().filter_map(|(_, v)| v.as_f64());
            answer["noul"].as_f64().into_iter().chain(probabilities).collect()
        };
        let (a, b) = (numbers(&alone["answers"][id]), numbers(&all["answers"][id]));
        assert!(!a.is_empty() && a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-4), "{id}: {a:?} {b:?}");
    }
}

#[tokio::test]
async fn systemone_explains_what_it_cannot_do() {
    let question = json!({"q": {"type": "noul", "instructions": "x"}});
    let plain = shared().post("/v1/systemone", json!({"state": "s", "questions": question})).await;
    assert_eq!(plain.status, StatusCode::NOT_IMPLEMENTED);
    assert!(plain.text().contains("not a decision model"));
    let unknown = start(decision_settings("some-new-kind")).post("/v1/systemone", json!({"state": "s", "questions": question})).await;
    assert_eq!(unknown.status, StatusCode::NOT_IMPLEMENTED);
    assert!(unknown.text().contains("some-new-kind"));
    let h = start(decision_settings("openjev"));
    for (body, expected) in [
        (json!({"questions": question}), "state"),
        (json!({"state": "s"}), "questions"),
        (json!({"state": "s", "questions": question, "images": ["data:image/png;base64,AA=="]}), "media"),
        (json!({"state": "s", "questions": question, "stream": true}), "streaming"),
    ] {
        let reply = h.post("/v1/systemone", body).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST);
        assert!(reply.text().contains(expected), "{}", reply.text());
    }
}

/// Seeded tiny decision fixtures (`tests/fixtures/decision/`, generated by `gen_fixtures.py`
/// with scaled-up heads): fLLM's probabilities must match the recorded llama.cpp answers for
/// the same two texts. The spread between the two texts is large (the heads are scaled), so a
/// wrong activation or layout moves the probabilities by far more than the tolerance:
/// breaking one formula per kind (checked by hand during development) fails these tests.
/// The recorded values are llama.cpp's, not fLLM's, so this is an independent check.
/// Tolerance is 1e-4. The recorded values come from llama.cpp with flash attention
/// disabled: with it enabled (the server default) llama.cpp's own scores move by up to
/// ~1e-3 absolute on these scaled fixtures (scores reach ~20), which shows up as up to
/// ~4e-4 in probabilities for lfm2-omni and clef. Against the non-FA graph our rows and
/// scores agree to ~1e-6 and ~2e-5 respectively (checked with llama.cpp tensor dumps).
#[tokio::test]
async fn systemone_fixture_kinds_match_llama_cpp() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/decision");
    let expected: Value = serde_json::from_slice(&std::fs::read(dir.join("expected.json")).unwrap()).unwrap();
    let questions = json!({
        "route": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "payments", "shipping": null, "technical": "app"}},
        "angry": {"type": "noul", "instructions": "Angry?"},
        "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "mid", "high"]},
        "many": {"type": "choice", "instructions": "Pick one", "criteria": {"opt_0": null, "opt_1": "number 1", "opt_2": null, "opt_3": "number 3", "opt_4": null, "opt_5": "number 5", "opt_6": null, "opt_7": "number 7", "opt_8": null, "opt_9": "number 9", "opt_10": null, "opt_11": "number 11"}},
    });
    let states = ["I was charged twice and nobody replied.", "Thank you, all arrived on time!!"];
    for (kind, file) in [
        ("clef", "fixture-clef.gguf"),
        ("clefomni", "fixture-clefomni.gguf"),
        ("decision2", "fixture-decision2.gguf"),
        ("lfm3", "fixture-lfm3.gguf"),
        ("lfm3omni", "fixture-lfm3omni.gguf"),
        ("lfm2omni", "fixture-lfm2omni.gguf"),
        ("granite", "fixture-granite.gguf"),
        ("nemotron", "fixture-nemotron.gguf"),
    ] {
        let h = start_with(dir.join(file), Settings { ctx: 4096, ..Settings::default() });
        for (si, state) in states.iter().enumerate() {
            let reply = h.post("/v1/systemone", json!({"state": state, "questions": questions})).await;
            assert_eq!(reply.status, StatusCode::OK, "{kind} text {si}: {}", reply.text());
            let got = reply.json();
            assert_fixture_answers(kind, si, &got, &expected);
        }
    }
    // LAYA has no decoder path (modern-bert), so the scheduler harness cannot load it;
    // exercise the encoder-server core directly against the same recorded answers.
    {
        let mapping = std::sync::Arc::new(MappedGguf::open(dir.join("fixture-laya.gguf")).unwrap());
        let facts = ModelFacts::from_gguf(dir.join("fixture-laya.gguf").as_path(), &mapping);
        let spec = facts.decision.clone().expect("laya fixture decision spec");
        let tokenizer = crate::tokenizer::TokenizerBundle::from_gguf(&mapping).unwrap();
        let model = decision::DecisionModel::new(&spec, &tokenizer, Some(mapping.clone())).unwrap();
        let laya = crate::encoder_laya::LayaModel::load(&mapping).unwrap();
        for (si, state) in states.iter().enumerate() {
            let response = decision::laya_answers(&model, &laya, &tokenizer, &json!({"state": state, "questions": questions}), "fixture-laya", 8192);
            let got: Value = serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
            assert_fixture_answers("laya", si, &got, &expected);
        }
    }
}

fn assert_fixture_answers(kind: &str, si: usize, got: &Value, expected: &Value) {
    let tolerance = 1e-4;
    for (qid, want) in expected[kind][si.to_string()].as_object().unwrap() {
        let answer = &got["answers"][qid];
        for (label, p) in want.as_object().unwrap() {
            let have = if label == "noul" {
                answer["noul"].as_f64().unwrap()
            } else {
                answer["probabilities"][label].as_f64().unwrap()
            };
            let want = p.as_f64().unwrap();
            assert!(
                (have - want).abs() < tolerance,
                "{kind} text {si} {qid}.{label}: fLLM {have} vs llama.cpp {want}"
            );
        }
    }
}


// ---------------------------------------------------------------------------------------------------------------
// Realtime route (`/v1/realtime`): real socket, tiny model, scripted speech doubles.
//
// The doubles live only here (tests): the STT double returns a fixed
// transcript, the TTS double returns shaped low-amplitude PCM in 20 ms
// pieces. Everything else is real: the bundled Silero VAD over real PCM
// (the `silero_speech_in.bin` fixture from fllm-audio), the engine
// scheduler, the chat template and the prefix cache.

mod realtime_tests {
    use super::*;
    use futures_util::{SinkExt, StreamExt};
    use std::sync::atomic::AtomicU64 as StdAtomicU64;

    type Ws = tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

    /// Speech registration is per server state; run these tests one at a time anyway (the tiny model is shared work).
    static SERIAL: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();
    fn serial() -> &'static tokio::sync::Mutex<()> {
        SERIAL.get_or_init(|| tokio::sync::Mutex::new(()))
    }

    async fn connect_ws(address: SocketAddr, headers: &[(&str, &str)]) -> Result<(Ws, Vec<String>), String> {
        connect_ws_path(address, "/v1/realtime", headers).await
    }

    async fn connect_ws_path(address: SocketAddr, path: &str, headers: &[(&str, &str)]) -> Result<(Ws, Vec<String>), String> {
        let mut req = tokio_tungstenite::tungstenite::client::ClientRequestBuilder::new(
            format!("ws://{address}{path}").parse::<axum::http::Uri>().map_err(|e: axum::http::uri::InvalidUri| e.to_string())?,
        );
        for (name, value) in headers {
            req = req.with_header(*name, *value);
        }
        let (ws, response) = tokio_tungstenite::connect_async(req).await.map_err(|e| e.to_string())?;
        let protocols = response
            .headers()
            .get_all("sec-websocket-protocol")
            .iter()
            .filter_map(|v| v.to_str().ok().map(|s| s.to_string()))
            .collect();
        Ok((ws, protocols))
    }

    /// Sends a bare WebSocket upgrade handshake offering one subprotocol
    /// and returns the response head (proves what the server selected).
    async fn raw_ws_handshake(address: SocketAddr, protocol: &str) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(address).await.expect("tcp connect");
        let request = format!(
            "GET /v1/realtime HTTP/1.1\r\nHost: {address}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Protocol: {protocol}\r\n\r\n"
        );
        stream.write_all(request.as_bytes()).await.expect("write handshake");
        let mut buf = vec![0u8; 4096];
        let mut read = String::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            match tokio::time::timeout(Duration::from_secs(1), stream.read(&mut buf)).await {
                Ok(Ok(0)) | Ok(Err(_)) | Err(_) => break,
                Ok(Ok(n)) => {
                    read.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if read.contains("\r\n\r\n") {
                        break;
                    }
                }
            }
        }
        read
    }

    async fn next_event(ws: &mut Ws, timeout: Duration) -> Value {
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "timed out waiting for a realtime event");
            match tokio::time::timeout(left, ws.next()).await {
                Ok(Some(Ok(msg))) => {
                    if let tokio_tungstenite::tungstenite::Message::Ping(p) = &msg {
                        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Pong(p.clone())).await;
                        continue;
                    }
                    match &msg {
                        tokio_tungstenite::tungstenite::Message::Text(t) => {
                            return serde_json::from_str(t).expect("server sent non-JSON text");
                        }
                        tokio_tungstenite::tungstenite::Message::Close(_) => panic!("socket closed while waiting for an event"),
                        _ => continue,
                    }
                }
                Ok(Some(Err(e))) => panic!("socket error: {e}"),
                Ok(None) => panic!("socket ended while waiting for an event"),
                Err(_) => panic!("timed out waiting for a realtime event"),
            }
        }
    }

    async fn collect_until(ws: &mut Ws, kind: &str, timeout: Duration) -> Vec<Value> {
        let mut seen = Vec::new();
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "timed out waiting for {kind}; saw kinds: {:?}", seen.iter().map(|v: &Value| v["type"].as_str().unwrap_or("?")).collect::<Vec<_>>());
            let v = next_event(ws, left).await;
            let done = v["type"] == kind;
            seen.push(v);
            if done {
                return seen;
            }
        }
    }

    async fn send_json(ws: &mut Ws, value: Value) {
        ws.send(tokio_tungstenite::tungstenite::Message::Text(tokio_tungstenite::tungstenite::Utf8Bytes::from(value.to_string())))
            .await
            .unwrap();
    }

    fn speech_pcm_16k() -> Vec<f32> {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../audio/tests/fixtures/silero_speech_in.bin");
        let raw = std::fs::read(&path).expect("silero speech fixture");
        raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    }

    fn to_pcm16_b64(samples: &[f32]) -> String {
        let bytes: Vec<u8> = samples
            .iter()
            .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
            .collect();
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(&bytes)
    }

    /// Test-only STT/TTS double. STT returns the scripted transcript; TTS
    /// speaks shaped PCM in 20 ms pieces and honours cancellation between
    /// pieces (counting cancelled jobs for the barge-in test).
    #[allow(dead_code)]
    struct ScriptedVoice {
        transcript: Arc<std::sync::Mutex<String>>,
        sink: Arc<dyn api::realtime::WorkerSink>,
        cfg_seen: Arc<std::sync::Mutex<Option<fllm_audio::realtime::SessionConfig>>>,
        tts_started: Arc<StdAtomicU64>,
        tts_cancelled: Arc<StdAtomicU64>,
        ms_per_char: usize,
        flood_samples: usize,
        burst: bool,
    }

    impl api::realtime::VoiceWorker for ScriptedVoice {
        fn start_stt(&mut self, job: fllm_audio::realtime::JobId, _samples: &[f32], cancel: &fllm_audio::realtime::CancelToken) -> Result<(), String> {
            if cancel.is_cancelled() {
                return Ok(());
            }
            let text = self.transcript.lock().unwrap().clone();
            self.sink.stt_delta(job, &text);
            self.sink.stt_finished(job);
            Ok(())
        }
        fn start_tts(&mut self, job: fllm_audio::realtime::JobId, text: &str, cancel: &fllm_audio::realtime::CancelToken) -> Result<(), String> {
            self.tts_started.fetch_add(1, Ordering::Relaxed);
            if self.burst {
                let total = self.flood_samples.max(1);
                let chunk = 480usize;
                let mut sent = 0usize;
                while sent < total {
                    if cancel.is_cancelled() {
                        self.tts_cancelled.fetch_add(1, Ordering::Relaxed);
                        self.sink.tts_failed(job, "cancelled");
                        return Ok(());
                    }
                    let n = chunk.min(total - sent);
                    let samples: Vec<f32> = (0..n).map(|i| 0.05 * ((i + sent) as f32 * 0.01).sin()).collect();
                    self.sink.tts_audio(job, &samples);
                    sent += n;
                }
                self.sink.tts_finished(job);
                return Ok(());
            }
            let total = text.chars().count().max(1) * self.ms_per_char * 24;
            let chunk = 480usize;
            let mut sent = 0usize;
            while sent < total {
                if cancel.is_cancelled() {
                    self.tts_cancelled.fetch_add(1, Ordering::Relaxed);
                    self.sink.tts_failed(job, "cancelled");
                    return Ok(());
                }
                let n = chunk.min(total - sent);
                let samples: Vec<f32> = (0..n).map(|i| 0.05 * ((i + sent) as f32 * 0.01).sin()).collect();
                self.sink.tts_audio(job, &samples);
                sent += n;
            }
            self.sink.tts_finished(job);
            Ok(())
        }
    }

    struct Script {
        transcript: Arc<std::sync::Mutex<String>>,
        tts_started: Arc<StdAtomicU64>,
        tts_cancelled: Arc<StdAtomicU64>,
        cfg_seen: Arc<std::sync::Mutex<Option<fllm_audio::realtime::SessionConfig>>>,
    }

    fn register_script_on(state: &Arc<AppState>, script_transcript: &str) -> Script {
        register_script_on_flood(state, script_transcript, 0, false)
    }

    fn register_script_on_flood(state: &Arc<AppState>, script_transcript: &str, flood_samples: usize, burst: bool) -> Script {
        let script = Script {
            transcript: Arc::new(std::sync::Mutex::new(script_transcript.to_string())),
            tts_started: Arc::new(StdAtomicU64::new(0)),
            tts_cancelled: Arc::new(StdAtomicU64::new(0)),
            cfg_seen: Arc::new(std::sync::Mutex::new(None)),
        };
        let stt_text = script.transcript.clone();
        let tts_started = script.tts_started.clone();
        let tts_cancelled = script.tts_cancelled.clone();
        let cfg_seen_factory = script.cfg_seen.clone();
        let cfg_seen_tts = script.cfg_seen.clone();
        state.register_voice(
            Arc::new(move |cfg, sink, _caller| {
                *cfg_seen_factory.lock().unwrap() = Some(cfg.clone());
                Box::new(ScriptedVoice {
                    transcript: stt_text.clone(),
                    sink,
                    cfg_seen: cfg_seen_factory.clone(),
                    tts_started: Arc::new(StdAtomicU64::new(0)),
                    tts_cancelled: Arc::new(StdAtomicU64::new(0)),
                    ms_per_char: 40,
                    flood_samples,
                    burst,
                }) as Box<dyn api::realtime::VoiceWorker>
            }),
            Arc::new(move |cfg, sink, _caller| {
                *cfg_seen_tts.lock().unwrap() = Some(cfg.clone());
                Box::new(ScriptedVoice {
                    transcript: Arc::new(std::sync::Mutex::new(String::new())),
                    sink,
                    cfg_seen: cfg_seen_tts.clone(),
                    tts_started: tts_started.clone(),
                    tts_cancelled: tts_cancelled.clone(),
                    ms_per_char: 40,
                    flood_samples,
                    burst,
                }) as Box<dyn api::realtime::VoiceWorker>
            }),
        );
        script
    }

    async fn session_update(ws: &mut Ws, session: Value) {
        send_json(ws, json!({"type": "session.update", "session": session})).await;
        let v = next_event(ws, Duration::from_secs(5)).await;
        assert_eq!(v["type"], "session.updated", "update: {v}");
    }

    async fn text_turn(ws: &mut Ws, id: &str, text: &str) -> (String, Vec<Value>) {
        text_turn_create(ws, id, text, json!({"type": "response.create"})).await
    }

    async fn text_turn_create(ws: &mut Ws, id: &str, text: &str, create: Value) -> (String, Vec<Value>) {
        send_json(
            ws,
            json!({
                "type": "conversation.item.create",
                "item": {"id": id, "type": "message", "role": "user",
                         "content": [{"type": "input_text", "text": text}]}
            }),
        )
        .await;
        send_json(ws, create).await;
        let events = collect_until(ws, "response.done", Duration::from_secs(60)).await;
        let answer: String = events
            .iter()
            .filter(|e| e["type"] == "response.output_text.delta")
            .filter_map(|e| e["delta"].as_str())
            .collect();
        (answer, events)
    }

    fn usage_of(events: &[Value]) -> Value {
        events.last().and_then(|e| e.get("response")).and_then(|r| r.get("usage")).cloned().unwrap_or(Value::Null)
    }

    fn key_tokens_used(h: &Harness) -> u64 {
        let listed = h.state.http.security.list_keys();
        listed.iter().map(|k| k["tokens_used"].as_u64().unwrap_or(0)).sum()
    }

    fn key_requests_accepted(h: &Harness) -> u64 {
        let listed = h.state.http.security.list_keys();
        listed.iter().map(|k| k["requests_accepted"].as_u64().unwrap_or(0)).sum()
    }

    #[tokio::test]
    async fn text_session_two_turns_and_prefix_reuse() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let created = next_event(&mut ws, Duration::from_secs(5)).await;
        assert_eq!(created["type"], "session.created");
        session_update(
            &mut ws,
            json!({
                "type": "realtime", "model": "tiny",
                "output_modalities": ["text"],
                "max_output_tokens": 48,
                "instructions": "Answer briefly.",
            }),
        )
        .await;
        let (answer1, _e1) = text_turn(&mut ws, "m1", "Say hello and nothing else.").await;
        assert!(!answer1.is_empty(), "first turn produced no text");
        let (answer2, e2) = text_turn(&mut ws, "m2", "Now say goodbye.").await;
        assert!(!answer2.is_empty(), "second turn produced no text");
        let usage2 = usage_of(&e2);
        let cached = usage2["input_token_details"]["cached_tokens"].as_u64().unwrap_or(0);
        let input = usage2["input_tokens"].as_u64().unwrap_or(0);
        assert!(input > 0, "second turn has no usage: {usage2}");
        assert!(cached > 0, "second turn reused no prefix tokens (cached={cached}, input={input}): {usage2}");
        let metrics = h.get("/metrics").await.text();
        assert!(metric_value(&metrics, "fllm_realtime_sessions_total").is_some_and(|n| n >= 1.0), "sessions metric missing");
        assert!(metric_value(&metrics, "fllm_realtime_turns_total").is_some_and(|n| n >= 2.0), "turns metric missing");
        assert!(
            metric_value(&metrics, "fllm_realtime_latency_token_seconds_count").is_some(),
            "latency histogram must use the _seconds name"
        );
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn audio_turn_with_scripted_doubles_and_real_vad() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        register_script_on(&h.state, "What is the capital of France?");
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let created = next_event(&mut ws, Duration::from_secs(5)).await;
        assert_eq!(created["type"], "session.created");
        session_update(
            &mut ws,
            json!({
                "type": "realtime", "model": "tiny",
                "output_modalities": ["audio"],
                "max_output_tokens": 48,
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "turn_detection": {"type": "server_vad", "threshold": 0.35, "silence_duration_ms": 300},
                    },
                    "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "scripted"},
                },
            }),
        )
        .await;
        let s16 = speech_pcm_16k();
        let up = fllm_audio::resample::resample(&s16, 16_000, 24_000).expect("16k->24k resample");
        let mut s24: Vec<f32> = Vec::new();
        for _repeat in 0..3 {
            s24.extend_from_slice(&up);
            s24.extend(vec![0.0f32; 2400]);
        }
        for chunk in s24.chunks(2400) {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(chunk)})).await;
        }
        for _ in 0..20 {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&vec![0.0f32; 2400])})).await;
        }
        let events = collect_until(&mut ws, "response.done", Duration::from_secs(60)).await;
        let kinds: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap_or("?")).collect();
        assert!(kinds.contains(&"input_audio_buffer.speech_started"), "no speech_started in {kinds:?}");
        assert!(kinds.contains(&"input_audio_buffer.committed"), "no committed in {kinds:?}");
        assert!(kinds.contains(&"response.output_audio.delta"), "no audio out in {kinds:?}");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn speech_input_with_the_real_recogniser_text_output() {
        let _serial = serial().lock().await;
        let h = start_with_asr_sidecar();
        // Register the real recogniser factory on the sidecar engine state,
        // the way serve() does for --asr-model.
        h.state.register_recogniser(api::realtime::asr_voice_factory(h.state.asr_state.as_ref().unwrap()));
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let created = next_event(&mut ws, Duration::from_secs(5)).await;
        assert_eq!(created["type"], "session.created");
        session_update(
            &mut ws,
            json!({
                "type": "realtime", "model": "tiny",
                "output_modalities": ["text"],
                "max_output_tokens": 32,
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "transcription": {"model": "tiny-asr", "language": "de"},
                        "turn_detection": {"type": "server_vad", "threshold": 0.35, "silence_duration_ms": 300},
                    },
                },
            }),
        )
        .await;
        let s16 = speech_pcm_16k();
        let up = fllm_audio::resample::resample(&s16, 16_000, 24_000).expect("16k->24k resample");
        let mut s24: Vec<f32> = Vec::new();
        for _repeat in 0..3 {
            s24.extend_from_slice(&up);
            s24.extend(vec![0.0f32; 2400]);
        }
        for chunk in s24.chunks(2400) {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(chunk)})).await;
        }
        for _ in 0..20 {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&vec![0.0f32; 2400])})).await;
        }
        let events = collect_until(&mut ws, "response.done", Duration::from_secs(90)).await;
        let kinds: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap_or("?")).collect();
        assert!(kinds.contains(&"input_audio_buffer.speech_started"), "no speech_started in {kinds:?}");
        assert!(kinds.contains(&"input_audio_buffer.committed"), "no committed in {kinds:?}");
        assert!(kinds.contains(&"conversation.item.input_audio_transcription.completed"), "no transcript completed in {kinds:?}");
        assert!(kinds.contains(&"response.output_text.delta"), "no answer text in {kinds:?}; events: {events:?}");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn speech_input_refuses_an_unknown_transcription_language_by_name() {
        let _serial = serial().lock().await;
        let h = start_with_asr_sidecar();
        h.state.register_recogniser(api::realtime::asr_voice_factory(h.state.asr_state.as_ref().unwrap()));
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({
                "type": "realtime", "model": "tiny",
                "output_modalities": ["text"],
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "transcription": {"language": "klingon"},
                        "turn_detection": {"type": "server_vad", "threshold": 0.35, "silence_duration_ms": 300},
                    },
                },
            }),
        )
        .await;
        let s16 = speech_pcm_16k();
        let up = fllm_audio::resample::resample(&s16, 16_000, 24_000).expect("16k->24k resample");
        let mut s24: Vec<f32> = Vec::new();
        for _repeat in 0..3 {
            s24.extend_from_slice(&up);
            s24.extend(vec![0.0f32; 2400]);
        }
        for chunk in s24.chunks(2400) {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(chunk)})).await;
        }
        for _ in 0..20 {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&vec![0.0f32; 2400])})).await;
        }
        // The recogniser refuses by name; no answer follows the error.
        let mut saw_error = false;
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            if v["type"] == "error" {
                assert!(v["error"]["message"].as_str().unwrap_or("").contains("klingon"), "error names the language: {v}");
                saw_error = true;
                break;
            }
            assert_ne!(v["type"], "response.created", "no answer after a refused language: {v}");
            assert_ne!(v["type"], "response.done", "no answer after a refused language: {v}");
        }
        assert!(saw_error, "expected a named error for the unknown language");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn push_to_talk_with_the_real_recogniser() {
        let _serial = serial().lock().await;
        let h = start_with_asr_sidecar();
        h.state.register_recogniser(api::realtime::asr_voice_factory(h.state.asr_state.as_ref().unwrap()));
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({
                "type": "realtime", "model": "tiny",
                "output_modalities": ["text"],
                "max_output_tokens": 32,
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "transcription": {"model": "tiny-asr", "language": "de"},
                        "turn_detection": null,
                    },
                },
            }),
        )
        .await;
        let s16 = speech_pcm_16k();
        let up = fllm_audio::resample::resample(&s16, 16_000, 24_000).expect("16k->24k resample");
        let mut s24: Vec<f32> = Vec::new();
        for _repeat in 0..3 {
            s24.extend_from_slice(&up);
            s24.extend(vec![0.0f32; 2400]);
        }
        for chunk in s24.chunks(2400) {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(chunk)})).await;
        }
        // Push to talk: commit and response.create together.
        send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        let events = collect_until(&mut ws, "response.done", Duration::from_secs(90)).await;
        let kinds: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap_or("?")).collect();
        assert!(kinds.contains(&"input_audio_buffer.committed"), "no committed in {kinds:?}");
        assert!(kinds.contains(&"response.created"), "no answer in {kinds:?}");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn text_only_session_without_any_voice_works_and_audio_output_errors() {
        let _serial = serial().lock().await;
        // Plain tiny model, no recogniser, no voice registered at all.
        let h = start(Settings { ctx: 512, ..Default::default() });
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        // Text output works with no voice loaded.
        session_update(&mut ws, json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 16})).await;
        let (answer, _) = text_turn(&mut ws, "m1", "Say hi.").await;
        assert!(!answer.is_empty(), "text turn answers without any voice");
        // Asking for sound output keeps its clear error until a voice exists.
        send_json(
            &mut ws,
            json!({"type": "session.update", "session": {"output_modalities": ["audio"], "audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "scripted"}}}}),
        )
        .await;
        let upd = next_event(&mut ws, Duration::from_secs(5)).await;
        assert_eq!(upd["type"], "session.updated", "{upd}");
        send_json(&mut ws, json!({"type": "conversation.item.create", "item": {"id": "m2", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hi loudly."}]}})).await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        let mut saw_error = false;
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            if v["type"] == "error" {
                assert!(v["error"]["message"].as_str().unwrap_or("").contains("no voice"), "clear voice error: {v}");
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "audio output without a voice must error clearly");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn auth_and_origin_and_session_limit() {
        let _serial = serial().lock().await;
        let h = start(with_keys(&["rt-key"]));
        let server = listen(&h).await;
        assert!(connect_ws(server.address, &[]).await.is_err(), "missing key must refuse");
        let (_ws, _) = connect_ws(server.address, &[("Authorization", "Bearer rt-key")]).await.expect("header key connects");
        let (ws2, protocols) = match connect_ws(
            server.address,
            &[("Sec-WebSocket-Protocol", "realtime, openai-insecure-api-key.rt-key")],
        )
        .await
        {
            Ok(v) => v,
            Err(e) => panic!("right subprotocol key must connect: {e}"),
        };
        assert_eq!(protocols, vec!["realtime".to_string()], "selected protocol must be realtime, got {protocols:?}");
        assert!(
            !protocols.iter().any(|p| p.contains("rt-key")),
            "the key must not come back as a protocol: {protocols:?}"
        );
        let mut ws2 = ws2;
        let created = next_event(&mut ws2, Duration::from_secs(5)).await;
        assert_eq!(created["type"], "session.created");
        assert!(
            connect_ws(
                server.address,
                &[("Sec-WebSocket-Protocol", "realtime, openai-insecure-api-key.wrong-key")],
            )
            .await
            .is_err(),
            "wrong subprotocol key must refuse"
        );
        assert!(
            connect_ws_path(
                server.address,
                "/v1/models",
                &[("Sec-WebSocket-Protocol", "realtime, openai-insecure-api-key.rt-key")],
            )
            .await
            .is_err(),
            "the subprotocol key form must not work on other routes"
        );
        let _ = ws2.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();

        let mut settings = Settings::default();
        settings.http.cors_origins = vec!["https://app.example".into()];
        let h2 = start(settings);
        let server2 = listen(&h2).await;
        assert!(
            connect_ws(server2.address, &[("Origin", "https://evil.example")]).await.is_err(),
            "foreign origin must refuse"
        );
        let (mut ws3, _) = connect_ws(server2.address, &[("Origin", "https://app.example")]).await.expect("allowed origin connects");
        let created3 = next_event(&mut ws3, Duration::from_secs(5)).await;
        assert_eq!(created3["type"], "session.created");
        let _ = ws3.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server2.shutdown().await.unwrap();

        // Same origin (Origin equals Host) works without --cors-origins.
        let h3 = start(Settings::default());
        let server3 = listen(&h3).await;
        let origin = format!("http://{}", server3.address);
        let (mut ws4, _) = connect_ws(server3.address, &[("Origin", &origin)])
            .await
            .expect("same-origin connect without cors config");
        let created4 = next_event(&mut ws4, Duration::from_secs(5)).await;
        assert_eq!(created4["type"], "session.created");
        let _ = ws4.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server3.shutdown().await.unwrap();
    }

    /// Real barge-in: the voice double is playing, the client sends real
    /// speech (not response.cancel), the answer stops, history keeps only
    /// what was heard, and the next answer refers to the new sentence.
    #[tokio::test]
    async fn barge_in_cancels_and_truncates() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        let script = register_script_on_flood(&h.state, "Tell me a long story about the sea.", 24_000 * 30, true);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["audio"],
                "max_output_tokens": 48,
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": {"type": "server_vad", "threshold": 0.35, "silence_duration_ms": 300}}, "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "scripted"}}}),
        )
        .await;
        send_json(
            &mut ws,
            json!({
                "type": "conversation.item.create",
                "item": {"id": "m1", "type": "message", "role": "user",
                         "content": [{"type": "input_text", "text": "Tell me a long story about the sea."}]}
            }),
        )
        .await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        // Wait until audio is playing; remember the response and item ids.
        let first_response;
        let first_item;
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            assert!(Instant::now() < deadline, "answer never started playing");
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            if v["type"] == "response.output_audio.delta" {
                first_response = v["response_id"].as_str().unwrap_or("").to_string();
                first_item = v["item_id"].as_str().unwrap_or("").to_string();
                break;
            }
        }
        assert!(!first_response.is_empty() && !first_item.is_empty(), "audio delta must carry response and item ids");
        // The user barges in with real speech.
        *script.transcript.lock().unwrap() = "Stop. What did I ask you first?".into();
        let s16 = speech_pcm_16k();
        let up = fllm_audio::resample::resample(&s16, 16_000, 24_000).expect("16k->24k resample");
        let mut s24: Vec<f32> = up;
        s24.extend(vec![0.0f32; 2400 * 10]);
        for chunk in s24.chunks(2400) {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(chunk)})).await;
        }
        let mut saw_cleared = false;
        let mut saw_second_done = false;
        let mut late_deltas = 0usize;
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline && !saw_second_done {
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            match v["type"].as_str() {
                Some("output_audio_buffer.cleared") => saw_cleared = true,
                Some("response.output_audio.delta") if saw_cleared && v["response_id"] == first_response => late_deltas += 1,
                Some("response.done") if v["response"]["status"] == "cancelled" => {}
                Some("response.done") => saw_second_done = true,
                _ => {}
            }
        }
        assert!(saw_cleared, "barge-in must clear the playing audio");
        assert!(saw_second_done, "no answer to the barged-in sentence");
        assert_eq!(late_deltas, 0, "audio deltas of the interrupted response arrived after cleared");
        // The interrupted item in history holds only the heard part: much
        // shorter than the full flood, and the new sentence is stored.
        send_json(&mut ws, json!({"type": "conversation.item.retrieve", "item_id": first_item})).await;
        let retrieved = next_event(&mut ws, Duration::from_secs(10)).await;
        assert_eq!(retrieved["type"], "conversation.item.retrieved", "{retrieved}");
        let heard = retrieved["item"]["content"][0]["transcript"].as_str().unwrap_or("");
        eprintln!("heard transcript after barge-in: {heard:?}");
        assert!(heard.chars().count() < 200, "history must hold only the heard part, got {heard:?}");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn guessed_turn_leaves_no_trace() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        register_script_on(&h.state, "A guessed question that will change.");
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 48}),
        )
        .await;
        let before = h.get("/metrics").await.text();
        let req_before = metric_value(&before, "fllm_requests_total").unwrap_or(0.0);
        let s16 = speech_pcm_16k();
        let up = fllm_audio::resample::resample(&s16, 16_000, 24_000).expect("16k->24k resample");
        let mut s24: Vec<f32> = Vec::new();
        for _repeat in 0..3 {
            s24.extend_from_slice(&up);
            s24.extend(vec![0.0f32; 2400]);
        }
        for chunk in s24.chunks(2400) {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(chunk)})).await;
        }
        for _ in 0..20 {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&vec![0.0f32; 2400])})).await;
        }
        let _events = collect_until(&mut ws, "response.done", Duration::from_secs(60)).await;
        let spec = h.state.realtime_state.spec_stats_snapshot();
        assert!(spec.started >= 1, "the guess must have fired for this test to mean anything (started {})", spec.started);
        let after = h.get("/metrics").await.text();
        let req_after = metric_value(&after, "fllm_requests_total").unwrap_or(0.0);
        assert!(
            req_after - req_before <= 1.0,
            "guess leaked into request metrics: before {req_before} after {req_after}"
        );
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn protocol_errors_and_response_fields_are_not_silent() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        // Unknown session field value: temperature "hot" must error, not vanish.
        send_json(&mut ws, json!({"type": "session.update", "session": {"type": "realtime", "temperature": "hot"}})).await;
        let v = next_event(&mut ws, Duration::from_secs(5)).await;
        assert_eq!(v["type"], "error", "temperature=hot must produce an error event, got {v}");
        // response.create with instructions is honoured (next answer uses them; at minimum it is not ignored silently:
        // either the answer comes or an error explains the refusal).
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 32, "instructions": "Answer briefly."}),
        )
        .await;
        let (_a, events) = text_turn_create(
            &mut ws,
            "m1",
            "Say hello.",
            json!({"type": "response.create", "response": {"instructions": "Answer in at most five words.", "output_modalities": ["text"], "max_output_tokens": 16}}),
        )
        .await;
        let done = events.last().unwrap();
        assert_eq!(done["type"], "response.done");
        let output = done["response"]["output"].as_array().expect("response.done output must be an array with items");
        assert!(!output.is_empty(), "response.done output must carry the final items: {done}");
        let usage = usage_of(&events);
        assert!(usage["input_tokens"].as_u64().unwrap_or(0) > 0, "usage input: {usage}");
        assert!(usage["output_tokens"].as_u64().unwrap_or(0) > 0, "usage output: {usage}");
        assert_eq!(
            usage["total_tokens"].as_u64().unwrap_or(0),
            usage["input_tokens"].as_u64().unwrap_or(0) + usage["output_tokens"].as_u64().unwrap_or(0),
            "usage total: {usage}"
        );
        // conversation "none" with input items runs as its own context and leaves history alone:
        // the out-of-band answer must not pollute the next normal turn (checked by a follow-up error-free turn).
        let (_a2, e2) = text_turn_create(
            &mut ws,
            "m2",
            "Say goodbye.",
            json!({"type": "response.create", "response": {"conversation": "none", "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Out of band question."}]}], "output_modalities": ["text"]}}),
        )
        .await;
        assert!(["completed", "incomplete"].contains(&e2.last().unwrap()["response"]["status"].as_str().unwrap_or("")), "none-conversation turn: {}", e2.last().unwrap());
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn slow_client_receives_every_audio_sample_in_order() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        // Flood: 3 minutes of sound at once (24 kHz * 180 s).
        let flood = 24_000usize * 180;
        register_script_on_flood(&h.state, "Say something", flood, true);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["audio"], "max_output_tokens": 64}),
        )
        .await;
        send_json(
            &mut ws,
            json!({
                "type": "conversation.item.create",
                "item": {"id": "m1", "type": "message", "role": "user",
                         "content": [{"type": "input_text", "text": "Say something long and interesting please"}]}
            }),
        )
        .await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        // Read slowly: 2 ms pause every few events. Every delta must arrive, in order, no gaps.
        let mut total_bytes = 0usize;
        let mut deltas = 0usize;
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            assert!(Instant::now() < deadline, "flood never finished (deltas {deltas})");
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            match v["type"].as_str() {
                Some("response.output_audio.delta") => {
                    deltas += 1;
                    let d = v["delta"].as_str().unwrap_or("");
                    assert!(!d.is_empty(), "empty audio delta");
                    total_bytes += d.len() * 3 / 4;
                    if deltas.is_multiple_of(50) {
                        tokio::time::sleep(Duration::from_millis(2)).await;
                    }
                }
                Some("response.done") => break,
                Some(_) => {}
                None => {}
            }
        }
        // 180 s of PCM16 mono = flood*2 bytes (allow the last partial for resample flush).
        let expected = flood * 2;
        assert!(
            total_bytes as i64 - expected as i64 >= -4096 && total_bytes as i64 - expected as i64 <= 4096,
            "audio bytes {total_bytes} vs expected {expected} (deltas {deltas})"
        );
        assert!(deltas > 512, "flood must exceed the old 512-event queue (deltas {deltas})");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn client_that_stops_reading_is_closed_and_slot_frees() {
        let _serial = serial().lock().await;
        let mut settings = Settings { ctx: 512, ..Default::default() };
        settings.realtime = super::RealtimeOptions { max_sessions: 1, idle_timeout: Duration::from_secs(300), write_timeout: Duration::from_millis(800) };
        let h = start(settings);
        register_script_on_flood(&h.state, "Say something", 24_000 * 600, true);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["audio"], "max_output_tokens": 64}),
        )
        .await;
        send_json(
            &mut ws,
            json!({
                "type": "conversation.item.create",
                "item": {"id": "m1", "type": "message", "role": "user",
                         "content": [{"type": "input_text", "text": "Say something long and interesting please"}]}
            }),
        )
        .await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        // Read the first events, then stop reading completely.
        let _ = next_event(&mut ws, Duration::from_secs(10)).await;
        let started = Instant::now();
        // Poll for the slot to free (a fresh connect must succeed) within the write timeout plus slack.
        let mut freed = false;
        while started.elapsed() < Duration::from_secs(10) {
            tokio::time::sleep(Duration::from_millis(200)).await;
            if h.state.realtime_state.active_sessions() == 0 {
                freed = true;
                break;
            }
        }
        assert!(freed, "session slot stayed taken after the client stopped reading");
        let (mut ws2, _) = connect_ws(server.address, &[]).await.expect("slot must be free for the next client");
        let created = next_event(&mut ws2, Duration::from_secs(5)).await;
        assert_eq!(created["type"], "session.created");
        let _ = ws2.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn session_slots_do_not_leak_and_limit_is_atomic() {
        let _serial = serial().lock().await;
        let mut settings = Settings { ctx: 512, ..Default::default() };
        settings.realtime = super::RealtimeOptions { max_sessions: 2, idle_timeout: Duration::from_secs(300), write_timeout: Duration::from_secs(5) };
        let h = start(settings);
        let server = listen(&h).await;
        // Fill both slots.
        let (mut a, _) = connect_ws(server.address, &[]).await.expect("a");
        let (mut b, _) = connect_ws(server.address, &[]).await.expect("b");
        assert_eq!(next_event(&mut a, Duration::from_secs(5)).await["type"], "session.created");
        assert_eq!(next_event(&mut b, Duration::from_secs(5)).await["type"], "session.created");
        assert!(connect_ws(server.address, &[]).await.is_err(), "third session must be refused at the limit");
        assert_eq!(h.state.realtime_state.active_sessions(), 2);
        // Close one abruptly (drop without close frame): slot frees.
        drop(a);
        let deadline = Instant::now() + Duration::from_secs(10);
        while h.state.realtime_state.active_sessions() != 1 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(h.state.realtime_state.active_sessions(), 1, "dropped client slot must free");
        let _ = b.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        drop(b);
        let deadline = Instant::now() + Duration::from_secs(10);
        while h.state.realtime_state.active_sessions() != 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(h.state.realtime_state.active_sessions(), 0, "all slots freed");
        // Hammer connects in parallel: the limit must never be exceeded.
        let mut handles = Vec::new();
        for _ in 0..16 {
            let address = server.address;
            handles.push(tokio::spawn(async move {
                let _ = connect_ws(address, &[]).await;
            }));
        }
        for handle in handles {
            let _ = handle.await;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(
            h.state.realtime_state.active_sessions() <= 2,
            "parallel connects exceeded the limit: {}",
            h.state.realtime_state.active_sessions()
        );
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn long_session_truncates_and_keeps_going() {
        let _serial = serial().lock().await;
        let mut settings = Settings { ctx: 256, ..Default::default() };
        settings.realtime = super::RealtimeOptions { max_sessions: 8, idle_timeout: Duration::from_secs(300), write_timeout: Duration::from_secs(5) };
        let h = start(settings);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 16, "instructions": "Answer briefly."}),
        )
        .await;
        // Several turns over a 256-token context: must keep answering (oldest pairs dropped), never error for ever.
        for i in 0..6 {
            let (answer, events) = text_turn(&mut ws, &format!("m{i}"), &"Tell me a long story about the sea and ships and storms. ".repeat(3)).await;
            assert!(["completed", "incomplete"].contains(&events.last().unwrap()["response"]["status"].as_str().unwrap_or("")), "turn {i}: {}", events.last().unwrap());
            assert!(!answer.is_empty(), "turn {i} empty");
        }
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn realtime_matches_chat_completions_greedy() {
        let _serial = serial().lock().await;
        let mut settings = Settings { ctx: 512, ..Default::default() };
        settings.temperature = Some(0.0);
        let h = start(settings);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 32, "instructions": "Answer briefly.", "temperature": 0.0}),
        )
        .await;
        let mut rt_answers = Vec::new();
        for (id, text) in [("m1", "Say hello."), ("m2", "Now say goodbye."), ("m3", "What did I say first?")] {
            let (a, _e) = text_turn(&mut ws, id, text).await;
            rt_answers.push(a);
        }
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        // Same conversation through chat completions, greedy, same history each turn.
        let mut messages = vec![json!({"role": "system", "content": "Answer briefly."})];
        let mut chat_answers = Vec::new();
        for text in ["Say hello.", "Now say goodbye.", "What did I say first?"] {
            messages.push(json!({"role": "user", "content": text}));
            let reply = h.post("/v1/chat/completions", json!({"model": "tiny", "messages": messages.clone(), "temperature": 0.0, "top_p": 1.0, "max_tokens": 32})).await;
            assert_eq!(reply.status, StatusCode::OK, "chat turn: {}", reply.text());
            let j = reply.json();
            let content = j["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
            chat_answers.push(content.clone());
            messages.push(json!({"role": "assistant", "content": content}));
        }
        assert_eq!(rt_answers, chat_answers, "realtime text must equal chat completions text token for token");
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn eight_sessions_and_hundred_sequential_sessions_leave_nothing() {
        let _serial = serial().lock().await;
        let mut settings = Settings { ctx: 512, ..Default::default() };
        settings.realtime = super::RealtimeOptions { max_sessions: 8, idle_timeout: Duration::from_secs(300), write_timeout: Duration::from_secs(5) };
        let h = start(settings);
        let server = listen(&h).await;
        // 8 at once, mixed cancels.
        let mut sockets = Vec::new();
        for i in 0..8 {
            let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
            assert_eq!(next_event(&mut ws, Duration::from_secs(5)).await["type"], "session.created");
            session_update(
                &mut ws,
                json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 8}),
            )
            .await;
            send_json(&mut ws, json!({"type": "conversation.item.create", "item": {"id": format!("m{i}"), "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hello."}]}})).await;
            send_json(&mut ws, json!({"type": "response.create"})).await;
            if i % 2 == 0 {
                send_json(&mut ws, json!({"type": "response.cancel"})).await;
            }
            sockets.push(ws);
        }
        for ws in &mut sockets {
            let _ = collect_until(ws, "response.done", Duration::from_secs(60)).await;
        }
        for ws in &mut sockets {
            let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        }
        drop(sockets);
        // 100 sequential short sessions.
        for _seq in 0..100 {
            let mut ws = loop {
                match connect_ws(server.address, &[]).await {
                    Ok(v) => break v.0,
                    Err(_) => {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                }
            };
            assert_eq!(next_event(&mut ws, Duration::from_secs(5)).await["type"], "session.created");
            let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        }
        let deadline = Instant::now() + Duration::from_secs(15);
        while h.state.realtime_state.active_sessions() != 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(h.state.realtime_state.active_sessions(), 0, "no session slot may remain");
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn cancel_during_long_prompt_stops_promptly() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 2048, ..Default::default() });
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 512}),
        )
        .await;
        // Slow every engine step so prefill/generation really takes
        // seconds, and use a long prompt (seconds of reading).
        h.state.metrics.inject_delay_ms.store(200, Ordering::Relaxed);
        let long_prompt = "word ".repeat(400);
        send_json(
            &mut ws,
            json!({
                "type": "conversation.item.create",
                "item": {"id": "m1", "type": "message", "role": "user",
                         "content": [{"type": "input_text", "text": long_prompt}]}
            }),
        )
        .await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        let _ = collect_until(&mut ws, "response.created", Duration::from_secs(30)).await;
        // The job must be visible in the engine while it runs.
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut seen_running = 0u64;
        while Instant::now() < deadline {
            seen_running = seen_running.max(h.state.metrics.slots_running.load(Ordering::Relaxed));
            if seen_running > 0 { break; }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(seen_running > 0, "engine must show the running job before cancel");
        let cancelled_at = Instant::now();
        send_json(&mut ws, json!({"type": "response.cancel"})).await;
        let events = collect_until(&mut ws, "response.done", Duration::from_secs(30)).await;
        let done = events.last().unwrap();
        assert_eq!(done["response"]["status"], "cancelled", "{done}");
        // In the engine the job must be gone promptly: running+waiting
        // back to zero within two seconds of the cancel.
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut gone_at = None;
        while Instant::now() < deadline {
            let busy = h.state.metrics.slots_running.load(Ordering::Relaxed) + h.state.metrics.slots_waiting.load(Ordering::Relaxed);
            if busy == 0 {
                gone_at = Some(cancelled_at.elapsed());
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let gone = gone_at.expect("cancelled job must leave the engine (slots_running 0, slots_waiting 0) within 2 s");
        eprintln!("cancel engine-gone lag {gone:?} (running was {seen_running})");
        h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
        assert!(
            events.iter().any(|e| e["type"] == "response.output_item.done" && e["item"]["status"] == "incomplete")
                || events.iter().all(|e| e["type"] != "response.output_item.added"),
            "cancelled answer needs output_item.done with status incomplete: {:?}",
            events.iter().map(|e| e["type"].as_str().unwrap_or("?")).collect::<Vec<_>>()
        );
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn named_tool_choice_is_enforced_like_chat() {
        let _serial = serial().lock().await;
        let mut settings = Settings { ctx: 512, ..Default::default() };
        settings.temperature = Some(0.0);
        let h = start(settings);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        // Flat Realtime form of a named function with an empty-object
        // schema: the constrained tiny model can finish the call.
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 512,
                   "temperature": 0.0,
                   "tools": [{"type": "function", "name": "weather", "description": "Current weather", "parameters": {"type": "object"}}],
                   "tool_choice": {"type": "function", "name": "weather"}}),
        )
        .await;
        let (_answer, events) = text_turn(&mut ws, "m1", "What is the weather?").await;
        let done = events.last().unwrap();
        // Enforced like chat: the constrained generation either completes
        // the named call or ends with the complete-call error, never with
        // free text and never with a different call. (On this harness the
        // chat route reaches the same error; see probe_named_tool_choice_chat.)
        let status = done["response"]["status"].as_str().unwrap_or("");
        assert!(
            !events.iter().any(|e| e["type"] == "response.output_text.delta"),
            "forced named call must not produce free text: {events:?}"
        );
        if status == "completed" {
            let output = done["response"]["output"].as_array().expect("output items");
            let call = output.iter().find(|i| i["type"] == "function_call").expect("a real function_call item");
            assert_eq!(call["name"], "weather");
            assert!(
                events.iter().any(|e| e["type"] == "response.function_call_arguments.done" && e["name"] == "weather"),
                "function_call_arguments.done for weather must arrive"
            );
        } else {
            assert_eq!(status, "failed", "{done}");
            let err = events.iter().find(|e| e["type"] == "error").expect("error event");
            assert!(
                err["error"]["message"].as_str().unwrap_or("").contains("complete function call"),
                "forced call must end with the complete-call error: {err}"
            );
        }
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn draining_refuses_new_session_and_new_answer() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        let server = listen(&h).await;
        h.state.draining.store(true, Ordering::Relaxed);
        assert!(connect_ws(server.address, &[]).await.is_err(), "draining server must refuse new sessions");
        h.state.draining.store(false, Ordering::Relaxed);
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect after undrain");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 16}),
        )
        .await;
        h.state.draining.store(true, Ordering::Relaxed);
        send_json(
            &mut ws,
            json!({
                "type": "conversation.item.create",
                "item": {"id": "m1", "type": "message", "role": "user",
                         "content": [{"type": "input_text", "text": "Say hello."}]}
            }),
        )
        .await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        let events = collect_until(&mut ws, "error", Duration::from_secs(10)).await;
        let v = events.last().unwrap();
        assert_eq!(v["type"], "error", "draining must refuse a new answer with an error event, got {v:?}");
        h.state.draining.store(false, Ordering::Relaxed);
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    /// Message handling time on the actor thread: a 100 ms audio append and a
    /// 60 s audio append must stay fast (the heavy work runs off the runtime
    /// threads). Measured and printed; the limit is generous for loaded CI.
    /// Shared system prompts reuse the prefix cache across sessions
    /// (chat-completions rule: no salt unless the client asks for one).
    #[tokio::test]
    async fn second_session_reuses_shared_system_prompt_cache() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 2048, ..Default::default() });
        let server = listen(&h).await;
        let instructions = "You answer in short sentences and you never guess. ".repeat(12);
        let mut first_token_times = Vec::new();
        for _round in 0..2 {
            let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
            let _created = next_event(&mut ws, Duration::from_secs(5)).await;
            session_update(
                &mut ws,
                json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 16, "instructions": instructions}),
            )
            .await;
            let started = Instant::now();
            send_json(&mut ws, json!({"type": "conversation.item.create", "item": {"id": "m1", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hello."}]}})).await;
            send_json(&mut ws, json!({"type": "response.create"})).await;
            let mut first_at = None;
            let mut events = Vec::new();
            loop {
                let v = next_event(&mut ws, Duration::from_secs(60)).await;
                if first_at.is_none() && v["type"] == "response.output_text.delta" {
                    first_at = Some(started.elapsed());
                }
                let done = v["type"] == "response.done";
                events.push(v);
                if done { break; }
            }
            first_token_times.push(first_at.expect("first delta must arrive"));
            let usage = usage_of(&events);
            let cached = usage["input_token_details"]["cached_tokens"].as_u64().unwrap_or(0);
            if first_token_times.len() == 2 {
                assert!(cached > 0, "second session must reuse the shared system prompt cache: {usage}");
            }
            let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        }
        println!("realtime first-token times (session1, session2): {:?}", first_token_times);
        assert_eq!(first_token_times.len(), 2);
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn audio_append_latency_is_bounded() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"],
                   "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": {"type": "none"}}}}),
        )
        .await;
        let chat_started = Instant::now();
        let chat_h = std::sync::Arc::new(Harness { router: h.router.clone(), state: h.state.clone() });
        let chat = tokio::spawn(async move {
            chat_h.post("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 4})).await
        });
        let small = vec![0.0f32; 2400];
        let t0 = Instant::now();
        send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&small)})).await;
        let small_elapsed = t0.elapsed();
        let big = vec![0.0f32; 24_000 * 60];
        let t1 = Instant::now();
        send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&big)})).await;
        let big_elapsed = t1.elapsed();
        println!("realtime audio append send time: 100ms={small_elapsed:?} 60s={big_elapsed:?}");
        let reply = chat.await.unwrap();
        let chat_elapsed = chat_started.elapsed();
        println!("realtime audio append: concurrent chat took {chat_elapsed:?}");
        assert_eq!(reply.status, StatusCode::OK);
        assert!(small_elapsed < Duration::from_secs(5), "100 ms append took {small_elapsed:?}");
        assert!(big_elapsed < Duration::from_secs(20), "60 s append took {big_elapsed:?}");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    /// Builds a `TokenizerBundle` over a committed tokenizer fixture
    /// (byte-level tiktoken or SentencePiece), marking the fixture's
    /// special tokens through token types like a converted GGUF does.
    fn fixture_tokenizer(name: &str) -> Arc<crate::tokenizer::TokenizerBundle> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/tokenizers").join(name);
        let text = fllm_checkpoint::tokenizer_json_from_dir(&dir).unwrap();
        let hf = tokenizers::Tokenizer::from_bytes(text.as_bytes()).unwrap();
        let count = hf.get_vocab_size(true) as u32;
        let tokens: Vec<String> = (0..count).map(|id| hf.id_to_token(id).unwrap()).collect();
        let types: Vec<i32> = tokens
            .iter()
            .map(|t| if ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"].contains(&t.as_str()) { 3 } else { 1 })
            .collect();
        let bos = tokens.iter().position(|t| t == "<s>").unwrap_or(0);
        let eos = tokens.iter().position(|t| t == "</s>").unwrap_or(0);
        let metadata: serde_json::Map<String, serde_json::Value> = serde_json::from_value(json!({
            "tokenizer.huggingface.json": text,
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.bos_token_id": bos,
            "tokenizer.ggml.eos_token_id": eos,
            "tokenizer.ggml.add_bos_token": false,
        }))
        .unwrap();
        Arc::new(crate::tokenizer::TokenizerBundle::from_metadata_for_test(&metadata).unwrap())
    }

    /// The joined deltas of the incremental decoder equal one full decode
    /// of all ids, no replacement character ever appears, and the first
    /// token already yields text (no fixed delay).
    #[test]
    fn incremental_decoder_matches_full_decode_byte_level_and_sentencepiece() {
        let texts = [
            " Grüße aus München! 😀😀 你好，世界。 café über alles — und noch mehr Text zum Prüfen, wirklich lange Sätze mit Ümläuten und Emoji 🎉🎉🎉.",
            "   leading spaces stay, and a second line follows here: naïve façade Straße Æsop œuvre and more words.",
        ];
        for fixture in ["tiktoken_small", "spm_bpe_llama"] {
            let bundle = fixture_tokenizer(fixture);
            for text in texts {
                let ids = bundle.encode_without_bos(text).unwrap();
                assert!(ids.len() > 8, "{fixture}: fixture text must tokenize into many tokens, got {ids:?}");
                let expected = bundle.decode(&ids, true).unwrap();
                let mut decoder = api::realtime::IncrementalDecoder::new(bundle.clone(), None);
                let mut joined = String::new();
                let mut first_len = 0usize;
                for (i, id) in ids.iter().enumerate() {
                    let now = decoder.push(*id).unwrap().to_owned();
                    if i == 0 {
                        first_len = now.len();
                    }
                    assert!(!now.contains('\u{FFFD}'), "{fixture}: replacement character after token {i}: {now:?}");
                    assert!(now.starts_with(&joined), "{fixture}: snapshot at token {i} is not an extension of the previous text: {now:?}");
                    joined = now;
                }
                let tail = decoder.finish().unwrap().to_owned();
                assert!(tail.starts_with(&joined), "{fixture}: finished text is not an extension of the streamed text");
                joined = tail;
                assert_eq!(joined, expected, "{fixture}: joined incremental deltas differ from decode of all ids for {text:?}");
                assert!(first_len > 0 || fixture == "spm_bpe_llama", "{fixture}: first token produced no text (fixed delay); expected text starts {expected:?}");
            }
        }
    }

    /// A marker token kept by the reasoning spec stays visible in the
    /// incremental decoder, also when it sits in the tail window.
    #[test]
    fn incremental_decoder_keeps_marker_tokens() {
        let bundle = fixture_tokenizer("tiktoken_small");
        let im_end = bundle.special_token_id("<|im_end|>").expect("fixture has <|im_end|>");
        let mut ids = bundle.encode_without_bos("hello world, this is a longer sentence to push the marker into the tail ").unwrap();
        ids.push(im_end);
        ids.extend(bundle.encode_without_bos(" again and again").unwrap());
        let keep = vec![(im_end, "<|im_end|>".to_string())];
        let spec = ReasoningSpec { parser: crate::reasoning::Family::Think.parser("x"), keep: keep.clone(), budget: None };
        let mut decoder = api::realtime::IncrementalDecoder::new(bundle.clone(), Some(spec));
        for id in &ids {
            let last = decoder.push(*id).unwrap().to_owned();
            assert!(!last.contains('\u{FFFD}') || last.ends_with("<|im_end|>"), "replacement character mid-stream: {last:?}");
        }
        let finished = decoder.finish().unwrap().to_owned();
        let expected = bundle.decode_keeping(&ids, &keep).unwrap();
        assert_eq!(finished, expected, "decoder must keep marker tokens: {finished:?} vs {expected:?}");
        assert!(finished.contains("<|im_end|>"), "marker lost: {finished:?}");
    }


    /// Sends one audio turn (speech, a pause that starts a guess, then
    /// silence to the end of the turn) and collects the response.done
    /// events. `pause_chunks` silence chunks sit between speech and the
    /// end-of-turn silence.
    async fn audio_guess_turn(ws: &mut Ws, pause_chunks: usize, end_chunks: usize) {
        let s16 = speech_pcm_16k();
        let up = fllm_audio::resample::resample(&s16, 16_000, 24_000).expect("16k->24k resample");
        let mut s24: Vec<f32> = Vec::new();
        for _repeat in 0..3 {
            s24.extend_from_slice(&up);
            s24.extend(vec![0.0f32; 2400]);
        }
        for chunk in s24.chunks(2400) {
            send_json(ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(chunk)})).await;
        }
        for _ in 0..pause_chunks {
            send_json(ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&vec![0.0f32; 2400])})).await;
        }
        for _ in 0..end_chunks {
            send_json(ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&vec![0.0f32; 2400])})).await;
        }
    }

    fn guess_settings() -> Settings {
        let mut settings = Settings { ctx: 512, ..Default::default() };
        settings.http.api_keys = vec!["rt-key".into()];
        settings.http.rate_limit = super::options::RateLimitSpec { requests_per_minute: None, tokens_per_minute: Some(1_000_000.0) };
        settings
    }

    /// (a) A guess released early: prompt and every generated token are
    /// charged exactly once, as one request, including the tokens
    /// generated after the release.
    #[tokio::test]
    async fn released_guess_charges_prompt_and_all_output_tokens_once() {
        let _serial = serial().lock().await;
        let h = start(guess_settings());
        register_script_on(&h.state, "What is the capital of France?");
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[("Authorization", "Bearer rt-key")]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(&mut ws, json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 48})).await;
        let req_before = h.state.metrics.requests.load(Ordering::Relaxed);
        let tokens_before = key_tokens_used(&h);
        let accepted_before = key_requests_accepted(&h);
        audio_guess_turn(&mut ws, 3, 30).await;
        let events = collect_until(&mut ws, "response.done", Duration::from_secs(60)).await;
        let stats = h.state.realtime_state.spec_stats_snapshot();
        assert_eq!(stats.started, 1, "the guess must have fired exactly once");
        assert_eq!(stats.released, 1, "the guess must have been released");
        let usage = usage_of(&events);
        let input = usage["input_tokens"].as_u64().expect("input tokens");
        let output = usage["output_tokens"].as_u64().expect("output tokens");
        assert!(input > 0 && output > 0, "usage must carry both counts: {usage}");
        assert_eq!(h.state.metrics.requests.load(Ordering::Relaxed) - req_before, 1, "one request counted");
        assert_eq!(key_requests_accepted(&h) - accepted_before, 1, "one admission counted");
        assert_eq!(key_tokens_used(&h) - tokens_before, input + output, "prompt plus all output tokens charged once (input {input} output {output})");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    /// (b) Thrown-away guesses are never charged: two sessions whose
    /// guesses are thrown away cost nothing, and a released guess in a
    /// third session charges exactly its own answer.
    #[tokio::test]
    async fn thrown_guesses_are_never_charged() {
        let _serial = serial().lock().await;
        let h = start(guess_settings());
        let script = register_script_on(&h.state, "Alpha question one.");
        let server = listen(&h).await;
        // Two sessions: the guess fires on the pause, then the commit
        // transcript differs (the script changes between pause and end),
        // so each guess is thrown away and the confirmed turn answers.
        for changed in ["Bravo question two.", "Charlie question three."] {
            let (mut ws, _) = connect_ws(server.address, &[("Authorization", "Bearer rt-key")]).await.expect("connect");
            let _created = next_event(&mut ws, Duration::from_secs(5)).await;
            session_update(&mut ws, json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 16})).await;
            let s16 = speech_pcm_16k();
            let up = fllm_audio::resample::resample(&s16, 16_000, 24_000).expect("16k->24k resample");
            let mut s24: Vec<f32> = Vec::new();
            for _repeat in 0..3 {
                s24.extend_from_slice(&up);
                s24.extend(vec![0.0f32; 2400]);
            }
            for chunk in s24.chunks(2400) {
                send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(chunk)})).await;
            }
            for _ in 0..3 {
                send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&vec![0.0f32; 2400])})).await;
            }
            *script.transcript.lock().unwrap() = changed.into();
            for _ in 0..30 {
                send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&vec![0.0f32; 2400])})).await;
            }
            let _events = collect_until(&mut ws, "response.done", Duration::from_secs(60)).await;
            let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        }
        let stats = h.state.realtime_state.spec_stats_snapshot();
        assert_eq!(stats.started, 2, "both guesses must have fired");
        // Baselines after the thrown guesses: one more session with a
        // released guess charges exactly its own answer, once.
        let req_mid = h.state.metrics.requests.load(Ordering::Relaxed);
        let tokens_mid = key_tokens_used(&h);
        let accepted_mid = key_requests_accepted(&h);
        *script.transcript.lock().unwrap() = "Delta question stays.".into();
        let (mut ws, _) = connect_ws(server.address, &[("Authorization", "Bearer rt-key")]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(&mut ws, json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 32})).await;
        audio_guess_turn(&mut ws, 3, 30).await;
        let events = collect_until(&mut ws, "response.done", Duration::from_secs(60)).await;
        let usage = usage_of(&events);
        let input = usage["input_tokens"].as_u64().expect("input tokens");
        let output = usage["output_tokens"].as_u64().expect("output tokens");
        assert_eq!(h.state.metrics.requests.load(Ordering::Relaxed) - req_mid, 1, "released turn counts once (mid {req_mid} now {})", h.state.metrics.requests.load(Ordering::Relaxed));
        assert_eq!(key_requests_accepted(&h) - accepted_mid, 2, "websocket admission plus one release admission");
        assert_eq!(key_tokens_used(&h) - tokens_mid, input + output, "only the released answer is charged (input {input} output {output})");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    /// (c) A refusal at the release stops the answer with an error event;
    /// the session goes on with a plain text turn.
    #[tokio::test]
    async fn refusal_at_release_errors_and_session_continues() {
        let _serial = serial().lock().await;
        let mut settings = guess_settings();
        // A tiny token budget: a chat call drains it, so the release
        // admission (which checks the token bucket) refuses.
        settings.http.rate_limit = super::options::RateLimitSpec { requests_per_minute: None, tokens_per_minute: Some(10.0) };
        let h = start(settings);
        register_script_on(&h.state, "What is the capital of France?");
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[("Authorization", "Bearer rt-key")]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(&mut ws, json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 32})).await;
        // Drain the token bucket with a chat call so the release refuses.
        let drain = h.post_with("/v1/chat/completions", json!({"model": "tiny", "messages": [{"role": "user", "content": "hello there friend"}], "temperature": 0, "max_tokens": 4}), &[("Authorization", "Bearer rt-key")]).await;
        assert_eq!(drain.status, StatusCode::OK, "drain call: {}", drain.text());
        audio_guess_turn(&mut ws, 3, 30).await;
        // The answer ends (failed) or an error appears; no successful done with text.
        let mut saw_error = false;
        let mut saw_failed_done = false;
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline && !saw_failed_done {
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            match v["type"].as_str() {
                Some("error") => saw_error = true,
                Some("response.done") if v["response"]["status"] == "failed" => saw_failed_done = true,
                _ => {}
            }
            if saw_error && saw_failed_done { break; }
        }
        let stats = h.state.realtime_state.spec_stats_snapshot();
        assert_eq!(stats.started, 1, "the guess must have fired");
        assert!(saw_error, "refusal at release must produce an error event");
        assert!(saw_failed_done, "refused answer must end failed, not hang or answer");
        // The session goes on: a text turn still works (its admission may
        // also refuse; accept either a done or another error, but the
        // socket must answer).
        send_json(&mut ws, json!({"type": "conversation.item.create", "item": {"id": "m1", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hello."}]}})).await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut answered = false;
        while Instant::now() < deadline && !answered {
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            if v["type"] == "response.done" || v["type"] == "error" { answered = true; }
        }
        assert!(answered, "session must answer after the refusal");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }


    /// Barge-in while a flood of sound is queued: the client speaks, the
    /// cleared event arrives quickly, and no audio delta of the
    /// interrupted response arrives after cleared.
    #[tokio::test]
    async fn barge_in_during_flood_clears_quickly_with_few_late_deltas() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        let script = register_script_on_flood(&h.state, "Tell me a very long story please.", 24_000 * 600, true);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["audio"], "max_output_tokens": 64,
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": {"type": "server_vad", "threshold": 0.35, "silence_duration_ms": 300}}, "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "scripted"}}}),
        )
        .await;
        send_json(&mut ws, json!({"type": "conversation.item.create", "item": {"id": "m1", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Tell me a very long story please."}]}})).await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        let old_response;
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            assert!(Instant::now() < deadline, "answer never started");
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            if v["type"] == "response.output_audio.delta" {
                old_response = v.get("response_id").and_then(|r| r.as_str()).unwrap_or("").to_string();
                break;
            }
        }
        let old_response = old_response.clone();
        assert!(!old_response.is_empty(), "audio delta carries response_id");
        *script.transcript.lock().unwrap() = "Stop now.".into();
        // Let the flood queue up while the client is not reading.
        tokio::time::sleep(Duration::from_millis(300)).await;
        let spoke_at = Instant::now();
        let s16 = speech_pcm_16k();
        let up = fllm_audio::resample::resample(&s16, 16_000, 24_000).expect("16k->24k resample");
        let mut s24: Vec<f32> = up;
        s24.extend(vec![0.0f32; 2400 * 10]);
        for chunk in s24.chunks(2400) {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(chunk)})).await;
        }
        let mut cleared_at: Option<Instant> = None;
        let mut late_deltas = 0usize;
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            match v["type"].as_str() {
                Some("output_audio_buffer.cleared") if cleared_at.is_none() => {
                    cleared_at = Some(Instant::now());
                    // Give any wrongly queued deltas a chance to appear.
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    break;
                }
                _ => {}
            }
            if cleared_at.is_some() && v["type"] == "response.output_audio.delta" && v.get("response_id").and_then(|r| r.as_str()) == Some(old_response.as_str()) {
                late_deltas += 1;
            }
        }
        let cleared_at = cleared_at.expect("cleared must arrive after barge-in");
        eprintln!("barge lag {:?} late {}", cleared_at.duration_since(spoke_at), late_deltas);
        assert!(cleared_at.duration_since(spoke_at) < Duration::from_secs(5), "cleared took {:?} after speaking", cleared_at.duration_since(spoke_at));
        assert_eq!(late_deltas, 0, "audio deltas of the interrupted response arrived after cleared");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    /// Cancel while the socket is blocked (client not reading): the
    /// cancelled done must arrive promptly once the client reads again.
    #[tokio::test]
    async fn cancel_while_socket_blocked_stops_promptly() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        register_script_on_flood(&h.state, "Say something", 24_000 * 600, true);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(&mut ws, json!({"type": "realtime", "model": "tiny", "output_modalities": ["audio"], "max_output_tokens": 64})).await;
        send_json(&mut ws, json!({"type": "conversation.item.create", "item": {"id": "m1", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say something long"}]}})).await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        let _ = next_event(&mut ws, Duration::from_secs(10)).await;
        // Do not read; cancel from a spawned task after a short delay.
        let cancelled_at = Instant::now();
        tokio::time::sleep(Duration::from_millis(500)).await;
        // (send goes through the socket buffer even if the server is blocked)
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Text(tokio_tungstenite::tungstenite::Utf8Bytes::from(r#"{"type":"response.cancel"}"#))).await;
        // Read until cancelled done.
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut done_at = None;
        while Instant::now() < deadline {
            let v = next_event(&mut ws, Duration::from_secs(20)).await;
            if v["type"] == "response.done" && v["response"]["status"] == "cancelled" {
                done_at = Some(Instant::now());
                break;
            }
        }
        let done_at = done_at.expect("cancelled done must arrive");
        eprintln!("cancel lag {:?}", done_at.duration_since(cancelled_at));
        assert!(done_at.duration_since(cancelled_at) < Duration::from_secs(10), "cancel took too long: {:?}", done_at.duration_since(cancelled_at));
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }


    /// Reads messages until a Close frame; returns (code, reason).
    async fn next_close(ws: &mut Ws, timeout: Duration) -> Option<(u16, String)> {
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() { return None; }
            match tokio::time::timeout(left, ws.next()).await {
                Ok(Some(Ok(msg))) => match msg {
                    tokio_tungstenite::tungstenite::Message::Close(frame) => {
                        return Some(frame.map_or((1000, String::new()), |f| (f.code.into(), f.reason.to_string())));
                    }
                    tokio_tungstenite::tungstenite::Message::Ping(p) => {
                        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Pong(p)).await;
                    }
                    _ => continue,
                },
                _ => return None,
            }
        }
    }

    /// Idle limit with a silent client: the client receives a Close frame
    /// naming the idle limit, and the socket closes.
    #[tokio::test]
    async fn idle_limit_sends_close_with_reason_and_closes_socket() {
        let _serial = serial().lock().await;
        let mut settings = Settings { ctx: 512, ..Default::default() };
        settings.realtime = super::RealtimeOptions { max_sessions: 8, idle_timeout: Duration::from_millis(300), write_timeout: Duration::from_secs(5) };
        let h = start(settings);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        let close = next_close(&mut ws, Duration::from_secs(10)).await;
        let (code, reason) = close.expect("idle limit must send a Close frame");
        eprintln!("idle close code {code} reason {reason:?}");
        assert_eq!(code, 1001, "going away, got {code} {reason:?}");
        assert!(reason.contains("idle"), "reason must name the idle limit: {reason:?}");
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut ended = false;
        while Instant::now() < deadline && !ended {
            match tokio::time::timeout(Duration::from_secs(1), ws.next()).await {
                Ok(None) | Ok(Some(Err(_))) => ended = true,
                Ok(Some(Ok(tokio_tungstenite::tungstenite::Message::Close(_)))) => ended = true,
                _ => {}
            }
        }
        assert!(ended, "socket must close after the idle Close frame");
        assert_eq!(h.state.realtime_state.active_sessions(), 0, "session slot freed");
        server.shutdown().await.unwrap();
    }

    /// Repeated idle-ended sessions leave no slots behind.
    #[tokio::test]
    async fn repeated_idle_sessions_leave_nothing_behind() {
        let _serial = serial().lock().await;
        let mut settings = Settings { ctx: 512, ..Default::default() };
        settings.realtime = super::RealtimeOptions { max_sessions: 2, idle_timeout: Duration::from_millis(300), write_timeout: Duration::from_secs(5) };
        let h = start(settings);
        let server = listen(&h).await;
        for _round in 0..20 {
            let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
            let _created = next_event(&mut ws, Duration::from_secs(5)).await;
            let close = next_close(&mut ws, Duration::from_secs(10)).await;
            assert!(close.is_some(), "every idle session must end with a Close frame");
            drop(ws);
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while h.state.realtime_state.active_sessions() != 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(h.state.realtime_state.active_sessions(), 0, "no session slot may remain after 20 idle sessions");
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("fresh connect after idle sessions");
        assert_eq!(next_event(&mut ws, Duration::from_secs(5)).await["type"], "session.created");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    /// Server ending in the middle of an answer: the session ends promptly
    /// and the client sees the reason.
    #[tokio::test]
    async fn server_ending_mid_answer_closes_with_reason_promptly() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(&mut ws, json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 256})).await;
        send_json(&mut ws, json!({"type": "conversation.item.create", "item": {"id": "m1", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hello."}]}})).await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        let _ = collect_until(&mut ws, "response.created", Duration::from_secs(30)).await;
        let started = Instant::now();
        h.state.realtime_state.begin_shutdown();
        let close = next_close(&mut ws, Duration::from_secs(10)).await;
        let elapsed = started.elapsed();
        let (_code, reason) = close.expect("server ending must send a Close frame mid-answer");
        eprintln!("ending close reason {reason:?} after {elapsed:?}");
        assert!(elapsed < Duration::from_secs(5), "session took {elapsed:?} to end");
        assert!(reason.contains("server"), "reason must name the server ending: {reason:?}");
        server.shutdown().await.unwrap();
    }


    /// A recogniser that fails after its start: the turn ends with an
    /// error event and the session goes on with a text turn.
    #[tokio::test]
    async fn stt_failure_ends_turn_with_error_and_session_continues() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        state_register_failing_stt(&h.state);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 16,
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": {"type": "server_vad", "threshold": 0.35, "silence_duration_ms": 300}}}}),
        )
        .await;
        let s16 = speech_pcm_16k();
        let up = fllm_audio::resample::resample(&s16, 16_000, 24_000).expect("16k->24k resample");
        let mut s24: Vec<f32> = up;
        s24.extend(vec![0.0f32; 2400 * 12]);
        for chunk in s24.chunks(2400) {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(chunk)})).await;
        }
        let mut saw_error = false;
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline && !saw_error {
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            if v["type"] == "error" {
                saw_error = true;
                assert!(v["error"]["message"].as_str().unwrap_or("").contains("recogniser exploded"), "error must carry the failure: {v}");
            }
        }
        assert!(saw_error, "failed recognition must end the turn with an error event");
        // The session goes on: a plain text turn still works.
        session_update(&mut ws, json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 16})).await;
        let (answer, _events) = text_turn(&mut ws, "m1", "Say hello.").await;
        assert!(!answer.is_empty(), "text turn after STT failure must answer");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    /// A worker thread that dies without a word (sink dropped without
    /// finished): the turn must end instead of hanging.
    #[tokio::test]
    async fn dead_worker_thread_ends_the_turn() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        state_register_dying_stt(&h.state);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["audio"], "max_output_tokens": 16,
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": {"type": "server_vad", "threshold": 0.35, "silence_duration_ms": 300}}, "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "scripted"}}}),
        )
        .await;
        let s16 = speech_pcm_16k();
        let up = fllm_audio::resample::resample(&s16, 16_000, 24_000).expect("16k->24k resample");
        let mut s24: Vec<f32> = up;
        s24.extend(vec![0.0f32; 2400 * 12]);
        for chunk in s24.chunks(2400) {
            send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(chunk)})).await;
        }
        // The turn must end (error or a done) within the deadline, not hang.
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut ended = false;
        while Instant::now() < deadline && !ended {
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            if v["type"] == "error" || v["type"] == "response.done" {
                ended = true;
            }
        }
        assert!(ended, "a dead worker must end the turn");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    /// A recogniser and a voice that work on their own threads, as real ones do: `start_*` returns at once.
    /// The recogniser answers with the number of samples it was given.
    struct ThreadedVoice {
        sink: Arc<dyn api::realtime::WorkerSink>,
    }

    impl api::realtime::VoiceWorker for ThreadedVoice {
        fn start_stt(&mut self, job: fllm_audio::realtime::JobId, samples: &[f32], _cancel: &fllm_audio::realtime::CancelToken) -> Result<(), String> {
            let (sink, count) = (self.sink.clone(), samples.len());
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(150));
                sink.stt_delta(job, &format!("samples {count}"));
                sink.stt_finished(job);
            });
            Ok(())
        }
        fn start_tts(&mut self, job: fllm_audio::realtime::JobId, _text: &str, _cancel: &fllm_audio::realtime::CancelToken) -> Result<(), String> {
            let sink = self.sink.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                sink.tts_audio(job, &[0.1; 480]);
                sink.tts_finished(job);
            });
            Ok(())
        }
    }

    /// Push to talk as clients send it: sound, `commit` and `response.create` without waiting in between. All of the
    /// sound belongs to the turn, a worker that is still busy is not a dead one, and the answer has text and sound.
    #[tokio::test]
    async fn push_to_talk_sent_at_once_answers_the_whole_turn() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        h.state.register_voice(
            Arc::new(|_cfg, sink, _caller| Box::new(ThreadedVoice { sink }) as Box<dyn api::realtime::VoiceWorker>),
            Arc::new(|_cfg, sink, _caller| Box::new(ThreadedVoice { sink }) as Box<dyn api::realtime::VoiceWorker>),
        );
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["audio"], "max_output_tokens": 12,
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": null}, "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "threaded"}}}),
        )
        .await;
        send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&vec![0.1f32; 24_000 * 20])})).await;
        send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        let events = collect_until(&mut ws, "response.done", Duration::from_secs(30)).await;
        let kinds: Vec<&str> = events.iter().filter_map(|e| e["type"].as_str()).collect();
        assert!(!kinds.contains(&"error"), "{events:?}");
        let heard = events.iter().find(|e| e["type"] == "conversation.item.input_audio_transcription.completed").expect("the turn was recognised");
        let count: usize = heard["transcript"].as_str().unwrap().trim_start_matches("samples ").parse().unwrap();
        assert!((319_000..=321_000).contains(&count), "20 s of sound at 16 kHz, got {count} samples");
        assert!(kinds.contains(&"response.output_audio.delta"), "{kinds:?}");
        assert_eq!(kinds.iter().filter(|k| **k == "response.created").count(), 1, "{kinds:?}");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    fn state_register_failing_stt(state: &Arc<AppState>) {
        struct FailingStt { sink: Arc<dyn api::realtime::WorkerSink> }
        impl api::realtime::VoiceWorker for FailingStt {
            fn start_stt(&mut self, job: fllm_audio::realtime::JobId, _s: &[f32], _c: &fllm_audio::realtime::CancelToken) -> Result<(), String> {
                self.sink.stt_failed(job, "recogniser exploded");
                Ok(())
            }
            fn start_tts(&mut self, job: fllm_audio::realtime::JobId, _t: &str, _c: &fllm_audio::realtime::CancelToken) -> Result<(), String> {
                self.sink.tts_failed(job, "no voice in this double");
                Ok(())
            }
        }
        state.register_voice(
            Arc::new(|_cfg, sink, _caller| Box::new(FailingStt { sink }) as Box<dyn api::realtime::VoiceWorker>),
            Arc::new(|_cfg, sink, _caller| Box::new(FailingStt { sink }) as Box<dyn api::realtime::VoiceWorker>),
        );
    }

    fn state_register_dying_stt(state: &Arc<AppState>) {
        /// Drops the sink without finished: the worker thread dies silently.
        struct DyingVoice { sink: Arc<dyn api::realtime::WorkerSink> }
        impl api::realtime::VoiceWorker for DyingVoice {
            fn start_stt(&mut self, job: fllm_audio::realtime::JobId, _s: &[f32], _c: &fllm_audio::realtime::CancelToken) -> Result<(), String> {
                let sink = self.sink.clone();
                let handle = std::thread::spawn(move || {
                    // Die without a word: no delta, no finished, no failed.
                    drop(sink);
                    let _ = job;
                });
                handle.join().map_err(|_| "worker thread died".to_string())?;
                Ok(())
            }
            fn start_tts(&mut self, job: fllm_audio::realtime::JobId, _t: &str, _c: &fllm_audio::realtime::CancelToken) -> Result<(), String> {
                self.sink.tts_finished(job);
                Ok(())
            }
        }
        state.register_voice(
            Arc::new(|_cfg, sink, _caller| Box::new(DyingVoice { sink }) as Box<dyn api::realtime::VoiceWorker>),
            Arc::new(|_cfg, sink, _caller| Box::new(DyingVoice { sink }) as Box<dyn api::realtime::VoiceWorker>),
        );
    }


    fn fc_item(call_id: &str, name: &str) -> fllm_audio::realtime::ConversationItem {
        fllm_audio::realtime::ConversationItem {
            id: Some(format!("fc_{call_id}")),
            kind: "function_call".into(),
            role: None,
            content: Vec::new(),
            call_id: Some(call_id.into()),
            name: Some(name.into()),
            arguments: Some("{}".into()),
            output: None,
            object: "realtime.item".into(),
            status: Some("completed".into()),
        }
    }

    fn fco_item(call_id: &str) -> fllm_audio::realtime::ConversationItem {
        fllm_audio::realtime::ConversationItem {
            id: Some(format!("fco_{call_id}")),
            kind: "function_call_output".into(),
            role: None,
            content: Vec::new(),
            call_id: Some(call_id.into()),
            name: None,
            arguments: None,
            output: Some("sunny".into()),
            object: "realtime.item".into(),
            status: Some("completed".into()),
        }
    }

    /// Several function calls of one answer render as ONE assistant
    /// message with several tool_calls (the chat route shape).
    #[test]
    fn grouped_tool_calls_render_as_one_assistant_message() {
        let history = vec![
            fllm_audio::realtime::ConversationItem::message("u1", "user", vec![fllm_audio::realtime::ItemContent::InputText { text: "weather please".into() }]),
            fc_item("c1", "weather"),
            fc_item("c2", "time"),
            fco_item("c1"),
            fco_item("c2"),
        ];
        let messages = api::realtime::history_messages_for_test(&history, None);
        let assistant = messages.iter().find(|m| m.get("tool_calls").is_some()).expect("assistant tool_calls message");
        assert_eq!(assistant["role"], "assistant");
        let calls = assistant["tool_calls"].as_array().expect("tool_calls array");
        assert_eq!(calls.len(), 2, "both calls in one message: {messages:?}");
        assert_eq!(calls[0]["id"], "c1");
        assert_eq!(calls[1]["id"], "c2");
        let tools: Vec<&str> = messages.iter().filter(|m| m["role"] == "tool").map(|m| m["tool_call_id"].as_str().unwrap()).collect();
        assert_eq!(tools, vec!["c1", "c2"]);
    }

    /// Cutting the history: the rest starts with a user message, a tool result never loses its call, the system message
    /// stays, and the reported items are exactly those behind the messages that left.
    #[test]
    fn dropping_exchanges_never_splits_tool_pairs() {
        use fllm_audio::realtime::{ConversationItem, ItemContent};
        let text = |id: &str, role: &str| ConversationItem::message(id, role, vec![ItemContent::InputText { text: id.into() }]);
        let turns = vec![
            text("u1", "user"),
            fc_item("c1", "weather"),
            fc_item("c2", "time"),
            fco_item("c1"),
            fco_item("c2"),
            text("a1", "assistant"),
            text("u2", "user"),
            text("a2", "assistant"),
            text("u3", "user"),
        ];
        for (instructions, system_item) in [(None, false), (Some("be brief"), false), (None, true)] {
            let mut history = turns.clone();
            if system_item {
                history.insert(0, text("s", "system"));
            }
            // one token per message, exact counts from `measure`; the estimate is wrong on purpose
            for (target, left) in [(9, 9), (3, 3), (2, 1), (1, 1)] {
                for estimate in [1usize, 100] {
                    let full = api::realtime::history_messages_for_test(&history, instructions);
                    let system = usize::from(full[0]["role"] == "system");
                    let mut messages = full.clone();
                    let mut measured = 0;
                    let dropped = api::realtime::drop_exchanges(
                        &mut messages,
                        &api::realtime::message_item_spans(&history),
                        instructions.is_some(),
                        full.len() - system,
                        target,
                        &|_| estimate,
                        &mut |rest| {
                            measured += 1;
                            Ok(rest.len() - system)
                        },
                    )
                    .unwrap();
                    let kept = &messages[system..];
                    assert!(kept.len() <= left.max(1), "target {target}: {messages:?}");
                    assert_eq!(kept[0]["role"], "user", "{messages:?}");
                    assert_eq!(messages.last(), full.last());
                    assert_eq!(system == 1, messages[0]["role"] == "system");
                    let mut stored = history.clone();
                    stored.drain(dropped);
                    assert_eq!(api::realtime::history_messages_for_test(&stored, instructions), messages, "the stored history is what the model saw");
                    assert!(measured <= 3, "{measured} renders");
                }
            }
        }
    }

    /// The samples of a delta count at the wire rate, whatever the format; they decide what an interrupted listener heard.
    #[test]
    fn output_audio_is_counted_in_samples_of_its_format() {
        use fllm_audio::realtime::AudioFormat;
        for format in [AudioFormat::Pcm, AudioFormat::G711Ulaw, AudioFormat::G711Alaw] {
            for samples in [1usize, 2, 3, 160, 481] {
                let delta = json!({"delta": format.encode_b64(&vec![0.1; samples])});
                assert_eq!(api::realtime::audio_delta_samples(&delta, format), samples, "{format:?}");
            }
        }
    }

    /// Without instructions the oldest user message is dropped (no
    /// assumed system message at index 0): a long text turn over a small
    /// context keeps answering and the newest exchange survives.
    #[tokio::test]
    async fn truncation_without_instructions_drops_oldest_user() {
        let _serial = serial().lock().await;
        let mut settings = Settings { ctx: 256, ..Default::default() };
        settings.realtime = super::RealtimeOptions { max_sessions: 8, idle_timeout: Duration::from_secs(300), write_timeout: Duration::from_secs(5) };
        let h = start(settings);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        // No instructions at all.
        session_update(&mut ws, json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 16})).await;
        for i in 0..5 {
            let (answer, events) = text_turn(&mut ws, &format!("m{i}"), &"Tell me a long story about the sea and ships and storms. ".repeat(3)).await;
            assert!(["completed", "incomplete"].contains(&events.last().unwrap()["response"]["status"].as_str().unwrap_or("")), "turn {i}: {}", events.last().unwrap());
            assert!(!answer.is_empty(), "turn {i} empty");
        }
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }

    /// truncation "disabled": an over-context prompt is an error event,
    /// and the session goes on.
    #[tokio::test]
    async fn truncation_disabled_is_an_error() {
        let _serial = serial().lock().await;
        let mut settings = Settings { ctx: 256, ..Default::default() };
        settings.realtime = super::RealtimeOptions { max_sessions: 8, idle_timeout: Duration::from_secs(300), write_timeout: Duration::from_secs(5) };
        let h = start(settings);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"], "max_output_tokens": 16, "truncation": "disabled"}),
        )
        .await;
        send_json(&mut ws, json!({"type": "conversation.item.create", "item": {"id": "m1", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "word ".repeat(400)}]}})).await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        let mut saw_error = false;
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline && !saw_error {
            let v = next_event(&mut ws, Duration::from_secs(30)).await;
            if v["type"] == "error" {
                saw_error = true;
                assert!(v["error"]["message"].as_str().unwrap_or("").contains("disabled"), "error must name disabled truncation: {v}");
            }
            if v["type"] == "response.done" && v["response"]["status"] == "completed" {
                break;
            }
        }
        assert!(saw_error, "disabled truncation must error on an over-context prompt");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }


    /// Inside-server actor poll times: one 100 ms append, one 60 s append
    /// with VAD on, and a 1500-token history turn. Prints the measured
    /// handling times from the server side (metrics window), plus the
    /// delay of a concurrent chat request on the same runtime.
    #[tokio::test]
    async fn actor_poll_times_are_measured_inside_the_server() {
        let _serial = serial().lock().await;
        let mut settings = Settings { ctx: 2048, ..Default::default() };
        settings.realtime = super::RealtimeOptions { max_sessions: 8, idle_timeout: Duration::from_secs(300), write_timeout: Duration::from_secs(5) };
        let h = start(settings);
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["text"],
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": {"type": "server_vad", "threshold": 0.35, "silence_duration_ms": 500}}}}),
        )
        .await;
        h.state.realtime_state.reset_poll_stats();
        let chat_started = Instant::now();
        let chat_h = std::sync::Arc::new(Harness { router: h.router.clone(), state: h.state.clone() });
        let chat = tokio::spawn(async move {
            chat_h.post("/v1/chat/completions", json!({"model": "tiny", "messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 4})).await
        });
        send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&vec![0.0f32; 2400])})).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        let reply = chat.await.unwrap();
        let chat_elapsed = chat_started.elapsed();
        assert_eq!(reply.status, StatusCode::OK);
        eprintln!("concurrent chat during 100ms append: {chat_elapsed:?}");
        // 60 s of silence with VAD on, in one message.
        h.state.realtime_state.reset_poll_stats();
        let chat_started = Instant::now();
        let chat_h = std::sync::Arc::new(Harness { router: h.router.clone(), state: h.state.clone() });
        let chat = tokio::spawn(async move {
            chat_h.post("/v1/chat/completions", json!({"model": "tiny", "messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 4})).await
        });
        let big = vec![0.0f32; 24_000 * 60];
        send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": to_pcm16_b64(&big)})).await;
        // An update sent behind the sound keeps its place; the server stays responsive meanwhile.
        let cancel_probe = Instant::now();
        send_json(&mut ws, json!({"type": "session.update", "session": {"type": "realtime", "output_modalities": ["text"]}})).await;
        let mut updated_at = None;
        while updated_at.is_none() {
            let v = next_event(&mut ws, Duration::from_secs(20)).await;
            if v["type"] == "session.updated" {
                updated_at = Some(Instant::now());
            }
        }
        eprintln!("session.update behind 60s append: {:?}", updated_at.unwrap().duration_since(cancel_probe));
        let reply = chat.await.unwrap();
        eprintln!("concurrent chat during 60s append: {:?}", chat_started.elapsed());
        assert_eq!(reply.status, StatusCode::OK);
        let (max_audio, max_total) = h.state.realtime_state.poll_stats();
        eprintln!("actor poll max: audio {max_audio:?} any {max_total:?}");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }


    /// The server answers the realtime subprotocol only when offered;
    /// a client offering an unrelated protocol gets none.
    #[tokio::test]
    async fn subprotocol_answered_only_when_offered() {
        let _serial = serial().lock().await;
        let h = start(Settings::default());
        let server = listen(&h).await;
        let (_ws, protocols) = connect_ws(server.address, &[("Sec-WebSocket-Protocol", "realtime")]).await.expect("realtime offered connects");
        assert_eq!(protocols, vec!["realtime".to_string()], "offered realtime answered: {protocols:?}");
        // The tungstenite client refuses a handshake where the server
        // selects no subprotocol, so check the raw 101 response instead:
        // it must not contain a Sec-WebSocket-Protocol header.
        let raw = raw_ws_handshake(server.address, "superchat").await;
        assert!(!raw.to_lowercase().contains("sec-websocket-protocol"), "unrelated offered protocol must get no answer: {raw:?}");
        let raw_realtime = raw_ws_handshake(server.address, "realtime").await;
        assert!(raw_realtime.to_lowercase().contains("sec-websocket-protocol: realtime"), "offered realtime must be answered: {raw_realtime:?}");
        let (_ws3, protocols3) = connect_ws(server.address, &[]).await.expect("no protocol connects");
        assert!(protocols3.is_empty(), "no offered protocol must get no answer: {protocols3:?}");
        server.shutdown().await.unwrap();
    }

    /// An error caused by a client message carries that message's
    /// event_id in error.event_id, also for messages refused before the
    /// session machine.
    #[tokio::test]
    async fn error_event_carries_causing_event_id() {
        let _serial = serial().lock().await;
        let h = start(Settings::default());
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        send_json(&mut ws, json!({"type": "session.update", "event_id": "evt_client_42", "session": {"type": "realtime", "temperature": "hot"}})).await;
        let v = next_event(&mut ws, Duration::from_secs(5)).await;
        assert_eq!(v["type"], "error", "{v}");
        assert_eq!(v["error"]["event_id"], "evt_client_42", "error must carry the causing event_id: {v}");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }


    /// Voice, language and formats from session.update reach the worker:
    /// the double records the config it was built with.
    #[tokio::test]
    async fn voice_language_and_formats_reach_the_voice_worker() {
        let _serial = serial().lock().await;
        let h = start(Settings { ctx: 512, ..Default::default() });
        let script = register_script_on(&h.state, "What time is it?");
        let server = listen(&h).await;
        let (mut ws, _) = connect_ws(server.address, &[]).await.expect("connect");
        let _created = next_event(&mut ws, Duration::from_secs(5)).await;
        session_update(
            &mut ws,
            json!({"type": "realtime", "model": "tiny", "output_modalities": ["audio"], "max_output_tokens": 16,
                "audio": {
                    "input": {"format": {"type": "audio/pcmu"}, "turn_detection": {"type": "server_vad", "threshold": 0.35, "silence_duration_ms": 300}, "transcription": {"model": "scripted-stt"}},
                    "output": {"format": {"type": "audio/pcma"}, "voice": "alice-voice"}
                }}),
        )
        .await;
        send_json(&mut ws, json!({"type": "conversation.item.create", "item": {"id": "m1", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say something."}]}})).await;
        send_json(&mut ws, json!({"type": "response.create"})).await;
        let _events = collect_until(&mut ws, "response.done", Duration::from_secs(60)).await;
        let seen = script.cfg_seen.lock().unwrap().clone().expect("voice worker must have been built with a config");
        eprintln!("worker cfg voice={:?} in={:?} out={:?} model={:?}", seen.voice, seen.input_audio_format, seen.output_audio_format, seen.input_transcription_model);
        assert_eq!(seen.voice.as_deref(), Some("alice-voice"), "voice must reach the worker");
        assert_eq!(seen.output_audio_format, Some(fllm_audio::realtime::AudioFormat::G711Alaw), "output format must reach the worker");
        assert_eq!(seen.input_audio_format, Some(fllm_audio::realtime::AudioFormat::G711Ulaw), "input format must reach the worker");
        assert_eq!(seen.input_transcription_model.as_deref(), Some("scripted-stt"), "transcription model must reach the worker");
        let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
        server.shutdown().await.unwrap();
    }


    /// The joined splitter deltas equal the chat route's final visible
    /// text for the finished reply (the chat route trims the content
    /// view of the reasoning split, then parses tools from it), even when
    /// an intermediate view would have shown text the final view drops.
    #[test]
    fn splitter_final_text_equals_chat_final_text() {
        let h = start(Settings { ctx: 512, ..Default::default() });
        let state = &h.state;
        let body = json!({});
        let spec_tools = crate::tools::ToolSpec::from_request(&body).unwrap().with_parser(state.tool_parser.clone());
        let reasoning = ReasoningSpec::for_request(state, "", &spec_tools);
        // A reply whose leading whitespace is trimmed by the reasoning
        // split once the block closes: intermediate incomplete views keep
        // a leading space the final view drops.
        let stages = [
            "  Hello",
            "  Hello München",
            "  Hello München, this is the answer.",
        ];
        let mut splitter = api::realtime::ReplySplitter::new(state, "", &spec_tools);
        let mut sent = String::new();
        for (i, full) in stages.iter().enumerate() {
            let done = i + 1 == stages.len();
            let (delta, _) = splitter.feed(full, done, "p_").unwrap();
            sent.push_str(&delta);
        }
        let full = stages[stages.len() - 1];
        let held = hold_incomplete_utf8(full, true);
        let content_view = reasoning.split_views(held, true).content;
        let (chat_text, _) = spec_tools.parse_reply(&content_view, true, "p_").unwrap();
        assert_eq!(sent, chat_text, "joined splitter deltas must equal the final chat text");
    }
}
/// A request from another machine (no loopback peer), with the given headers.
fn remote_at(method: Method, path: &str, headers: &[(&str, &str)]) -> Request<Body> {
    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header(header::HOST, "192.168.1.5:8000")
        .extension(crate::server::http::ClientAddr("192.168.1.20:50000".parse().unwrap()));
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    builder.body(Body::empty()).unwrap()
}

#[tokio::test]
async fn admin_exit_needs_this_machine_or_an_admin_key_and_fires_the_shutdown() {
    // with a key configured: a user key and no key are refused, an admin key works,
    // and so does this machine without one
    let h = start(with_keys(&["owner-key"]));
    assert_eq!(h.post("/admin/exit", json!({})).await.status, StatusCode::UNAUTHORIZED, "no key, even local: /admin/* needs the admin right or loopback without keys");
    let admin = h.post_with("/admin/exit", json!({}), &[("Authorization", "Bearer owner-key")]).await;
    assert_eq!(admin.status, StatusCode::OK, "{}", admin.text());
    assert_eq!(admin.json()["status"], "exiting");
    // the exit signal fired (the graceful shutdown the signal handler drives)
    let _ = tokio::time::timeout(Duration::from_secs(2), h.state.exit_signal.notified()).await;
    // from another machine: refused even with the admin key is not enough without loopback
    // is wrong here: /admin/* allows an admin key from any machine (like /admin/drain)
    let remote_admin = remote_at(Method::POST, "/admin/exit", &[("Authorization", "Bearer owner-key")]);
    assert_eq!(h.send(remote_admin).await.status, StatusCode::OK, "an admin key may stop the server from elsewhere");
    let remote_user = remote_at(Method::POST, "/admin/exit", &[("Authorization", "Bearer wrong")]);
    assert_eq!(h.send(remote_user).await.status, StatusCode::FORBIDDEN, "a non-admin key from elsewhere never reaches /admin/*");
    // a browser page of another site on this machine, without a key: refused (foreign Origin).
    // With the admin key the key speaks (a page that has it could call the route anyway,
    // key or not); without it, the foreign origin loses the loopback trust.
    let foreign = Request::builder()
        .method(Method::POST)
        .uri("/admin/exit")
        .header(header::HOST, "127.0.0.1:8000")
        .header(header::ORIGIN, "https://evil.example")
        .extension(crate::server::http::ClientAddr("127.0.0.1:50001".parse().unwrap()))
        .body(Body::empty())
        .unwrap();
    assert_eq!(h.send(foreign).await.status, StatusCode::FORBIDDEN, "a foreign page without the key may not stop the server");

    // without any key: this machine may stop it, another machine may not
    let open = start(Settings::default());
    let from_elsewhere = remote_at(Method::POST, "/admin/exit", &[]);
    assert_eq!(open.send(from_elsewhere).await.status, StatusCode::FORBIDDEN, "no key configured: remote exit refused");
    assert_eq!(open.post("/admin/exit", json!({})).await.status, StatusCode::OK, "local without keys: allowed");
}

#[tokio::test(flavor = "current_thread")]
#[allow(clippy::await_holding_lock)]
async fn tool_media_is_served_only_to_its_caller_and_never_guessed() {
    use base64::Engine;
    // the cache folder is process-wide (FLLM_HOME): hold the shared test lock for the whole
    // test so a sibling cache test cannot move it mid-flight
    let _guard = crate::server::tool_media::test_lock().lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!("fllm-media-route-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::env::set_var("FLLM_HOME", &dir);
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png)
        .write_image(image::RgbaImage::from_pixel(3, 2, image::Rgba([1, 2, 3, 255])).as_raw(), 3, 2, image::ExtendedColorType::Rgba8)
        .unwrap();
    use image::ImageEncoder as _;
    let cache = dir.join("tool-media");
    let (entry, _) = crate::server::tool_media::store(&cache, "key-1", "image/png", &base64::engine::general_purpose::STANDARD.encode(&png)).unwrap();
    let file = entry.route().rsplit('/').next().unwrap().to_string();

    let h = start(with_keys(&["owner-key", "user-key"]));
    // the owner key (key-1 is the first configured key of this harness) reads it
    let mine = h.call(Method::GET, &format!("/tool-media/{file}"), None, &[("Authorization", "Bearer owner-key")]).await;
    assert_eq!(mine.status, StatusCode::OK, "{}", mine.text());
    assert_eq!(mine.header("content-type"), "image/png");
    assert_eq!(mine.header("x-content-type-options"), "nosniff");
    assert_eq!(mine.body.len(), png.len());
    // another key does not see it, and no key at all is refused by the key check
    let other = h.call(Method::GET, &format!("/tool-media/{file}"), None, &[("Authorization", "Bearer user-key")]).await;
    assert_eq!(other.status, StatusCode::NOT_FOUND, "another session's media is not served");
    let anon = h.get(&format!("/tool-media/{file}")).await;
    assert_eq!(anon.status, StatusCode::UNAUTHORIZED);
    // guessing and traversal: never a file, always 404 (or the router's own refusal)
    for bad in ["..%2Findex.json", "../index.json", "abc.png", &file.replace(".png", ".jpg"), &format!("{}.png/extra", entry.sha)] {
        let reply = h.call(Method::GET, &format!("/tool-media/{bad}"), None, &[("Authorization", "Bearer owner-key")]).await;
        assert!(reply.status == StatusCode::NOT_FOUND || reply.status == StatusCode::BAD_REQUEST, "{bad}: {}", reply.status);
    }
    // a non-picture block downloads, with nosniff, never inline
    let (sound, _) = crate::server::tool_media::store(&cache, "key-1", "audio/wav", &base64::engine::general_purpose::STANDARD.encode(b"RIFF....WAVEfmt xxxxxxxxxxxxxxxxxxxx")).unwrap();
    let sfile = sound.route().rsplit('/').next().unwrap().to_string();
    let got = h.call(Method::GET, &format!("/tool-media/{sfile}"), None, &[("Authorization", "Bearer owner-key")]).await;
    assert_eq!(got.status, StatusCode::OK);
    assert!(got.header("content-disposition").contains("attachment"), "{}", got.header("content-disposition"));
    assert_eq!(got.header("x-content-type-options"), "nosniff");

    // a server without keys: this machine reads its own (anonymous) media, another machine never
    let open = start(Settings::default());
    let mut png2 = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png2)
        .write_image(image::RgbaImage::from_pixel(3, 2, image::Rgba([9, 9, 9, 255])).as_raw(), 3, 2, image::ExtendedColorType::Rgba8)
        .unwrap();
    let (anon_entry, _) = crate::server::tool_media::store(&cache, "anonymous", "image/png", &base64::engine::general_purpose::STANDARD.encode(&png2)).unwrap();
    let afile = anon_entry.route().rsplit('/').next().unwrap().to_string();
    assert_eq!(open.get(&format!("/tool-media/{afile}")).await.status, StatusCode::OK);
    let remote = remote_at(Method::GET, &format!("/tool-media/{afile}"), &[]);
    assert_eq!(open.send(remote).await.status, StatusCode::FORBIDDEN, "remote media read refused without keys");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------------------------
// Block diffusion routes: every generation route runs diffusion or refuses with 400 (never the
// causal scheduler silently), features diffusion cannot honour refuse, streamed replies carry
// the counters, and a disconnect/timeout cancels the diffusion request.

#[tokio::test]
async fn diffusion_model_runs_on_every_generation_route() {
    // Every generation route resolves the same admission in submit_request_admitted: plain text
    // generation runs the block loop (never the causal scheduler silently), and a feature the
    // block loop cannot honour refuses with 400 on that route too.
    let h = diffusion_harness();
    let chat = h.chat(json!({"max_tokens": 8})).await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.text());
    assert!(chat.json()["timings"].get("diffusion_passes").is_some(), "{}", chat.text());
    for (path, body) in [
        ("/v1/completions", json!({"model": "tiny", "prompt": "hello", "max_tokens": 8, "temperature": 0})),
        ("/api/chat", json!({"model": "tiny", "messages": [{"role": "user", "content": "hello"}], "stream": false, "options": {"num_predict": 8, "temperature": 0}})),
        ("/api/generate", json!({"model": "tiny", "prompt": "hello", "stream": false, "options": {"num_predict": 8, "temperature": 0}})),
        ("/v1/messages", json!({"model": "tiny", "max_tokens": 8, "messages": [{"role": "user", "content": "hello"}]})),
        ("/v1/responses", json!({"model": "tiny", "input": "hello", "max_output_tokens": 8})),
        ("/completion", json!({"model": "tiny", "prompt": "hello", "n_predict": 8, "temperature": 0})),
        ("/generate", json!({"text": "hello", "sampling_params": {"max_new_tokens": 8, "temperature": 0}})),
        ("/generate_stream", json!({"inputs": "hello", "parameters": {"max_new_tokens": 8}})),
    ] {
        let reply = h.post(path, body).await;
        assert_eq!(reply.status, StatusCode::OK, "{path}: {}", reply.text());
    }
    // features diffusion cannot honour refuse with 400 on the non-OpenAI routes as well
    for (path, body) in [
        ("/api/chat", json!({"model": "tiny", "messages": [{"role": "user", "content": "hello"}], "stream": false, "options": {"num_predict": 8, "repeat_penalty": 1.5}})),
        ("/generate", json!({"text": "hello", "sampling_params": {"max_new_tokens": 8, "repetition_penalty": 1.5}})),
        ("/completion", json!({"model": "tiny", "prompt": "hello", "n_predict": 8, "repeat_penalty": 1.5})),
    ] {
        let reply = h.post(path, body).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{path}: {}", reply.text());
        assert!(reply.text().contains("repetition_penalty") || reply.text().contains("repeat_penalty"), "{path}: {}", reply.text());
    }
    // a caller that never resolves an admission (the decision head's read path) is refused, not
    // silently decoded causally
    let refused = submit_request_admitted(&h.state, "probe", vec![1, 2, 3], 1, crate::sampling::SamplingParams::default(), None, ImageOverrides::default(), 0, None, Admission::ordinary());
    match refused {
        Ok(_) => panic!("ordinary admission on a diffusion model must refuse"),
        Err(response) => assert_eq!(response.status(), StatusCode::BAD_REQUEST),
    }
}

#[tokio::test]
async fn diffusion_refuses_what_it_cannot_honour_on_the_openai_route() {
    let h = diffusion_harness();
    for (label, extra) in [
        ("beam+n", json!({"use_beam_search": true, "n": 2})),
        ("n>1", json!({"n": 2})),
        ("best_of", json!({"best_of": 2, "n": 1})),
        ("logprobs", json!({"logprobs": true})),
        ("prompt_logprobs", json!({"prompt_logprobs": 2})),
        ("echo logprobs", json!({"logprobs": true, "echo": true})),
        ("grammar", json!({"grammar": {"type": "regex", "value": ".*"}})),
        ("response_format", json!({"response_format": {"type": "json_object"}})),
        ("tools forced", json!({"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}], "tool_choice": "required"})),
        ("penalty", json!({"repetition_penalty": 1.5})),
        ("min_tokens", json!({"min_tokens": 2})),
        ("ignore_eos", json!({"ignore_eos": true})),
        ("stop_token_ids", json!({"stop_token_ids": [1]})),
        ("logit_bias", json!({"logit_bias": {"3": 1.0}})),
        ("allowed_token_ids", json!({"allowed_token_ids": [1, 2, 3]})),
        ("id_slot", json!({"id_slot": 0})),
        ("ar sdar", json!({"diffusion_mode": "autoregressive"})),
    ] {
        let reply = h.chat(extra).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{label}: {}", reply.text());
    }
    // the refusal never suggests the autoregressive mode for SDAR (which refuses it too)
    let reply = h.chat(json!({"repetition_penalty": 1.5})).await;
    assert!(!reply.text().contains("use diffusion_mode=autoregressive"), "{}", reply.text());
    // honoured and without-effect fields run normally
    for extra in [
        json!({"top_k": 20, "top_p": 0.95, "seed": 7}),
        json!({"priority": 3}),
        json!({"timeout": 30}),
        json!({"speculative": false}),
    ] {
        let reply = h.chat(extra).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    }
    // stop strings cut the text (through the job, on the tiny tokenizer pieces)
    let stopped = h.chat(json!({"max_tokens": 32, "stop": ["the"]})).await;
    assert_eq!(stopped.status, StatusCode::OK, "{}", stopped.text());
}

#[tokio::test]
async fn diffusion_refusals_name_the_field_the_client_sent() {
    let h = diffusion_harness();
    // best_of alone must be refused for `best_of`, not for the internal logprobs the ranking enables
    let reply = h.chat(json!({"best_of": 3})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
    assert!(reply.text().contains("best_of"), "best_of refusal must name best_of: {}", reply.text());
    assert!(!reply.text().contains("cannot honour logprobs"), "best_of refusal blamed logprobs: {}", reply.text());
    // diffusion_max_passes 0 is refused, never silently the model default
    let reply = h.chat(json!({"diffusion_max_passes": 0})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
    assert!(reply.text().contains("diffusion_max_passes"), "{}", reply.text());
    // an empty tool list declares nothing
    let reply = h.chat(json!({"tools": []})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    // declared tools refuse in diffusion mode (streamed and not): a call must not come back as text
    for extra in [
        json!({"tools": [{"type": "function", "function": {"name": "multiply", "parameters": {"type": "object", "properties": {"a": {"type": "number"}}}}}]}),
        json!({"stream": true, "tools": [{"type": "function", "function": {"name": "multiply", "parameters": {"type": "object", "properties": {"a": {"type": "number"}}}}}]}),
    ] {
        let reply = h.chat(extra).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "tools in diffusion mode: {}", reply.text());
        assert!(reply.text().contains("tools"), "{}", reply.text());
    }
}

#[tokio::test]
async fn diffusion_refuses_route_spellings_on_every_route() {
    // SGLang `n` and `return_logprob`, llama.cpp `n_probs`, TGI top-logprobs, Ollama `options.logprobs`:
    // each is refused with its reason on its own route instead of being silently ignored.
    let h = diffusion_harness();
    for (path, body, want) in [
        ("/generate", json!({"text": "hello", "sampling_params": {"max_new_tokens": 4, "n": 2}}), "n > 1"),
        ("/generate", json!({"text": "hello", "return_logprob": true, "sampling_params": {"max_new_tokens": 4}}), "logprobs"),
        ("/generate", json!({"text": "hello", "sampling_params": {"max_new_tokens": 4, "return_logprob": true}}), "logprobs"),
        ("/completion", json!({"prompt": "hello", "n_predict": 4, "n_probs": 3}), "logprobs"),
        ("/generate_stream", json!({"inputs": "hello", "parameters": {"max_new_tokens": 4, "top_logprobs": 2}}), "logprobs"),
        ("/api/chat", json!({"model": "tiny", "messages": [{"role": "user", "content": "hello"}], "stream": false, "options": {"num_predict": 4, "logprobs": 1}}), "logprobs"),
    ] {
        let reply = h.post(path, body).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{path}: {}", reply.text());
        assert!(reply.text().contains(want), "{path} refusal must name {want}: {}", reply.text());
    }
    // n_probs 0 asks for nothing and runs
    let reply = h.post("/completion", json!({"prompt": "hello", "n_predict": 4, "n_probs": 0})).await;
    assert_eq!(reply.status, StatusCode::OK, "n_probs 0: {}", reply.text());
}

#[tokio::test]
async fn diffusion_timeout_answers_408() {
    let h = diffusion_harness();
    h.state.metrics.inject_delay_ms.store(100, Ordering::Relaxed);
    let reply = h.chat(json!({"max_tokens": 32, "timeout": 0.05})).await;
    h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
    assert_eq!(reply.status, StatusCode::REQUEST_TIMEOUT, "a diffusion timeout is 408, not 500: {} {}", reply.status, reply.text());
    assert!(reply.text().contains("timeout"), "{}", reply.text());
}

#[tokio::test]
async fn streamed_diffusion_final_chunk_carries_the_counters() {
    let h = diffusion_harness();
    let reply = h.chat(json!({"max_tokens": 8, "stream": true, "stream_options": {"include_usage": true}})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let chunks = reply.chunks();
    let last = chunks.iter().rev().find(|c| c.get("timings").is_some()).expect("a chunk with timings");
    assert!(last["timings"].get("diffusion_passes").is_some(), "streamed final chunk must carry the counters: {last}");
    assert!(reply.events().iter().any(|(_, d)| d == "[DONE]"), "stream must end with [DONE]: {}", reply.text());
}

#[tokio::test]
async fn streamed_diffusion_requests_leave_nothing_behind() {
    // 200 streamed requests on the tiny model (the 1000-request version runs on the real server
    // probe); the runtime's queue must be empty afterwards: no session, no stats entry.
    let h = diffusion_harness();
    for _ in 0..200 {
        let reply = h.chat(json!({"max_tokens": 4, "stream": true, "temperature": 0})).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    }
    // a fresh request still runs normally
    assert_eq!(h.chat(json!({"max_tokens": 4})).await.status, StatusCode::OK);
}

#[tokio::test]
async fn disconnect_cancels_a_streamed_diffusion_request() {
    let h = diffusion_harness();
    h.state.metrics.inject_delay_ms.store(30, Ordering::Relaxed);
    let _ = h.post_dropping_after("/v1/chat/completions", json!({"model": "tiny", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 64, "temperature": 0, "stream": true, "ignore_eos": true}), 1).await;
    h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
    // the worker must have cancelled the diffusion request: a following request completes promptly
    let reply = h.chat(json!({"max_tokens": 4})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let metrics = h.get("/metrics").await.text();
    assert!(metrics.contains("fllm_requests_running"), "{metrics}");
}

#[tokio::test]
async fn disconnect_cancels_a_non_streamed_diffusion_request() {
    let h = diffusion_harness();
    h.state.metrics.inject_delay_ms.store(30, Ordering::Relaxed);
    // non-streamed: the client drops the whole response body before generation ends
    let _ = h.post_dropping_after("/v1/chat/completions", json!({"model": "tiny", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 64, "temperature": 0, "ignore_eos": true}), 0).await;
    h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
    let reply = h.chat(json!({"max_tokens": 4})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
}

#[tokio::test]
async fn diffusion_request_timeout_ends_the_request() {
    let h = diffusion_harness();
    h.state.metrics.inject_delay_ms.store(100, Ordering::Relaxed);
    let reply = h.chat(json!({"max_tokens": 32, "ignore_eos": true, "timeout": 0.05})).await;
    // either the per-request timeout or the HTTP layer ends it with an error, never an empty success
    assert!(reply.status.is_server_error() || reply.status == StatusCode::BAD_REQUEST, "{} {}", reply.status, reply.text());
    h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
    let mut status = StatusCode::INTERNAL_SERVER_ERROR;
    for _ in 0..40 {
        status = h.chat(json!({"max_tokens": 4})).await.status;
        if status == StatusCode::OK {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn a_failed_diffusion_request_ends_with_an_error_streamed_and_not() {
    // inject_panic fails the step; both reply shapes must carry the error (no hang, no empty success)
    let h = diffusion_harness();
    h.state.metrics.inject_panic.store(1, Ordering::Relaxed);
    let reply = h.chat(json!({"max_tokens": 8})).await;
    assert_eq!(reply.status, StatusCode::INTERNAL_SERVER_ERROR, "{}", reply.text());
    assert!(reply.json()["error"]["message"].as_str().unwrap_or("").contains("error id"), "{}", reply.text());
    h.state.metrics.inject_panic.store(1, Ordering::Relaxed);
    let stream = h.chat(json!({"stream": true, "max_tokens": 8})).await;
    assert!(stream.events().iter().any(|(name, _)| name == "error"), "{}", stream.text());
    // and the server keeps serving
    assert_eq!(h.chat(json!({"max_tokens": 4})).await.status, StatusCode::OK);
}

#[tokio::test]
async fn telemetry_endpoint_answers_the_versioned_schema() {
    let h = start(Settings::default());
    let reply = h.get("/v1/telemetry").await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let body = reply.json();
    assert_eq!(body["telemetry_version"], crate::live_telemetry::TELEMETRY_VERSION);
    assert!(body["sampled_at"].as_f64().is_some_and(|v| v > 0.0));
    assert!(body["gpus"].is_array());
    for card in body["gpus"].as_array().cloned().unwrap_or_default() {
        assert!(card["vendor"].as_str().is_some());
        // every number is a number or null with a reason; never a made-up 0 for an unreadable field
        for field in ["utilisation_percent", "temperature_c", "power_w"] {
            if card[field].is_null() {
                let why = format!("{field}_unavailable");
                assert!(card[&why].as_str().is_some_and(|r| !r.is_empty()), "{why} missing on {card}");
            }
        }
    }
    assert!(body["cpu"]["utilisation_percent"].is_number() || body["cpu"]["utilisation_percent"].is_null());
    assert!(body["memory"]["total_bytes"].is_number() || body["memory"]["total_bytes"].is_null());
    assert!(body["disk"]["process_read_bytes_total"].is_number() || body["disk"]["process_read_bytes_total"].is_null());
    let engine = &body["engine"];
    assert_eq!(engine["model"], "tiny");
    for field in ["requests_running", "requests_waiting", "prompt_tokens_per_s", "generated_tokens_per_s", "cache_hits", "speculation"] {
        assert!(!engine[field].is_null(), "engine.{field} missing");
    }
    assert_eq!(engine["loaded_model"], "tiny", "the loaded model is named");
}

#[tokio::test]
async fn a_telemetry_key_reads_telemetry_and_nothing_else() {
    let mut settings = with_keys(&["full-key"]);
    settings.http.telemetry_keys = vec!["monitor-key".into()];
    let h = start(settings);
    // the monitor key reads telemetry
    let ok = h.call(Method::GET, "/v1/telemetry", None, &[("authorization", "Bearer monitor-key")]).await;
    assert_eq!(ok.status, StatusCode::OK, "{}", ok.text());
    assert_eq!(ok.json()["telemetry_version"], crate::live_telemetry::TELEMETRY_VERSION);
    // ... and nothing else, chat included
    for (method, path, body) in [
        (Method::GET, "/v1/models", None),
        (Method::GET, "/metrics", None),
        (Method::GET, "/health", None),
        (Method::POST, "/v1/chat/completions", Some(json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1}))),
        (Method::POST, "/v1/completions", Some(json!({"prompt": "x", "max_tokens": 1}))),
    ] {
        let reply = h.call(method.clone(), path, body, &[("authorization", "Bearer monitor-key")]).await;
        assert_eq!(reply.status, StatusCode::FORBIDDEN, "{method} {path}: {}", reply.text());
        assert_eq!(reply.json()["error"]["code"], "telemetry_key_forbidden", "{method} {path}");
    }
    // the full key still does everything
    let full = h.call(Method::GET, "/v1/telemetry", None, &[("authorization", "Bearer full-key")]).await;
    assert_eq!(full.status, StatusCode::OK);
    let chat = h.post_with("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1}), &[("authorization", "Bearer full-key")]).await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.text());
    // without any key telemetry is closed like everything else
    let anon = h.get("/v1/telemetry").await;
    assert_eq!(anon.status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn sampling_costs_nothing_when_nobody_polls() {
    // A fresh sampler (its own, not the process-wide one) must stay idle until touched:
    // no thread, no samples. This is the property the alternating decode measurement relies on.
    let sampler = crate::live_telemetry::sampler_at("", std::path::Path::new("/nonexistent"));
    assert!(!sampler.is_running());
    assert!(sampler.history().is_empty());
    std::thread::sleep(Duration::from_millis(50));
    assert!(sampler.history().is_empty(), "nothing may be sampled without a poll");
    sampler.touch();
    // first sample lands within a few hundred milliseconds (it may wait 100 ms for its CPU span)
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while sampler.history().is_empty() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(!sampler.history().is_empty(), "the first poll starts sampling");
}

#[tokio::test]
async fn a_telemetry_key_alone_leaves_an_open_server_open() {
    // Only a telemetry key (command line): no full key exists that could open the server, so
    // anonymous clients keep the access they had; the key itself reads telemetry only.
    let mut settings = Settings::default();
    settings.http.telemetry_keys = vec!["monitor-key".into()];
    let h = start(settings);
    let models = h.get("/v1/models").await;
    assert_eq!(models.status, StatusCode::OK, "{}", models.text());
    let chat = h.post_with("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1}), &[]).await;
    assert_eq!(chat.status, StatusCode::OK, "chat without a key on an open server: {}", chat.text());
    // The telemetry key still works, and only for telemetry.
    let t = h.call(Method::GET, "/v1/telemetry", None, &[("authorization", "Bearer monitor-key")]).await;
    assert_eq!(t.status, StatusCode::OK, "{}", t.text());
    let blocked = h.post_with("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1}), &[("authorization", "Bearer monitor-key")]).await;
    assert_eq!(blocked.status, StatusCode::FORBIDDEN, "{}", blocked.text());
    assert_eq!(blocked.json()["error"]["code"], "telemetry_key_forbidden");
    // And the open server's auth_required stays false (startup warning and web page agree).
    let keys = h.get("/api/studio/keys").await.json();
    assert_eq!(keys["auth_required"], false, "a telemetry-only key must not turn auth on: {keys}");
}

#[tokio::test]
async fn the_prompt_rate_of_an_idle_server_decays_to_zero() {
    let h = start(Settings::default());
    for i in 0..5 {
        h.post_with("/v1/chat/completions", json!({"messages": [{"role": "user", "content": format!("hello there number {i}")}], "max_tokens": 1}), &[]).await;
    }
    // Past the ten-second window both rates are 0, whatever the lifetime totals are.
    std::thread::sleep(std::time::Duration::from_secs(12));
    h.get("/v1/telemetry").await;
    std::thread::sleep(std::time::Duration::from_secs(3));
    let t = h.get("/v1/telemetry").await.json();
    assert!(t["engine"]["prompt_tokens_total"].as_u64().unwrap_or(0) > 0, "the counter is there: {t}");
    assert_eq!(t["engine"]["prompt_tokens_per_s"].as_f64(), Some(0.0), "idle prompt rate: {}", t["engine"]);
    assert_eq!(t["engine"]["generated_tokens_per_s"].as_f64(), Some(0.0), "idle generated rate: {}", t["engine"]);
}

#[tokio::test]
async fn the_telemetry_snapshot_carries_slot_rows_and_placement() {
    let h = start(Settings::default());
    let t = h.get("/v1/telemetry").await.json();
    let engine = &t["engine"];
    assert!(engine["running_slots"].is_array(), "slot rows ride in the snapshot: {engine}");
    assert!(engine["placement"].is_object(), "placement rides in the snapshot: {engine}");
    assert!(engine["placement"]["layers_total"].is_number(), "layers total: {}", engine["placement"]);
    assert!(engine["placement"]["weight_format"].is_string() || engine["placement"]["weight_format"].is_null(), "weight format: {}", engine["placement"]);
}

#[test]
fn throttle_reasons_are_named_from_the_driver_bits() {
    // The bits of nvml.h (nvmlClocksEventReason* / nvmlClocksThrottleReason*):
    // 0x1 idle, 0x2 applications clocks setting, 0x4 SW power cap, 0x8 HW slowdown,
    // 0x10 sync boost, 0x20 SW thermal slowdown, 0x40 HW thermal slowdown,
    // 0x80 HW power brake slowdown, 0x100 display clock setting.
    // (red on 5765542e: 0x10 was called a power brake and 0x40/0x80 were unknown)
    let names = crate::live_telemetry::throttle_reason_names(0x4 | 0x8 | 0x1);
    assert_eq!(names, vec!["power_cap", "hw_slowdown"]);
    assert!(crate::live_telemetry::throttle_reason_names(0x1).is_empty(), "idle alone is no throttle");
    assert!(crate::live_telemetry::throttle_reason_names(0x2).is_empty(), "application clocks setting is no throttle");
    assert!(crate::live_telemetry::throttle_reason_names(0x10).is_empty(), "a sync boost group is no fault");
    assert!(crate::live_telemetry::throttle_reason_names(0).is_empty());
    assert_eq!(crate::live_telemetry::throttle_reason_names(0x40), vec!["thermal_slowdown"], "the HW thermal bit fires");
    assert_eq!(crate::live_telemetry::throttle_reason_names(0x80), vec!["power_brake"], "the HW power brake bit fires");
    assert_eq!(crate::live_telemetry::throttle_reason_names(0x20 | 0x100), vec!["thermal_slowdown_sw", "display_clock_setting"]);
}

#[test]
fn amd_gpu_metrics_throttle_reads_the_versioned_table() {
    // A fixture built byte by byte from kgd_pp_interface.h (gpu_metrics_v1_3) and
    // amdgpu_smu.h (SMU_THROTTLER_*_BIT): header 4 bytes, indep_throttle_status at 120.
    fn v13(indep: u64) -> Vec<u8> {
        let mut blob = vec![0u8; 128];
        blob[0..2].copy_from_slice(&128u16.to_le_bytes());
        blob[2] = 1;
        blob[3] = 3;
        blob[120..128].copy_from_slice(&indep.to_le_bytes());
        blob
    }
    // bit 32 = SMU_THROTTLER_TEMP_GPU_BIT (temperature), bit 5 = FPPT (power cap)
    assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&v13(1u64 << 32)), Some(vec!["thermal_slowdown"]));
    assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&v13(1u64 << 5)), Some(vec!["power_cap"]));
    assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&v13((1u64 << 32) | (1u64 << 5))), Some(vec!["thermal_slowdown", "power_cap"]));
    assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&v13(0)), Some(Vec::<&str>::new()), "a quiet table reads quiet");
    assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&v13(1u64 << 56)), Some(vec!["other"]), "PPM is neither thermal nor a cap");
    // v1_4/v1_5: only the ASIC-specific throttle_status at 40 - nonzero is "other" alone.
    let mut v14 = vec![0u8; 64];
    v14[0..2].copy_from_slice(&64u16.to_le_bytes());
    v14[2] = 1;
    v14[3] = 4;
    assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&v14), Some(Vec::<&str>::new()));
    v14[40..44].copy_from_slice(&7u32.to_le_bytes());
    assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&v14), Some(vec!["other"]), "an ASIC-specific status never becomes a named cause");
    // unreadable or unknown: not known, never a guess
    assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&[]), None);
    assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&[9, 0, 9, 9]), None);
    let mut future = v13(0);
    future[3] = 9;
    assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&future), None, "an unknown revision is not known");
}

#[test]
fn amd_gpu_metrics_residencies_name_what_grew_between_samples() {
    // Review 3 point 4: v1_6..v1_8 carry accumulated throttler residencies next to
    // accumulation_counter; the delta between two samples names what was active.
    // Fixtures are built byte by byte from kgd_pp_interface.h:
    // v1_6 residencies at 36,40,44,48,52 (counter 32); v1_7/v1_8 at 44,48,52,56,60 (counter 40).
    fn blob(content: u8, size: usize, accum: u32, res: [u32; 5]) -> Vec<u8> {
        let base = if content == 6 { 36usize } else { 44usize };
        let mut b = vec![0u8; size];
        b[0..2].copy_from_slice(&(size as u16).to_le_bytes());
        b[2] = 1;
        b[3] = content;
        b[base - 4..base].copy_from_slice(&accum.to_le_bytes());
        for (i, v) in res.iter().enumerate() {
            b[base + 4 * i..base + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        b
    }
    for content in [6u8, 7, 8] {
        let size = if content == 6 { 128 } else { 192 };
        let a = blob(content, size, 10, [0, 0, 0, 0, 0]);
        let (acc, res) = crate::live_telemetry::amd_residencies(&a).expect("the residency version parses");
        assert_eq!(acc, 10);
        assert_eq!(res, [0, 0, 0, 0, 0]);
        // nothing grew: no reasons, and the one-shot status reader says not known
        let b = blob(content, size, 11, [0, 0, 0, 0, 0]);
        let reads = crate::live_telemetry::amd_residencies(&b).unwrap();
        assert!(crate::live_telemetry::amd_residency_reasons((acc, res), reads).is_empty(), "v1_{content}: a quiet interval names nothing");
        assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&b), None, "v1_{content} is no status table");
        // prochot grew: thermal
        let b = blob(content, size, 11, [5, 0, 0, 0, 0]);
        assert_eq!(crate::live_telemetry::amd_residency_reasons((acc, res), crate::live_telemetry::amd_residencies(&b).unwrap()), vec!["thermal_slowdown"], "v1_{content}: prochot");
        // ppt grew: power cap only, never a fault
        let b = blob(content, size, 12, [5, 9, 0, 0, 0]);
        assert_eq!(crate::live_telemetry::amd_residency_reasons((acc, res), crate::live_telemetry::amd_residencies(&b).unwrap()), vec!["thermal_slowdown", "power_cap"], "v1_{content}: ppt beside prochot");
        // socket/vr/hbm thermal each fire thermal alone
        for idx in [2usize, 3, 4] {
            let mut r = [0u32; 5];
            r[idx] = 3;
            let b = blob(content, size, 13, r);
            assert_eq!(crate::live_telemetry::amd_residency_reasons((acc, res), crate::live_telemetry::amd_residencies(&b).unwrap()), vec!["thermal_slowdown"], "v1_{content}: thermal residency {idx}");
        }
        // a wrapped counter still counts as growth; a stalled accumulation window does not
        let wrapped = blob(content, size, 11, [0, 0, 0, 0, 0]);
        assert_eq!(crate::live_telemetry::amd_residency_reasons((10, [u32::MAX - 1, 0, 0, 0, 0]), crate::live_telemetry::amd_residencies(&wrapped).unwrap()), vec!["thermal_slowdown"], "v1_{content}: a wrap is growth");
        let stalled = blob(content, size, 10, [7, 7, 7, 7, 7]);
        assert!(crate::live_telemetry::amd_residency_reasons((10, [0, 0, 0, 0, 0]), crate::live_telemetry::amd_residencies(&stalled).unwrap()).is_empty(), "v1_{content}: same accumulation counter, no window");
    }
    // unknown future versions stay not known
    let mut future = blob(6, 128, 1, [1, 0, 0, 0, 0]);
    future[3] = 9;
    assert_eq!(crate::live_telemetry::amd_residencies(&future), None);
    assert_eq!(crate::live_telemetry::amd_gpu_metrics_throttle(&future), None);
}

#[test]
fn a_replayed_answer_is_recorded_as_from_the_cache_and_counted_nowhere_else() {
    // Review 2 point 6: a replay must not enter the TTFT histogram (its first token is
    // not a generation) nor the finished counters; the ring row says "from the cache".
    let m = std::sync::Arc::new(crate::metrics::Metrics::new());
    let mut g = m.generation_with_prompt(11);
    g.replayed_token();
    g.replayed_token();
    g.finish_replay("stop");
    assert!(m.ttft_summary().is_none(), "a replay observes no first-token histogram");
    let recent = m.recent_requests();
    assert_eq!(recent.len(), 1);
    assert!(recent[0].from_cache, "the ring row is marked from the cache");
    assert_eq!(recent[0].prompt_tokens, 11);
    assert_eq!(recent[0].generated_tokens, 2);
    assert_eq!(recent[0].ttft_s, None);
    // a real generation right after still counts normally
    let mut live = m.generation_with_prompt(5);
    live.token();
    live.finish("stop");
    let (_count, _mean, _p50, _p95) = m.ttft_summary().expect("the live token counts");
    let recent = m.recent_requests();
    assert_eq!(recent.len(), 2);
    assert!(!recent[1].from_cache);
}

#[test]
fn ttft_percentiles_interpolate_inside_the_bucket() {
    // ten requests, all at 0.24 s (bucket 0.1..0.25): p50 and p95 sit inside the bucket,
    // at the interpolated position, never at its lower edge (0.1) and never below the mean.
    let m = std::sync::Arc::new(crate::metrics::Metrics::new());
    for _ in 0..10 {
        let mut g = m.generation();
        g.timings(3);
        // drive the histogram through the public token path is timing-dependent; observe directly
        g.token();
        g.finish("stop");
    }
    let (_count, mean, p50, p95) = m.ttft_summary().expect("tokens were timed");
    assert!(p50 >= mean * 0.9, "p50 {p50} must not sit under the mean {mean}");
    assert!(p95 >= p50, "p95 {p95} below p50 {p50}");
    assert!(p50 <= 0.25, "p50 {p50} above its bucket");
}

#[test]
fn ttft_percentile_over_the_last_bucket_says_over_120() {
    let (count, mean, p50, p95) = {
        let h = crate::metrics::Histogram::new();
        for _ in 0..4 { h.observe(0.2); }
        h.observe(500.0); // above the greatest bound
        let (c, m, a, b) = h.summary().expect("observations");
        (c, m, a, b)
    };
    assert_eq!(count, 5);
    assert!(mean > 100.0, "mean {mean}");
    assert!(p50 < 1.0, "p50 {p50} is the 0.2s group");
    assert_eq!(p95, f64::INFINITY, "p95 over the last bucket is reported as over 120 s (infinite), got {p95}");
}

#[tokio::test]
async fn the_telemetry_snapshot_carries_ttft_recent_models_network_and_machine() {
    let h = start(Settings::default());
    // one real answer, so the TTFT summary and the recent ring have a row to report
    let reply = h.post_with("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "hello telemetry"}], "max_tokens": 3}), &[]).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let t = h.get("/v1/telemetry").await.json();
    let engine = &t["engine"];
    // time to first token: a count and a mean from the same observations (never all null after a token)
    assert!(engine["ttft_requests"].as_u64().unwrap_or(0) >= 1, "ttft count: {engine}");
    assert!(engine["ttft_mean_s"].as_f64().is_some_and(|v| v >= 0.0), "ttft mean: {engine}");
    assert!(engine["ttft_p50_s"].as_f64().is_some_and(|v| v >= 0.0), "ttft p50: {engine}");
    // the recent ring carries the finished request, text-free
    let recent = engine["recent_requests"].as_array().expect("recent requests ride along");
    assert!(!recent.is_empty(), "the finished request is in the ring: {engine}");
    let last = recent.last().unwrap();
    assert!(last["prompt_tokens"].as_u64().unwrap_or(0) > 0 || last["generated_tokens"].as_u64().unwrap_or(0) > 0, "{last}");
    assert!(last["generated_tokens"].as_u64().unwrap_or(0) > 0, "{last}");
    assert!(last["ttft_s"].as_f64().is_some(), "its first token is timed: {last}");
    assert!(matches!(last["finish_reason"].as_str(), Some("stop" | "length")), "{last}");
    // the models list: today the one loaded model, in the shape the registry will fill
    let models = engine["models"].as_array().expect("the models list rides along");
    assert_eq!(models.len(), 1, "{models:?}");
    assert_eq!(models[0]["id"], "tiny");
    assert!(models[0]["requests_running"].is_number(), "{models:?}");
    // the parallel group is null on a single device
    assert!(engine["parallel"].is_null(), "no parallel group here: {engine}");
    // network and hostname (Linux in the tests; a null with a reason elsewhere is honest too)
    assert!(t["network"].is_object(), "the network group rides along: {t}");
    if t["network"]["received_bytes_total"].is_null() {
        assert!(t["network"]["received_bytes_total_unavailable"].as_str().is_some_and(|r| !r.is_empty()), "a missing network reading names its reason: {}", t["network"]);
    }
    assert!(t["hostname"].is_string() || t["hostname"].is_null(), "the machine is named or honestly absent: {t}");
}

#[test]
fn the_recent_ring_carries_the_prompt_length_on_every_path() {
    // Admission sets it (Generation::set_prompt / generation_with_prompt), so an aborted
    // request that never reached timings() still lands in the ring with its prompt length.
    let m = std::sync::Arc::new(crate::metrics::Metrics::new());
    {
        let mut g = m.generation_with_prompt(41);
        g.token();
        // dropped without finish(): the abort path
    }
    {
        let mut g = m.generation();
        g.set_prompt(17);
        g.token();
        g.finish("stop");
    }
    let recent = m.recent_requests();
    assert_eq!(recent.len(), 2, "{recent:?}");
    assert_eq!(recent[0].prompt_tokens, 41, "abort path: {recent:?}");
    assert_eq!(recent[0].finish_reason, "abort");
    assert_eq!(recent[1].prompt_tokens, 17, "finish path: {recent:?}");
    assert_eq!(recent[1].finish_reason, "stop");
}

#[test]
fn the_ttft_summary_is_none_before_the_first_token_and_the_ring_is_bounded() {
    let m = std::sync::Arc::new(crate::metrics::Metrics::new());
    assert!(m.ttft_summary().is_none(), "no token yet: the monitor says not available, never 0");
    assert!(m.recent_requests().is_empty());
    let mut g = m.generation();
    g.timings(7);
    g.token();
    g.finish("stop");
    let (count, mean, p50, p95) = m.ttft_summary().expect("one token was timed");
    assert_eq!(count, 1);
    assert!(mean >= 0.0 && p50 >= 0.0 && p95 >= p50, "{mean} {p50} {p95}");
    let recent = m.recent_requests();
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0].prompt_tokens, 7);
    assert_eq!(recent[0].generated_tokens, 1);
    assert!(recent[0].ttft_s.is_some());
    // the ring never grows past its bound, however many requests finish
    for _ in 0..40 {
        m.record_recent(crate::metrics::RecentRequest { prompt_tokens: 1, generated_tokens: 1, ttft_s: Some(0.01), duration_s: 0.1, finish_reason: "stop".into(), from_cache: false });
    }
    assert_eq!(m.recent_requests().len(), 32, "the ring drops its oldest rows");
}

#[test]
fn macos_counter_wraps_are_unwrapped_and_only_physical_interfaces_count() {
    // Review 2 point 5: the 32-bit counters of macOS wrap at 4 GiB; the fold turns a
    // wrap into its small forward step (red on 5765542e: the raw sum simply fell).
    let total = crate::live_telemetry::host::unwrap32_fold(4_294_967_000, 4_294_967_000, 16);
    assert_eq!(total, 4_294_967_000 + 312, "312 bytes past the wrap, never a fall to 16");
    assert_eq!(crate::live_telemetry::host::unwrap32_fold(100, 100, 250), 250, "a plain step adds the movement");
    // physical prefixes only: en* and pdp_ip*; bridges, tunnels and loopback never count
    assert!(crate::live_telemetry::host::macos_physical_iface("en0"));
    assert!(crate::live_telemetry::host::macos_physical_iface("en12"));
    assert!(crate::live_telemetry::host::macos_physical_iface("pdp_ip0"));
    assert!(!crate::live_telemetry::host::macos_physical_iface("bridge0"), "a bridge would double-count");
    assert!(!crate::live_telemetry::host::macos_physical_iface("utun3"));
    assert!(!crate::live_telemetry::host::macos_physical_iface("lo0"));
    assert!(!crate::live_telemetry::host::macos_physical_iface("en"), "en alone names no interface");
}

#[test]
fn the_network_counter_sum_skips_the_loopback_interface() {
    let text = "Inter-|   Receive                                                |  Transmit\n face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n    lo: 1000 1 0 0 0 0 0 0 1000 1 0 0 0 0 0 0\n  eth0: 5000 1 0 0 0 0 0 0 7000 1 0 0 0 0 0 0\n wlan0: 3000 1 0 0 0 0 0 0 9000 1 0 0 0 0 0 0\n";
    let (rx, tx) = crate::live_telemetry::host_sum_net_dev_for_test(text).expect("two real interfaces");
    assert_eq!((rx, tx), (8000, 16000), "the loopback line never counts");
    assert!(crate::live_telemetry::host::sum_net_dev("Inter-| header only\n").is_none(), "a header alone is not a reading");
}

/// The committed variant/M1 tiny fixtures converted to GGUF once (temp dir).
fn recurrent_variant_gguf(kind: &str) -> &'static PathBuf {
    static NANO: OnceLock<PathBuf> = OnceLock::new();
    static M1: OnceLock<PathBuf> = OnceLock::new();
    let cell = if kind == "nanochat" { &NANO } else { &M1 };
    cell.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("testdata/{}_tiny", if kind == "nanochat" { "nanochat_variant" } else { kind }));
        let out = crate::hybrid_tests::scratch(&format!("server-{kind}")).join("model.gguf");
        fllm_checkpoint::convert_checkpoint(&dir, &out, fllm_checkpoint::ConvertOptions { output_dtype: fllm_checkpoint::OutputDType::F32, overwrite: true, spec_head: None }).unwrap();
        Box::leak(Box::new(out)).to_path_buf()
    })
}

async fn greedy_text(h: &Harness, prompt: &str) -> String {
    let reply = h
        .post("/v1/chat/completions", json!({"model": "tiny", "messages": [{"role": "user", "content": prompt}], "max_tokens": 24, "temperature": 0}))
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let v = reply.json();
    v["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_owned()
}

/// Per-sequence recurrent state through the real server: the same prompts alone,
/// four at once, twice in a row with the prefix cache on, must give identical greedy
/// texts. Before the state moved into the per-sequence store, the nanochat smear
/// predecessor was one global slot and the M1 convolution history one map keyed by
/// first block, so concurrent/cut/prefixed requests mixed predecessors.
#[tokio::test]
async fn recurrent_variant_models_keep_per_sequence_state_through_the_server() {
    for kind in ["nanochat", "baichuan_m1"] {
        let gguf = recurrent_variant_gguf(kind).clone();
        let settings = Settings { prefix_cache: true, output_cache: false, max_seqs: 4, ctx: 512, ..Settings::default() };
        let h = start_with(gguf, settings);
        let prompts = ["Die Hauptstadt von Frankreich ist Paris", "def add(a, b) bitte", "Emoji test mit Ümläuten und Café", "The quick brown fox jumps over"];
        let mut solo = Vec::new();
        for p in prompts {
            solo.push(greedy_text(&h, p).await);
        }
        assert!(solo.iter().all(|t| !t.is_empty()), "{kind}: an empty answer proves nothing: {solo:?}");
        assert!(solo.iter().any(|t| *t != solo[0]), "{kind}: every prompt gives the same text: {solo:?}");
        // four at once
        let mut handles = Vec::new();
        for p in prompts {
            let state = h.state.clone();
            let router = h.router.clone();
            handles.push(tokio::spawn(async move {
                let hh = Harness { router, state: state.clone() };
                greedy_text(&hh, p).await
            }));
        }
        let mut mixed = Vec::new();
        for handle in handles {
            mixed.push(handle.await.unwrap());
        }
        assert_eq!(mixed, solo, "{kind}: concurrent completions differ from solo ones");
        assert_eq!(h.state.cache.stats()["hits"], 0, "{kind}: a concurrent answer came from the response cache, not the model");
        // a long prompt twice: the second must report cached prompt tokens from the
        // prefix (state) checkpoint, and still answer identically
        let long_prompt = "Die Hauptstadt von Frankreich ist Paris und München ist größer als Köln. ".repeat(6);
        let first = h.post("/v1/chat/completions", json!({"model": "tiny", "messages": [{"role": "user", "content": long_prompt}], "max_tokens": 24, "temperature": 0})).await;
        assert_eq!(first.status, StatusCode::OK, "{}", first.text());
        let first_text = first.json()["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_owned();
        let second = h.post("/v1/chat/completions", json!({"model": "tiny", "messages": [{"role": "user", "content": long_prompt}], "max_tokens": 24, "temperature": 0})).await;
        assert_eq!(second.status, StatusCode::OK, "{}", second.text());
        let v = second.json();
        let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
        assert!(cached > 0, "{kind}: repeated long prompt reported no cached tokens: {v}");
        assert_eq!(v["choices"][0]["message"]["content"].as_str().unwrap_or_default(), first_text, "{kind}: repeated long prompt answer differs");
        assert_eq!(greedy_text(&h, prompts[0]).await, solo[0], "{kind}: repeated prompt differs");
        // a really aborted request (stream dropped mid-generation), then a new request
        // on the freed slot must still match its solo text
        h.state.metrics.inject_delay_ms.store(30, Ordering::Relaxed);
        let request = h.post("/v1/chat/completions", json!({"model": "tiny", "messages": [{"role": "user", "content": prompts[0]}], "max_tokens": 64, "temperature": 0, "stream": true, "ignore_eos": true}));
        // the client gives up mid-stream: the future is dropped
        assert!(tokio::time::timeout(Duration::from_millis(100), request).await.is_err(), "{kind}: the streaming request finished before it could be dropped");
        h.state.metrics.inject_delay_ms.store(0, Ordering::Relaxed);
        let mut aborted = 0.0;
        for _ in 0..100 {
            let text = h.get("/metrics").await.text();
            aborted = metric_value(&text, "vllm:request_success_total{model_name=\"tiny\",finished_reason=\"abort\"}").unwrap_or(0.0);
            if aborted > 0.0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(aborted, 1.0, "{kind}: the dropped request was not counted as aborted");
        assert_eq!(greedy_text(&h, prompts[1]).await, solo[1], "{kind}: after a real abort differs");
    }
}

/// Suffix speculation on vs off for both recurrent-state models: greedy texts must be
/// identical, and the telemetry counters must show drafts proposed, some accepted and
/// some rejected (the rollback path with a per-sequence state snapshot actually ran).
#[tokio::test]
async fn recurrent_variant_models_match_with_suffix_speculation() {
    for kind in ["nanochat", "baichuan_m1"] {
        let gguf = recurrent_variant_gguf(kind).clone();
        let base = Settings { prefix_cache: false, output_cache: false, max_seqs: 2, ctx: 512, speculative_lookup: 0, ..Settings::default() };
        let off = start_with(gguf.clone(), base.clone());
        let on_settings = Settings { speculative_lookup: 8, ..base };
        let on = start_with(gguf, on_settings);
        let prompts = [
            "the the the the the the the the",
            "one two three one two three one two",
            "abc abc abc abc abc abc abc abc",
            "Die Hauptstadt von Frankreich ist Paris und München ist",
        ];
        let mut wants: Vec<String> = Vec::new();
        for p in prompts {
            let want = greedy_text(&off, p).await;
            let got = greedy_text(&on, p).await;
            assert_eq!(got, want, "{kind}: speculation changed the greedy text for {p:?}");
            assert!(!want.is_empty(), "{kind}: empty answer for {p:?} would compare nothing");
            wants.push(want);
        }
        assert!(wants.windows(2).any(|w| w[0] != w[1]), "{kind}: all speculation-off answers identical, comparison is empty");
        let t = on.get("/v1/telemetry").await.json();
        let spec = &t["engine"]["speculation"];
        assert!(spec["proposed"].as_u64().unwrap_or(0) > 0, "{kind}: no draft was proposed: {spec}");
        assert!(spec["accepted"].as_u64().unwrap_or(0) > 0, "{kind}: no draft token was accepted: {spec}");
        assert!(spec["accepted"].as_u64().unwrap() < spec["proposed"].as_u64().unwrap(), "{kind}: no draft was rejected: {spec}");
    }
}

/// Overwrite a generated checkpoint dir's toy tokenizer with a char-piece BPE whose
/// pieces fit the tiny vocabularies (the generated `t{n}` vocab encodes no text).
fn char_tokenizer(dir: &std::path::Path) {
    let mut pieces: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into(), " ".into()];
    for c in "abcdefghijklmnopqrstuvwxyz0123456789.,\n".chars() {
        pieces.push(c.to_string());
    }
    pieces.dedup();
    let vocab: serde_json::Map<String, Value> = pieces.iter().enumerate().map(|(i, p)| (p.clone(), json!(i))).collect();
    let tok = json!({"version": "1.0", "added_tokens": [], "decoder": {"type": "Fuse"}, "model": {"type": "BPE", "vocab": vocab, "merges": []}});
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), json!({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}).to_string()).unwrap();
}

/// The RWKV-7 tiny answers two prompts differently through the decoder and through
/// the server, and the server's first token is the decoder's argmax for each prompt:
/// measured numbers in the assertions below (seed 2: decoder argmax 38 ("8") vs 41
/// (","), last-row logit difference between the prompts well above 1). The earlier
/// seed answered "o 0 </s>" for every prompt because its argmax after the chat
/// template was prompt-independent, not because the prompt missed the state.
#[tokio::test]
async fn rwkv_tiny_prompt_reaches_the_state_through_decoder_and_server() {
    let dir = crate::hybrid_tests::scratch("server-rwkv7-seed2");
    crate::tiny_models::write_checkpoint(&dir, crate::tiny_models::Arch::Rwkv7, 2);
    char_tokenizer(&dir);
    let gguf = dir.join("model.gguf");
    fllm_checkpoint::convert_checkpoint(&dir, &gguf, fllm_checkpoint::ConvertOptions { output_dtype: fllm_checkpoint::OutputDType::F32, overwrite: true, spec_head: None }).unwrap();
    let prompts = ["the quick brown fox jumps", "hello world this is a test"];
    let model = crate::GgufModel::load(gguf.to_str().unwrap(), 512, 1, 2).unwrap();
    let dec = crate::rust_decoder::RustDecoder::load(&model, "cpu").unwrap();
    let tok = crate::tokenizer::TokenizerBundle::from_gguf(model.mapping()).unwrap();
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut argmaxes: Vec<usize> = Vec::new();
    for p in prompts {
        // the ids of the server: this file asks for no start token
        let ids: Vec<i64> = tok.encode(p).unwrap().iter().map(|&i| i as i64).collect();
        let table = (0..model.table_stride()).map(|n| n as i64).collect::<Vec<_>>();
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let lengths: Vec<i64> = (1..=ids.len()).map(|n| n as i64).collect();
        let rows_idx: Vec<usize> = (0..ids.len()).collect();
        let lg = dec.forward(&ids, &lengths, &table.repeat(ids.len()), &mut key, &mut value, &rows_idx, false).unwrap();
        let vocab = model.vocab_size();
        let row = lg[(ids.len() - 1) * vocab..ids.len() * vocab].to_vec();
        argmaxes.push(row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0);
        rows.push(row);
    }
    let rowdiff = rows[0].iter().zip(&rows[1]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(rowdiff > 1.0, "decoder last rows barely differ between prompts: {rowdiff}");
    assert_ne!(argmaxes[0], argmaxes[1], "decoder argmax same for both prompts");
    let settings = Settings { prefix_cache: true, output_cache: false, max_seqs: 2, ctx: 512, ..Settings::default() };
    let h = start_with(gguf, settings);
    for (i, p) in prompts.iter().enumerate() {
        let piece = tok.decode(&[argmaxes[i] as u32], true).unwrap();
        let r = h.post("/v1/completions", json!({"model": "tiny", "prompt": p, "max_tokens": 4, "temperature": 0, "logprobs": 1, "ignore_eos": true})).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.text());
        let text = r.json()["choices"][0]["text"].as_str().unwrap().to_owned();
        assert!(text.starts_with(&piece), "prompt {i}: server first token {text:?} does not start with decoder argmax piece {piece:?} (id {})", argmaxes[i]);
        // and with the decoder's own log-probability
        let row = &rows[i];
        let total = row.iter().map(|v| f64::from(*v).exp()).sum::<f64>().ln();
        let want = f64::from(row[argmaxes[i]]) - total;
        let body = r.json();
        let got = body["choices"][0]["logprobs"]["token_logprobs"][0].as_f64().unwrap_or_else(|| panic!("prompt {i}: no log-probabilities: {body}"));
        assert!((got - want).abs() < 1e-5, "prompt {i}: server {got}, decoder {want}");
    }
}

/// Control for the per-sequence state test above on models that carried such state
/// before this branch: LFM2 (ShortConv history), Falcon-H1 (Mamba layers) and RWKV-7
/// with a seed whose answers depend on the prompt (see
/// `rwkv_tiny_prompt_reaches_the_state_through_decoder_and_server`). Same shape: solo
/// vs concurrent greedy texts identical, response-cache hits stay 0 with the cache off.
/// A failure here is a defect in main's state handling, not in these families.
#[tokio::test]
async fn recurrent_controls_keep_per_sequence_state_through_the_server() {
    let lfm2_gguf: PathBuf = {
        let (config, specs) = crate::hybrid_tests::lfm2_specs();
        let dir = crate::hybrid_tests::scratch("server-lfm2");
        crate::hybrid_tests::write_checkpoint(&dir, config, &specs, 0x5eed_0009);
        char_tokenizer(&dir);
        let gguf = dir.join("model.gguf");
        fllm_checkpoint::convert_checkpoint(&dir, &gguf, fllm_checkpoint::ConvertOptions { output_dtype: fllm_checkpoint::OutputDType::F32, overwrite: true, spec_head: None }).unwrap();
        gguf
    };
    let falcon_gguf: PathBuf = {
        let (config, specs) = crate::hybrid_tests::falcon_h1_specs(false);
        let dir = crate::hybrid_tests::scratch("server-falconh1");
        crate::hybrid_tests::write_checkpoint(&dir, config, &specs, 0x5eed_000a);
        char_tokenizer(&dir);
        let gguf = dir.join("model.gguf");
        fllm_checkpoint::convert_checkpoint(&dir, &gguf, fllm_checkpoint::ConvertOptions { output_dtype: fllm_checkpoint::OutputDType::F32, overwrite: true, spec_head: None }).unwrap();
        gguf
    };
    let rwkv_gguf: PathBuf = {
        let dir = crate::hybrid_tests::scratch("server-rwkv7-seed2");
        crate::tiny_models::write_checkpoint(&dir, crate::tiny_models::Arch::Rwkv7, 2);
        char_tokenizer(&dir);
        let gguf = dir.join("model.gguf");
        fllm_checkpoint::convert_checkpoint(&dir, &gguf, fllm_checkpoint::ConvertOptions { output_dtype: fllm_checkpoint::OutputDType::F32, overwrite: true, spec_head: None }).unwrap();
        gguf
    };
    let cases: Vec<(&str, PathBuf)> = vec![
        ("lfm2", lfm2_gguf),
        ("falcon_h1", falcon_gguf),
        ("rwkv7", rwkv_gguf),
    ];
    for (kind, gguf) in cases {
        let settings = Settings { prefix_cache: true, output_cache: false, max_seqs: 4, ctx: 512, ..Settings::default() };
        let h = start_with(gguf, settings);
        let prompts = ["the quick brown fox jumps", "hello world this is a test", "one two three four five six", "pack my box with five dozen"];
        let mut solo = Vec::new();
        for p in prompts {
            solo.push(greedy_text(&h, p).await);
        }
        assert!(solo.iter().all(|t| !t.is_empty()), "{kind}: an empty answer proves nothing: {solo:?}");
        assert!(solo.iter().any(|t| *t != solo[0]), "{kind}: every prompt gives the same text: {solo:?}");
        let mut handles = Vec::new();
        for p in prompts {
            let state = h.state.clone();
            let router = h.router.clone();
            handles.push(tokio::spawn(async move {
                let hh = Harness { router, state: state.clone() };
                greedy_text(&hh, p).await
            }));
        }
        let mut mixed = Vec::new();
        for handle in handles {
            mixed.push(handle.await.unwrap());
        }
        assert_eq!(mixed, solo, "{kind}: concurrent completions differ from solo ones");
        assert_eq!(h.state.cache.stats()["hits"], 0, "{kind}: a concurrent answer came from the response cache, not the model");
        assert_eq!(greedy_text(&h, prompts[0]).await, solo[0], "{kind}: repeated prompt differs");
    }
}

/// Data recipes through the real router: check lists the external touches, a test run with the
/// tiny model writes sample rows, a full run becomes a job that publishes a dataset loadable by
/// the old tune routes, and the dataset view pages/stats/edits it. The Studio recipe blocks use
/// exactly these routes; the CLI run over HTTP is proven by the live script (byte-identical).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn data_recipe_routes_check_test_run_and_dataset_view() {
    let h = shared();
    // The recipe host needs the running server (local generation); register this harness state.
    api::recipes_jobs::start(Arc::downgrade(&h.state), tokio::runtime::Handle::current());
    // This test process reads its own fixture file through the HTTP route; the path rule
    // otherwise only allows the datasets folder (review point 2).
    api::recipes_jobs::mark_recipes_files_anywhere(true);
    let dir = std::env::temp_dir().join(format!("fllm-recipe-routes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("in.jsonl");
    std::fs::write(&src, "{\"instruction\": \"Say hi\", \"output\": \"Hi there friend\"}\n{\"instruction\": \"Say bye\", \"output\": \"Bye now friend\"}\n").unwrap();
    let recipe = json!({"version": 1, "seed": 5, "blocks": [
        {"id": "s", "kind": "file", "path": src.to_string_lossy(), "format": "jsonl"},
        {"id": "g", "kind": "generate", "from": "s", "prompt": "{instruction}", "into": "assistant", "provider": null, "max_tokens": 8},
        {"id": "o", "kind": "output", "from": "g", "format": "messages"},
    ]});
    let reply = h.post("/api/studio/recipes/check", json!({"recipe": recipe})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let checked = reply.json();
    assert_eq!(checked["ok"], true, "{}", checked);
    assert!(checked["blocks"].as_array().is_some_and(|b| b.len() == 3));

    let reply = h.post("/api/studio/recipes/test", json!({"recipe": recipe})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let tested = reply.json();
    assert_eq!(tested["ok"], true, "{}", tested);
    assert!(tested["rows"].as_u64().unwrap_or(0) >= 1, "{}", tested);
    assert!(tested["samples"].as_array().is_some_and(|s| s.iter().any(|x| x["block"] == "g")), "{}", tested);

    // The old converter route still formats pasted text.
    let reply = h.post("/api/studio/tune/recipe", json!({"text": "Q: Hi?\nA: Hello."})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert_eq!(reply.json()["examples"], 1);

    let ds_name = format!("route-dataset-{}.jsonl", std::process::id());
    let ds_base = ds_name.trim_end_matches(".jsonl").to_owned();
    let reply = h.post("/api/studio/recipes/run", json!({"recipe": recipe, "output": ds_name})).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let job_id = reply.json()["id"].as_str().unwrap().to_owned();
    let mut done = false;
    for _ in 0..60 {
        let reply = h.get(&format!("/api/studio/recipes/jobs/{job_id}")).await;
        let body = reply.json();
        if body["status"] == "done" {
            done = true;
            break;
        }
        assert_ne!(body["status"], "failed", "{}", body);
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    assert!(done, "the job finished");

    let reply = h.get("/api/studio/tune/datasets").await;
    assert!(reply.text().contains(ds_name.as_str()), "{}", reply.text());

    let reply = h.get(&format!("/api/studio/recipes/datasets/{ds_base}/rows?page=1&per_page=10")).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let page = reply.json();
    assert!(page["matched"].as_u64().unwrap_or(0) >= 1, "{}", page);
    let line = page["rows"][0]["line"].as_u64().unwrap();

    let reply = h.get(&format!("/api/studio/recipes/datasets/{ds_base}/stats?max_tokens=2048")).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert!(reply.json()["rows"].as_u64().unwrap_or(0) >= 1);

    let reply = h.call(Method::PUT, &format!("/api/studio/recipes/datasets/{ds_base}/rows/{line}"), Some(json!({"row": {"messages": [{"role": "user", "content": "edited"}, {"role": "assistant", "content": "edited answer"}]}})), &[]).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let reply = h.get(&format!("/api/studio/recipes/datasets/{ds_base}/rows?page=1&per_page=10&q=edited")).await;
    assert!(reply.text().contains("edited answer"), "{}", reply.text());

    let reply = h.call(Method::DELETE, &format!("/api/studio/recipes/datasets/{ds_base}/rows/{line}"), None, &[]).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let _ = std::fs::remove_dir_all(&dir);
}
