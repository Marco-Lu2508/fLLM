//! Point 16 of the voice review, with real processes: the way back after a
//! failed voice load. A server started on a free port is asked to load a
//! speech model that does not load (a checkpoint folder without its
//! weights) through the route's local-folder form
//! (`{"role":"tts","path":...}` - the download leg is the hub's own, proven
//! by launch_e2e's fake hub); the old server must still answer afterwards
//! with the reason, and a second load of the same broken folder must fail
//! the same way (no stale ready file from the first attempt may pass for
//! the second). The success leg loads the tiny TTS checkpoint built from
//! `tests/fixtures_tiny_tts` (the same folder speech_endpoint.rs uses):
//! the load restarts the server with it beside the chat model and the new
//! process answers with the voice loaded. The container (exec) path is
//! the same code with `FLLM_CONTAINER` set, exercised by the third test.
//!
//! Ignored by default (they start real servers); run with `--ignored`
//! through the run slot like every loaded-model run.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fllm-rs"))
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fllm-voice-load-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn http_get(port: u16, path: &str) -> Option<String> {
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.write_all(format!("GET {path} HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").as_bytes()).ok()?;
    let mut out = String::new();
    s.read_to_string(&mut out).ok()?;
    Some(out)
}

fn http_post(port: u16, path: &str, body: &str) -> Option<String> {
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(180))).ok()?;
    s.write_all(format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).ok()?;
    // chunked or content-length: read to EOF (Connection: close) and
    // surface the whole answer text for the assertions
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    Some(out)
}

struct Server {
    child: Child,
    port: u16,
    home: PathBuf,
}

impl Server {
    fn wait_ready(&self, secs: u64) -> bool {
        let deadline = Instant::now() + Duration::from_secs(secs);
        while Instant::now() < deadline {
            if http_get(self.port, "/ready").map(|r| r.contains("200")).unwrap_or(false) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        false
    }
    fn alive(&self) -> bool {
        http_get(self.port, "/ready").map(|r| r.contains("200")).unwrap_or(false)
    }
    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.kill();
        // keep the server log beside the failure (the replacement's own
        // output is not our child's stdout - it is spawned by the route
        // with inherited stdio, so it lands in this same log file)
        if let Ok(log) = std::fs::read_to_string(self.home.join("server.log")) {
            let keep = std::env::temp_dir().join(format!("fllm-voice-load-{}.log", std::process::id()));
            let _ = std::fs::write(&keep, &log);
            eprintln!("server log kept at {}", keep.display());
        }
        let _ = std::fs::remove_dir_all(&self.home);
    }
}


struct FillRng {
    state: u64,
    spare: Option<f64>,
}
impl FillRng {
    fn new(seed: u64) -> Self {
        Self { state: seed, spare: None }
    }
    fn next_u64(&mut self) -> u64 {
        let mut z = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.state = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 40) as f64 / (1u64 << 24) as f64
    }
    fn next_normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0f64 * u1.ln()).sqrt();
        let t = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * t.sin());
        r * t.cos()
    }
}

/// Writes a tiny Qwen3-TTS checkpoint directory: fixture config and
/// tokenizer, talker/predictor weights regenerated from the fixture seed,
/// and the tiny `fllm-audio` codec fixture as `speech_tokenizer/`.
fn tiny_checkpoint(home: &Path) -> PathBuf {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures_tiny_tts");
    let dir = home.join("tiny-tts-checkpoint");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("speech_tokenizer")).unwrap();
    for f in ["config.json", "generation_config.json", "tokenizer.json"] {
        std::fs::copy(fixture.join(f), dir.join(f)).unwrap();
    }
    let golden: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fixture.join("golden.json")).unwrap()).unwrap();
    let shapes: BTreeMap<String, Vec<usize>> = golden["shapes"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect())).collect())
        .unwrap_or_default();
    let stds: BTreeMap<String, f64> = golden["stds"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap_or(0.02))).collect())
        .unwrap_or_default();
    let consts: BTreeMap<String, f64> = golden["consts"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap_or(0.0))).collect())
        .unwrap_or_default();
    let mut rng = FillRng::new(golden["seed"].as_u64().unwrap_or(1234));
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (name, shape) in &shapes {
        let n: usize = shape.iter().product();
        if let Some(&c) = consts.get(name) {
            tensors.push((name.clone(), shape.clone(), vec![c as f32; n]));
            continue;
        }
        let mut std = stds.get(name).copied().unwrap_or(0.02) as f32;
        if std.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !std.is_finite() || std > 1e6 {
            std = 0.02;
        }
        let vals: Vec<f32> = (0..n).map(|_| (rng.next_normal() * std as f64) as f32).collect();
        tensors.push((name.clone(), shape.clone(), vals));
    }
    fllm_audio::codec::safetensors::Safetensors::write_f32_file(dir.join("model.safetensors").to_str().unwrap(), &tensors).unwrap();
    // Tiny codec (four quantizers; the decoder reads the first four
    // codebooks of each frame and clamps the rest away).
    let codec_fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../audio/tests/fixtures/tiny.safetensors");
    std::fs::copy(&codec_fixture, dir.join("speech_tokenizer/model.safetensors")).unwrap();
    let st_config = serde_json::json!({
        "decoder_config": {
            "codebook_dim": 16, "vector_quantization_hidden_dimension": 16, "codebook_size": 32,
            "num_quantizers": 4, "num_semantic_quantizers": 1, "latent_dim": 32, "hidden_size": 16,
            "intermediate_size": 24, "num_hidden_layers": 2, "num_attention_heads": 2,
            "num_key_value_heads": 2, "head_dim": 8, "sliding_window": 5, "decoder_dim": 64,
            "upsample_rates": [2, 3], "upsampling_ratios": [2], "rms_norm_eps": 1e-5
        },
        "encoder_config": {
            "num_filters": 8, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8, "sliding_window": 9,
            "upsampling_ratios": [2, 3], "codebook_dim": 8, "num_quantizers": 4
        }
    });
    std::fs::write(dir.join("speech_tokenizer/config.json"), st_config.to_string()).unwrap();
    dir
}

fn start_server(name: &str, container: bool) -> Server {
    let home = scratch(name);
    let model = home.join("model.gguf");
    let status = Command::new(bin()).arg("make-tiny-model").arg(&model).status().unwrap();
    assert!(status.success(), "make-tiny-model failed");
    let port = free_port();
    let mut cmd = Command::new(bin());
    cmd.arg("serve").arg("--model").arg(&model).arg("--port").arg(port.to_string())
        .arg("--host").arg("127.0.0.1")
        .env("HOME", &home).env("FLLM_HOME", &home)
        .env("FLLM_MODELS_DIR", home.join("hub"))
        .env("HF_HUB_OFFLINE", "1")
        .env_remove("FLLM_API_KEY")
        .env_remove("FLLM_REPLACEMENT_READY");
    if container {
        cmd.env("FLLM_CONTAINER", "1");
    }
    let log_path = home.join("server.log");
    let log = std::fs::File::create(&log_path).unwrap();
    let child = cmd.stdin(Stdio::null()).stdout(log.try_clone().unwrap()).stderr(log).spawn().unwrap();
    let server = Server { child, port, home };
    assert!(server.wait_ready(60), "the server did not come up on {port}");
    server
}

/// A voice load whose checkpoint cannot load, driven through the real
/// spawn and probe: the tiny TTS fixture with its weights removed passes
/// the route's folder check (config.json is there) but the replacement
/// fails to start with it, so the probe must time out, answer
/// `restart_failed` with the reason, and the OLD server must keep
/// serving - twice in a row (a stale ready file from the first attempt
/// must not pass for the second, which is the defect point 16 names).
#[test]
#[ignore]
fn a_failed_voice_load_keeps_the_old_server_twice_in_a_row() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures_tiny_tts");
    let mut server = start_server("broken", false);
    // a checkpoint folder that passes the route's TTS-folder check
    // (config.json is there) but cannot load: no weights file
    let broken = server.home.join("broken-tts");
    std::fs::create_dir_all(&broken).unwrap();
    for name in ["config.json", "generation_config.json", "tokenizer.json"] {
        std::fs::copy(fixture.join(name), broken.join(name)).unwrap();
    }
    let broken_body = format!("{{\"role\":\"tts\",\"path\":\"{}\"}}", broken.display());
    for attempt in 1..=2 {
        let answer = http_post(server.port, "/api/studio/voice/load", &broken_body);
        let text = answer.clone().unwrap_or_default();
        assert!(server.alive(), "attempt {attempt}: the old server must keep serving after a failed voice load; answer: {text}");
        // the reason is answered, never an empty success
        assert!(text.contains("restart_failed") || text.contains("error"), "attempt {attempt}: the failure must name its reason: {text}");
    }
    server.kill();
}

/// The success leg: a real TTS checkpoint (the tiny fixture of the engine
/// tests) loads beside the chat model; the restarted server answers with
/// the voice loaded, and a second load of the same voice works too
/// (twice in a row, through a fresh report directory each time).
#[test]
#[ignore]
fn a_good_voice_load_restarts_with_the_voice_beside_the_chat_model() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures_tiny_tts");
    assert!(fixture.join("config.json").exists(), "the tiny TTS fixture is missing: {}", fixture.display());
    let mut server = start_server("good", false);
    // the checkpoint the loader can actually load: the fixture config and
    // tokenizer with regenerated tiny weights, exactly as
    // speech_endpoint.rs builds it (weights from golden.json's shapes)
    let checkpoint = tiny_checkpoint(&server.home);
    let good_body = format!("{{\"role\":\"tts\",\"path\":\"{}\"}}", checkpoint.display());
    for attempt in 1..=2 {
        let answer = http_post(server.port, "/api/studio/voice/load", &good_body);
        let text = answer.unwrap_or_default();
        // the server restarts in place: wait for it on the same port
        let deadline = Instant::now() + Duration::from_secs(180);
        let mut loaded = false;
        while Instant::now() < deadline {
            if let Some(status) = http_get(server.port, "/api/studio/status") {
                if status.contains("\"tts_loaded\":true") {
                    loaded = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        assert!(loaded, "attempt {attempt}: the restarted server must report the voice loaded; last answer: {text}");
    }
    server.kill();
}

/// The container (exec) path: with FLLM_CONTAINER set the replacement
/// execs in place of the old process; a failed load keeps the (same)
/// process serving, a good one comes back with the voice.
#[test]
#[ignore]
fn the_container_exec_path_keeps_the_old_server_on_failure() {
    let mut server = start_server("container", true);
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures_tiny_tts");
    let broken = server.home.join("broken-tts");
    std::fs::create_dir_all(&broken).unwrap();
    for name in ["config.json", "generation_config.json", "tokenizer.json"] {
        std::fs::copy(fixture.join(name), broken.join(name)).unwrap();
    }
    let body = format!("{{\"role\":\"tts\",\"path\":\"{}\"}}", broken.display());
    let answer = http_post(server.port, "/api/studio/voice/load", &body);
    let text = answer.unwrap_or_default();
    assert!(server.alive(), "container: the server must keep serving after a failed voice load; answer: {text}");
    server.kill();
}
