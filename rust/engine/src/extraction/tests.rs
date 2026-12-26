//! Unit tests that need no checkpoint: word splitter, schema validation,
//! prompt assembly of markers, overlap resolution; plus tiny-checkpoint
//! stage tests against per-stage reference numbers from the Python package.
use super::pipeline::{assemble, extract_one, Options};
use super::Kind;
use super::schema::*;
use super::types::ExtractionModel;
use serde_json::{json, Value};
use std::path::PathBuf;

#[test]
fn prompt_tasks_match_reference_shapes() {
    let parsed = parse_schema(&json!({
        "entities": {"person": "a name"},
        "structures": {"product": {"fields": [{"name": "name", "dtype": "str"}, {"name": "price"}]}},
        "relations": ["works_for"],
        "classifications": [{"task": "sentiment", "labels": ["positive", "negative"]}]
    })).unwrap();
    let tasks = build_tasks(&parsed);
    assert_eq!(tasks.len(), 4);
    assert_eq!(tasks[0].schema_tokens, vec!["(", "[P]", "product", "(", "[C]", "name", "[C]", "price", ")", ")"]);
    assert_eq!(tasks[1].schema_tokens[2], "entities [DESCRIPTION] person: a name");
    assert_eq!(tasks[2].display_name, "works_for");
    assert_eq!(tasks[3].schema_tokens, vec!["(", "[P]", "sentiment", "(", "[L]", "positive", "[L]", "negative", ")", ")"]);
}

#[test]
fn choice_prefix_shape() {
    let parsed = parse_schema(&json!({
        "structures": {"item": {"fields": [{"name": "size", "dtype": "str", "choices": ["small", "large"]}]}}
    })).unwrap();
    assert_eq!(classification_prefix(&parsed), vec!["(", "item:", "size", "(", "small", "|", "large", ")", ")"]);
}

#[test]
fn normalize_text_rules() {
    assert_eq!(normalize_text(""), ".");
    assert_eq!(normalize_text("hi"), "hi.");
    assert_eq!(normalize_text("hi."), "hi.");
    assert_eq!(normalize_text("hi!"), "hi!");
}

// ---- tiny checkpoint stage tests -------------------------------------------
// Each variant ships reference.json written by the gliner2 Python package:
// assembled ids, encoder hidden rows, count logits, count-head queries,
// span logits and the final extract() results. A missing fixture fails the
// test (it must never be skipped silently).

fn tiny_dir(variant: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata").join(variant)
}

fn load_ref(variant: &str) -> (ExtractionModel, Value) {
    let dir = tiny_dir(variant);
    assert!(dir.join("model.safetensors").is_file(), "tiny fixture missing: {} (run scripts/gen_gliner2_tiny.py, then git add -f)", dir.display());
    let raw = std::fs::read_to_string(dir.join("reference.json"))
        .unwrap_or_else(|e| panic!("tiny reference missing in {}: {e}", dir.display()));
    let reference: Value = serde_json::from_str(&raw).unwrap();
    let model = ExtractionModel::load_dir(&dir, 2).unwrap();
    (model, reference)
}

fn check_stages(variant: &str) {
    let (model, reference) = load_ref(variant);
    let text = reference["text"].as_str().unwrap();
    let parsed = parse_schema(&reference["schema"]).unwrap();
    let tasks = build_tasks(&parsed);
    let asm = assemble(&model, text, &parsed, &tasks, &[], None).unwrap();
    let expect_ids: Vec<u32> = reference["input_ids"].as_array().unwrap()
        .iter().map(|v| v.as_u64().unwrap() as u32).collect();
    assert_eq!(asm.input_ids, expect_ids, "{variant}: assembled ids differ from the package");

    // Tolerances, measured against the package in float64 (work notes):
    // f32-vs-f64 package self-difference is ~5e-7 (hidden, |x|<=2.7) and
    // ~2e-8 (span logits, |x|<=0.025); the stored f32 reference differs from
    // f64 by <1e-6. The old 1e-2 span tolerance therefore sat 5e5x above the
    // noise and within a factor 1.3 of the 1.33e-2 missing-ReLU defect.
    // Full-array relative tolerance 1e-4 * scale leaves >=100x to each
    // defect (encoder bucket defect moves hidden by >>1e-1; ReLU 1.3e-2;
    // count-axis defect moves queries by O(1)) and >=100x above f32 noise.
    let rel_diff = |a: &[f32], b: &Value, what: &str| -> f32 {
        let bv: Vec<f32> = b.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        assert_eq!(a.len(), bv.len(), "{variant}: {what} length differs");
        let scale = bv.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        a.iter().zip(&bv).map(|(x, y)| (*x - *y).abs()).fold(0.0f32, f32::max) / scale
    };

    // Stage 1: ALL encoder hidden rows (catches the p2c bucket-index defect).
    let hidden = model.encoder.forward(&asm.input_ids).unwrap();
    let h = model.hidden;
    let d = rel_diff(&hidden, &reference["hidden_all"], "hidden");
    assert!(d < 1e-4, "{variant}: encoder hidden rel diff {d:e} (relative-position defect?)");

    // Stage 2: count prediction from the [P] embedding (all 20 logits).
    let positions = &asm.special_positions[0];
    let expect_pos: Vec<i64> = reference["field_positions"].as_array().unwrap()
        .iter().map(|v| v.as_i64().unwrap()).collect();
    let got_pos: Vec<i64> = positions.iter().map(|&p| p as i64).collect();
    assert_eq!(got_pos, expect_pos, "{variant}: special positions differ");
    let p_emb = &hidden[positions[0] * h..(positions[0] + 1) * h];
    let mut x = model.count_pred0.forward(p_emb).unwrap();
    for v in &mut x { *v = v.max(0.0); }
    let count_logits = model.count_pred2.forward(&x).unwrap();
    let d = rel_diff(&count_logits, &reference["count_logits"], "count logits");
    assert!(d < 1e-4, "{variant}: count logits rel diff {d:e}");
    let argmax = count_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
    assert_eq!(argmax, reference["count_argmax"].as_u64().unwrap() as usize, "{variant}: count argmax differs");

    // Stage 3: ALL count-head queries (catches the CountLSTMv2 attention-axis defect).
    let field_embs: Vec<f32> = positions[1..].iter()
        .flat_map(|&p| hidden[p * h..(p + 1) * h].iter().copied()).collect();
    let queries = model.count_head.forward(&field_embs, 2).unwrap();
    let d = rel_diff(&queries, &reference["queries_all"], "queries");
    assert!(d < 1e-4, "{variant}: count-head queries rel diff {d:e} (attention-axis defect?)");
    let _ = h;

    // Stage 4: ALL span logits for every query (catches the missing ReLU
    // before out_project, defect size 1.33e-2 absolute on |x|<=0.025).
    let word_embs: Vec<f32> = asm.text_word_first.iter()
        .flat_map(|&p| hidden[p * h..(p + 1) * h].iter().copied()).collect();
    let logits = model.span_heads.score_queries(&word_embs, &queries, model.max_width).unwrap();
    // Absolute bound = defect (1.33e-2) / 100; measured reorder noise is
    // 1.0e-4 (lstm) / 3.8e-5 (v2) absolute, package f64 self-diff 2e-8.
    {
        // Only valid spans (s+wd < L): invalid entries hold clamp padding in
        // Rust and zero-padding in the package (mask_invalid=False); callers
        // skip them (find_spans). Valid-span defect (missing ReLU) is
        // 1.33e-2 absolute; bound = defect/100.
        let bv: Vec<f32> = reference["span_logits_all"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        assert_eq!(logits.len(), bv.len(), "{variant}: span logits length differs");
        let lwords = asm.text_word_first.len();
        let mw = model.max_width;
        let nq = queries.len() / h;
        let mut dabs = 0.0f32;
        for qi in 0..nq {
            for s in 0..lwords {
                for wd in 0..mw {
                    if s + wd >= lwords { continue; }
                    let idx = (qi * lwords + s) * mw + wd;
                    dabs = dabs.max((logits[idx] - bv[idx]).abs());
                }
            }
        }
        assert!(dabs < 1.33e-4, "{variant}: span logits abs diff {dabs:e} (projection defect?)");
    }

    // Stage 5: final result (texts, offsets exact; confidences tight).
    let got = extract_one(&model, text, &parsed, &Options::default()).unwrap();
    assert!(got.get("entities").is_some_and(Value::is_object), "{variant}: entities must be an object, got {got}");
    let expect = &reference["final"];
    assert_eq!(got["entities"]["person"], expect["entities"]["person"], "{variant}: final person spans differ");
    assert_eq!(got["entities"]["organization"], expect["entities"]["organization"], "{variant}: final organization spans differ");

    let choice_text = reference["choice_text"].as_str().unwrap();
    let choice_parsed = parse_schema(&reference["choice_schema"]).unwrap();
    let got2 = extract_one(&model, choice_text, &choice_parsed, &Options::default()).unwrap();
    let expect2 = &reference["choice_final"];
    assert_eq!(got2["item"].as_array().map(Vec::len), expect2["item"].as_array().map(Vec::len),
        "{variant}: choice instance count differs (prefix defect?)");
    if let (Some(a), Some(b)) = (got2["item"].as_array(), expect2["item"].as_array()) {
        for (x, y) in a.iter().zip(b) {
            for field in ["size", "name"] {
                let (vx, vy) = (&x[field], &y[field]);
                let (tx, ty) = (text_of_span(vx), text_of_span(vy));
                assert_eq!(tx, ty, "{variant}: choice field {field} text differs");
                let (cx, cy) = (conf_of(vx), conf_of(vy));
                if let (Some(cx), Some(cy)) = (cx, cy) {
                    assert!((cx - cy).abs() < 2e-3, "{variant}: choice field {field} confidence differs");
                }
            }
        }
    }
}

fn text_of_span(v: &Value) -> Option<String> {
    match v {
        Value::Object(m) => m.get("text").and_then(Value::as_str).map(str::to_owned),
        Value::Array(a) => a.first().and_then(text_of_span),
        _ => None,
    }
}

fn conf_of(v: &Value) -> Option<f32> {
    match v {
        Value::Object(m) => m.get("confidence").and_then(Value::as_f64).map(|c| c as f32),
        Value::Array(a) => a.first().and_then(conf_of),
        _ => None,
    }
}

#[test]
fn tiny_count_lstm_stages_match_reference() {
    check_stages("gliner2_tiny_lstm");
}

#[test]
fn tiny_count_lstm_v2_stages_match_reference() {
    check_stages("gliner2_tiny_v2");
}

// ---- model-kind detection from config.json (must fail before the fix) ----

fn write_fixture_config(dir: &std::path::Path, cfg: &Value) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_string(cfg).unwrap()).unwrap();
    std::fs::write(dir.join("model.safetensors"), b"tiny").unwrap();
}

#[test]
fn kind_is_extraction_only_for_span_configs() {
    let base = std::env::temp_dir().join(format!("fllm-kind-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let cases: Vec<(&str, Value, bool)> = vec![
        ("gliner2-span", json!({"model_type": "gliner2", "architecture": "span"}), true),
        ("extractor-default", json!({"model_type": "extractor"}), true),
        ("extractor-span", json!({"model_type": "extractor", "architecture": "span"}), true),
        ("extractor-boundary", json!({"model_type": "extractor", "architecture": "boundary"}), false),
        ("gliner2-boundary", json!({"model_type": "gliner2", "architecture": "boundary"}), false),
        ("qwen3", json!({"model_type": "qwen3"}), false),
        ("llama", json!({"model_type": "llama"}), false),
        ("deberta", json!({"model_type": "deberta-v2"}), false),
        ("no-model-type", json!({"hidden_size": 768}), false),
    ];
    for (name, cfg, want) in &cases {
        let dir = base.join(name);
        write_fixture_config(&dir, cfg);
        assert_eq!(super::is_extraction_dir(&dir), *want, "case {name}");
    }
    // No config.json at all: not extraction (falls through to the ordinary path).
    let bare = base.join("bare");
    std::fs::create_dir_all(&bare).unwrap();
    std::fs::write(bare.join("model.safetensors"), b"tiny").unwrap();
    assert!(!super::is_extraction_dir(&bare));
    // Unreadable config: not extraction.
    let bad = base.join("bad-json");
    std::fs::create_dir_all(&bad).unwrap();
    std::fs::write(bad.join("config.json"), "{not json").unwrap();
    assert!(!super::is_extraction_dir(&bad));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn kind_of_reference_needs_config_for_hub_repos() {
    // owner/repo alone proves nothing; only the config does. The old
    // two-part-name rule classified Qwen/Qwen3-0.6B as extraction.
    assert!(!matches!(super::reference_kind("Qwen/Qwen3-0.6B", None, false), Ok(Kind::Extraction)));
    assert!(!matches!(super::reference_kind("owner/repo:Q4_K_M", None, false), Ok(Kind::Extraction)));
    assert!(!matches!(super::reference_kind("owner/repo/model.gguf", None, false), Ok(Kind::Extraction)));
    assert!(!matches!(super::reference_kind("https://huggingface.co/Qwen/Qwen3-0.6B", None, false), Ok(Kind::Extraction)));
    // An existing local GGUF file is never extraction.
    let f = std::env::temp_dir().join("fllm-kind-file.gguf");
    std::fs::write(&f, b"GGUF").unwrap();
    assert!(!matches!(super::reference_kind(f.to_str().unwrap(), None, false), Ok(Kind::Extraction)));
    let _ = std::fs::remove_file(&f);
}

#[test]
fn kind_from_stored_snapshot_offline() {
    // A stored Hub snapshot (models--owner--repo/snapshots/<commit>/config.json
    // plus refs/main) classifies offline, with no network: GLiNER to
    // extraction, an ordinary safetensors repo and a GGUF repo to ordinary.
    let saved = std::env::var_os("FLLM_MODELS_DIR");
    let base = std::env::temp_dir().join(format!("fllm-kind-snap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::env::set_var("FLLM_MODELS_DIR", &base);
    let make = |owner: &str, repo: &str, cfg: Option<&Value>, files: &[&str]| {
        let root = base.join(format!("models--{owner}--{repo}"));
        let snap = root.join("snapshots").join("a".repeat(40));
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(root.join("refs")).unwrap();
        std::fs::write(root.join("refs").join("main"), "a".repeat(40)).unwrap();
        if let Some(c) = cfg {
            std::fs::write(snap.join("config.json"), serde_json::to_string(c).unwrap()).unwrap();
        }
        for f in files {
            let dest = snap.join(f);
            std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
            std::fs::write(&dest, b"x").unwrap();
        }
    };
    make("fastino", "gliner2-base-v1", Some(&json!({"model_type": "extractor"})), &["model.safetensors", "tokenizer.json"]);
    make("Qwen", "Qwen3-0.6B", Some(&json!({"model_type": "qwen3"})), &["model.safetensors"]);
    make("Qwen", "Qwen2.5-0.5B-Instruct-GGUF", None, &["qwen2.5-0.5b-instruct-q4_k_m.gguf"]);
    assert_eq!(super::reference_kind("fastino/gliner2-base-v1", None, true).unwrap(), Kind::Extraction);
    assert_eq!(super::reference_kind("Qwen/Qwen3-0.6B", None, true).unwrap(), Kind::Ordinary);
    assert_eq!(super::reference_kind("Qwen/Qwen2.5-0.5B-Instruct-GGUF", None, true).unwrap(), Kind::Ordinary);
    // Offline without a snapshot: ordinary (the ordinary path reports it).
    assert_eq!(super::reference_kind("nobody/no-such-repo", None, true).unwrap(), Kind::Ordinary);
    // :QUANT and file references stay ordinary even for a span repo.
    assert_eq!(super::reference_kind("fastino/gliner2-base-v1:Q4_K_M", None, true).unwrap(), Kind::Ordinary);
    match saved {
        Some(v) => std::env::set_var("FLLM_MODELS_DIR", v),
        None => std::env::remove_var("FLLM_MODELS_DIR"),
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
#[ignore = "profile only: cargo test -- --ignored extraction_profile"]
fn extraction_profile() {
    let mut lines = Vec::new();
    for variant in ["gliner2_tiny_lstm", "gliner2_tiny_v2"] {
        let (model, reference) = load_ref(variant);
        let text = reference["text"].as_str().unwrap();
        let parsed = parse_schema(&reference["schema"]).unwrap();
        let tasks = build_tasks(&parsed);
        let asm = assemble(&model, text, &parsed, &tasks, &[], None).unwrap();
        for _ in 0..20 {
            let _ = model.encoder.forward(&asm.input_ids).unwrap();
        }
        lines.push(format!("{variant} encoder profile ns: {:?}", model.encoder.last_profile()));
    }
    panic!("{}", lines.join("\n"));
}

// ---- HTTP tests over a real socket (tiny checkpoint) --------------------

fn tiny_model() -> ExtractionModel {
    let dir = tiny_dir("gliner2_tiny_lstm");
    assert!(dir.join("model.safetensors").is_file(), "tiny fixture missing");
    ExtractionModel::load_dir(&dir, 2).unwrap()
}

fn test_config(port: u16) -> crate::server::ServerConfig {
    crate::server::ServerConfig {
        diffusion_max_passes: None,
        diffusion_mode: None,
        diffusion_threshold: None,
        host: "127.0.0.1".into(),
        port,
        model_name: "gliner2-tiny".into(),
        http: crate::server::options::HttpOptions { request_timeout: std::time::Duration::ZERO, ..Default::default() },
        facts: Default::default(),
        default_temperature: None,
        default_top_p: None,
        default_top_k: None,
        sampling_defaults: Default::default(),
        tool_parser: None,
        reasoning_parser: None,
        jump_forward: false,
        slot_save_path: None,
        realtime: crate::server::RealtimeOptions::default(),
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn post_extract(port: u16, texts: &[String]) -> (u16, String) {
    let body = json!({"text": texts, "schema": {"entities": ["person"]}}).to_string();
    let stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    let mut stream = std::io::BufReader::new(stream);
    use std::io::{Read, Write};
    write!(stream.get_mut(), "POST /v1/extract HTTP/1.1\r\nhost: 127.0.0.1\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}", body.len(), body).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let status: u16 = raw.split_whitespace().nth(1).unwrap_or("0").parse().unwrap_or(0);
    (status, raw)
}

fn wait_health(port: u16) {
    for _ in 0..200 {
        if let Ok(mut s) = std::net::TcpStream::connect(("127.0.0.1", port)) {
            use std::io::{Read, Write};
            let _ = write!(s, "GET /health HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n");
            let mut raw = String::new();
            let _ = s.read_to_string(&mut raw);
            if raw.contains("200") { return; }
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("server did not come up on port {port}");
}

/// A server on the tiny model that ends when the sender is used or dropped.
fn tiny_server() -> (u16, tokio::sync::oneshot::Sender<()>, std::thread::JoinHandle<Result<(), String>>) {
    tiny_server_on(Default::default())
}

fn tiny_server_on(queue: std::sync::Arc<super::server::ModelQueue>) -> (u16, tokio::sync::oneshot::Sender<()>, std::thread::JoinHandle<Result<(), String>>) {
    let port = free_port();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let handle = std::thread::spawn(move || {
        super::server::serve_until(queue, tiny_model(), test_config(port), async {
            stopped.await.ok();
        })
    });
    wait_health(port);
    (port, stop, handle)
}

/// As many texts as a request may have, each much longer than the one of a short request.
fn long_batch() -> Vec<String> {
    vec!["Alice Smith works for Acme Corp. ".repeat(150); BATCH]
}

const BATCH: usize = 32;

fn one_text() -> [String; 1] {
    ["Bob Jones lives in Paris.".to_owned()]
}

/// A short request behind a batch of many texts is answered before the batch is done.
#[test]
fn short_request_finishes_before_long_batch() {
    let (port, stop, server) = tiny_server();
    let batch = std::thread::spawn(move || {
        let (status, raw) = post_extract(port, &long_batch());
        assert_eq!(status, 200, "batch failed: {raw}");
        assert_eq!(raw.matches("\"person\"").count(), BATCH, "one result per text");
        std::time::Instant::now()
    });
    std::thread::sleep(std::time::Duration::from_millis(30));
    let (status, raw) = post_extract(port, &one_text());
    let short = std::time::Instant::now();
    assert_eq!(status, 200, "short failed: {raw}");
    assert!(short < batch.join().unwrap(), "the short request must finish before the long batch");
    drop(stop);
    server.join().unwrap().unwrap();
}

/// A server that ends answers the open batch with 503 and does not wait for its texts.
#[test]
fn shutdown_answers_the_open_batch() {
    let (port, stop, server) = tiny_server();
    let batch = std::thread::spawn(move || post_extract(port, &long_batch()));
    std::thread::sleep(std::time::Duration::from_millis(30));
    let asked = std::time::Instant::now();
    stop.send(()).unwrap();
    let (status, raw) = batch.join().unwrap();
    server.join().unwrap().unwrap();
    assert_eq!(status, 503, "{raw}");
    assert!(raw.contains("shutting down"), "{raw}");
    assert!(asked.elapsed() < std::time::Duration::from_secs(10), "the server took {:?}", asked.elapsed());
}

/// The texts of a client that left are not computed: the queue is empty long before the batch could be done.
#[test]
fn a_client_that_leaves_ends_its_batch() {
    let queue = std::sync::Arc::new(super::server::ModelQueue::default());
    let (port, stop, server) = tiny_server_on(queue.clone());
    let started = std::time::Instant::now();
    assert_eq!(post_extract(port, &long_batch()).0, 200);
    let whole = started.elapsed();
    {
        use std::io::Write;
        let body = json!({"text": long_batch(), "schema": {"entities": ["person"]}}).to_string();
        let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(stream, "POST /v1/extract HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{}", body.len(), body).unwrap();
        while queue.idle() {
            std::thread::yield_now();
        }
    }
    let left = std::time::Instant::now();
    while !queue.idle() {
        std::thread::yield_now();
    }
    assert!(left.elapsed() < whole / 2, "still computing {:?} after the client left, the whole batch takes {whole:?}", left.elapsed());
    drop(stop);
    server.join().unwrap().unwrap();
}
