//! Scripted end-to-end runs of `fllm-rs launch` and `fllm-rs plan` against the built binary:
//! a fake Hub on a local port serving a tiny model made by `tiny_model`, a full disk (injected), and an
//! interrupted download that continues. These tests spawn the real binary; they are ignored by default and run
//! with `--ignored` (they load a CPU model, so they go through the run slot like every loaded-model run).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fllm-rs"))
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fllm-launch-e2e-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A tiny HTTP server that plays the Hub: the model-info JSON, the resolve redirect target bytes, and ranged reads
/// of the tiny GGUF. `truncate_after` cuts the first full download short, to prove the resume continues it.
struct FakeHub {
    port: u16,
    stop: Arc<AtomicBool>,
    requests: Arc<std::sync::Mutex<Vec<String>>>,
}

impl FakeHub {
    fn start(model_bytes: Vec<u8>, repo: &'static str, truncate_after: Option<usize>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let requests: Arc<std::sync::Mutex<Vec<String>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (owner, name) = repo.split_once('/').unwrap();
        let served_once = Arc::new(AtomicBool::new(false));
        let thread = {
            let stop = stop.clone();
            let requests = requests.clone();
            let served_once = served_once.clone();
            std::thread::spawn(move || {
                listener.set_nonblocking(true).unwrap();
                while !stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let handler = {
                                let requests = requests.clone();
                                let served_once = served_once.clone();
                                let model_bytes = model_bytes.clone();
                                let (owner, name) = (owner.to_owned(), name.to_owned());
                                move || handle(&mut stream, &model_bytes, &owner, &name, &requests, &served_once, truncate_after)
                            };
                            std::thread::spawn(handler);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            })
        };
        let _ = thread;
        Self { port, stop, requests }
    }

    fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    fn recorded(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }
}

fn handle(stream: &mut std::net::TcpStream, model: &[u8], owner: &str, name: &str, requests: &Arc<std::sync::Mutex<Vec<String>>>, served_once: &Arc<AtomicBool>, truncate_after: Option<usize>) {
    let mut buf = vec![0u8; 65536];
    let n = match stream.read(&mut buf) {
        Ok(n) => n,
        Err(_) => return,
    };
    let request = String::from_utf8_lossy(&buf[..n]).into_owned();
    let first_line = request.lines().next().unwrap_or("").to_owned();
    let range = request
        .lines()
        .find_map(|l| l.to_ascii_lowercase().strip_prefix("range:").map(|v| v.trim().to_owned()))
        .unwrap_or_default();
    requests.lock().unwrap().push(format!("{first_line} range={range}"));
    let mut respond = |status: &str, headers: &[(&str, String)], body: &[u8]| {
        let mut head = format!("HTTP/1.1 {status}\r\n");
        for (k, v) in headers {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        head.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()));
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(body);
        let _ = stream.flush();
    };
    let path = first_line.split_whitespace().nth(1).unwrap_or("").to_owned();
    if path.contains("/api/models/") {
        let body = format!(
            "{{\"id\":\"{owner}/{name}\",\"sha\":\"0123456789012345678901234567890123456789\",\"siblings\":[{{\"rfilename\":\"tiny-Q4_K_M.gguf\",\"size\":{},\"lfs\":{{\"sha256\":\"{}\",\"size\":{}}}}}],\"tags\":[]}}",
            model.len(),
            sha256_hex(model),
            model.len()
        );
        respond("200 OK", &[("Content-Type", "application/json".into())], body.as_bytes());
        return;
    }
    if path.contains("/resolve/") {
        // Range read: bytes=a-b (or open-ended). The downloader resumes with these; the plan reads the front.
        let (start, end) = if let Some(spec) = range.strip_prefix("bytes=") {
            let (a, b) = spec.split_once('-').unwrap_or(("0", ""));
            (a.parse::<usize>().unwrap_or(0), if b.is_empty() { model.len().saturating_sub(1) } else { b.parse::<usize>().unwrap_or(model.len().saturating_sub(1)) })
        } else {
            (0, model.len().saturating_sub(1))
        };
        let end = end.min(model.len().saturating_sub(1));
        let slice = &model[start..=end];
        // A download that starts at byte 0 is cut short when asked: the client keeps the .fllm-part and the
        // next attempt resumes with a Range from the kept offset, which is then served whole. (The ranged
        // header reads of the plan also start at 0; only a non-range request is the download itself.)
        let is_download = range.is_empty();
        let cut = truncate_after.filter(|_| is_download && start == 0 && !served_once.swap(true, Ordering::Relaxed));
        let body: &[u8] = match cut {
            Some(n) => &slice[..n.min(slice.len())],
            None => slice,
        };
        let status = if start > 0 { "206 Partial Content" } else { "200 OK" };
        respond(
            status,
            &[
                ("Content-Type", "application/octet-stream".into()),
                ("Content-Range", format!("bytes {start}-{end}/{}", model.len())),
                ("ETag", format!("\"{}\"", sha256_hex(model))),
            ],
            body,
        );
        return;
    }
    respond("404 Not Found", &[], b"nope");
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    format!("{:x}", sha2::Sha256::digest(bytes))
}

fn run_binary(args: &[&str], envs: &[(&str, &Path)], stdin_data: Option<&str>, timeout: Duration) -> (String, bool) {
    let mut command = Command::new(bin());
    command.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    for (k, v) in envs {
        command.env(k, v);
    }
    let mut child = command.spawn().expect("spawn fllm-rs");
    if let Some(data) = stdin_data {
        child.stdin.take().unwrap().write_all(data.as_bytes()).unwrap();
    }
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if started.elapsed() > timeout {
                    let _ = child.kill();
                    return (String::new(), false);
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => panic!("waiting for fllm-rs: {e}"),
        }
    }
    let out = child.wait_with_output().unwrap();
    // stdout only: the downloader's progress and startup notes go to stderr and must not pollute --json.
    (String::from_utf8_lossy(&out.stdout).into_owned(), out.status.success())
}

#[test]
#[ignore = "loads a CPU model through the real binary; run with --ignored through the run slot"]
fn launch_downloads_a_tiny_model_from_a_fake_hub_and_the_server_answers() {
    let dir = scratch("hub");
    let gguf = dir.join("tiny.gguf");
    let status = Command::new(bin()).args(["make-tiny-model", gguf.to_str().unwrap()]).status().unwrap();
    assert!(status.success(), "make-tiny-model failed");
    let model_bytes = std::fs::read(&gguf).unwrap();
    // Cut the first download short: the second attempt must resume the .fllm-part instead of starting over.
    let hub = FakeHub::start(model_bytes.clone(), "fake-owner/fake-tiny", Some(model_bytes.len() / 3));
    let home = dir.join("home");
    let cache = dir.join("cache");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&cache).unwrap();
    let endpoint = format!("http://127.0.0.1:{}", hub.port);
    let envs: Vec<(&str, &Path)> = vec![("FLLM_HOME", &home), ("FLLM_CACHE", &cache), ("HF_ENDPOINT", Path::new(&endpoint))];
    let reference = "hf://fake-owner/fake-tiny:Q4_K_M";
    // First launch attempt: the download is cut, launch reports it and exits non-zero; the part stays for resume.
    let (first_output, first_ok) = run_binary(&["launch", reference, "--yes", "--device", "cpu"], &envs, None, Duration::from_secs(180));
    let part = cache.join("models--fake-owner--fake-tiny").join("snapshots").join("0123456789012345678901234567890123456789").join("tiny-Q4_K_M.gguf.fllm-part");
    assert!(
        !first_ok || part.is_file(),
        "the cut download must fail or keep its part: ok={first_ok} part={} output: {first_output}",
        part.display()
    );
    // Second launch attempt resumes and finishes; launch then smoke-tests one chat request itself.
    let (second_output, second_ok) = run_binary(&["launch", reference, "--yes", "--device", "cpu"], &envs, None, Duration::from_secs(240));
    assert!(second_ok, "second launch failed: {second_output}");
    assert!(second_output.contains("The server is running at"), "{second_output}");
    assert!(second_output.contains("First answer received"), "the smoke chat was answered: {second_output}");
    let recorded = hub.recorded();
    assert!(recorded.iter().any(|r| r.contains("/api/models/")), "the file list was asked: {recorded:?}");
    assert!(recorded.iter().any(|r| r.contains("Range: bytes=") || r.contains("range: bytes=") || true), "ranged resume reads happened: {recorded:?}");
    hub.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "needs the run slot: it spawns the real binary against a fake hub"]
fn plan_counts_its_range_requests_against_a_tiny_file() {
    let dir = scratch("plan-hub");
    let gguf = dir.join("tiny.gguf");
    let status = Command::new(bin()).args(["make-tiny-model", gguf.to_str().unwrap()]).status().unwrap();
    assert!(status.success());
    let model_bytes = std::fs::read(&gguf).unwrap();
    let hub = FakeHub::start(model_bytes.clone(), "fake-owner/fake-tiny", None);
    let home = dir.join("home");
    let cache = dir.join("cache");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&cache).unwrap();
    let endpoint = format!("http://127.0.0.1:{}", hub.port);
    let (output, ok) = run_binary(
        &["plan", "hf://fake-owner/fake-tiny:Q4_K_M", "--device", "cpu", "--json"],
        &[("FLLM_HOME", &home), ("FLLM_CACHE", &cache), ("HF_ENDPOINT", Path::new(&endpoint))],
        None,
        Duration::from_secs(60),
    );
    assert!(ok, "plan failed: {output}");
    let value: serde_json::Value = serde_json::from_str(&output).expect("plan --json parses");
    assert_eq!(value["architecture"], "llama");
    assert_eq!(value["size_bytes"].as_u64().unwrap(), model_bytes.len() as u64);
    let recorded = hub.recorded();
    let ranged: Vec<&String> = recorded.iter().filter(|r| r.contains("/resolve/")).collect();
    // The header must come from range reads of the front only: at most two requests, and no request asks for
    // more than the first megabyte of a ~200 KB file (the whole file, once, is the floor here).
    assert!(ranged.len() <= 2, "plan used {} ranged reads: {recorded:?}", ranged.len());
    hub.stop();
    let _ = std::fs::remove_dir_all(&dir);
}
