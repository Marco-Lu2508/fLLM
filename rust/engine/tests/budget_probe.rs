//! Budget probe for the launch/plan waiting times (not a test): prints the measurements the floor table in
//! docs/user/commands.md quotes. Build with --no-run, then run the binary through the run slot; it loads no
//! model beyond headers (the timings are header reads, planner calls and request counts against a fake hub).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[test]
fn budget_probe() {
    run_probe();
}

fn run_probe() {
    let dir = std::env::temp_dir().join(format!("fllm-budget-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf = dir.join("tiny.gguf");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_fllm-rs"));
    let status = Command::new(&bin).args(["make-tiny-model", gguf.to_str().unwrap()]).status().unwrap();
    assert!(status.success());
    let model = std::fs::read(&gguf).unwrap();
    println!("tiny model: {} bytes", model.len());

    // 1) Local header read (mapped file, first shard header only).
    let t = Instant::now();
    let (facts, _index) = fllm_engine::plan::facts_from_gguf_prefix(&gguf, model.len() as u64).unwrap();
    println!("local header prefix: {} ({} tensors)", fmt_dur(t.elapsed()), facts.tensors.len());

    // 2) Planner cost: one plan_for_device at 16 GiB and the full-placement bisection.
    let mapped = fllm_gguf_probe::MappedGguf::open(&gguf).unwrap();
    let gmodel = fllm_engine::GgufModel::from_mapping(mapped, 512, 16, 1).unwrap();
    let gib = 1u64 << 30;
    let t = Instant::now();
    let p = fllm_engine::backend::memory::MemoryPlan::plan_for_device(&gmodel, 16 * gib, 16 * gib, 0.9, Some("auto"), 512, "cuda").unwrap();
    println!("one plan_for_device call: {} (offload {}/{})", fmt_dur(t.elapsed()), p.offload_layers, p.total_layers);
    let t = Instant::now();
    let need = fllm_engine::plan::vram_for_full_placement(&gmodel, "cuda", 0.9, 512).unwrap();
    println!("vram_for_full_placement (bisection): {} -> {} bytes", fmt_dur(t.elapsed()), need);

    // 3) Fake hub: count the plan's requests and bytes.
    let (port, stop, requests) = serve_fake_hub(model.clone());
    let endpoint = format!("http://127.0.0.1:{port}");
    let home = dir.join("home");
    let cache = dir.join("cache");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&cache).unwrap();
    let t = Instant::now();
    let out = Command::new(&bin)
        .args(["plan", "hf://fake-owner/fake-tiny:Q4_K_M", "--device", "cpu", "--json"])
        .env("FLLM_HOME", &home)
        .env("FLLM_CACHE", &cache)
        .env("HF_ENDPOINT", &endpoint)
        .output()
        .unwrap();
    let wall = t.elapsed();
    stop.store(true, Ordering::Relaxed);
    let reqs = requests.lock().unwrap().clone();
    let ranged: Vec<&String> = reqs.iter().filter(|r| r.contains("/resolve/")).collect();
    let mut bytes = 0usize;
    for r in &ranged {
        // range=bytes=START-END
        if let Some(spec) = r.split("range=bytes=").nth(1) {
            let parts: Vec<&str> = spec.split('-').collect();
            let (a, b) = (parts.first().copied().unwrap_or("0"), parts.get(1).copied().unwrap_or(""));
            let (a, b) = (a.trim().parse::<usize>().unwrap_or(0), b.trim().parse::<usize>().unwrap_or(0));
            if b > a {
                bytes += b - a + 1;
            }
        }
    }
    println!("plan against fake hub: {} wall, {} requests total, {} ranged reads, {} ranged bytes, exit {}", fmt_dur(wall), reqs.len(), ranged.len(), bytes, out.status);
    for r in &reqs {
        println!("  {r}");
    }
    println!("plan json ok: {}", std::str::from_utf8(&out.stdout).map(|s| s.contains("\"architecture\"")).unwrap_or(false));

    // 4) First screen: the candidates list build time (installed scan + catalog ranking, no network).
    let machine = fllm_engine::plan::Machine::detect("cpu").unwrap();
    let t = Instant::now();
    let rows = fllm_engine::launch::rank_candidates(fllm_engine::launch::candidates(&machine));
    println!("candidates (first screen list): {} -> {} rows", fmt_dur(t.elapsed()), rows.len());

    let _ = std::fs::remove_dir_all(&dir);
}

fn fmt_dur(d: Duration) -> String {
    format!("{:.1} ms", d.as_secs_f64() * 1000.0)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    format!("{:x}", sha2::Sha256::digest(bytes))
}

fn serve_fake_hub(model: Vec<u8>) -> (u16, Arc<AtomicBool>, Arc<std::sync::Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let stop = Arc::new(AtomicBool::new(false));
    let requests: Arc<std::sync::Mutex<Vec<String>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    {
        let stop = stop.clone();
        let requests = requests.clone();
        std::thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let requests = requests.clone();
                        let model = model.clone();
                        std::thread::spawn(move || {
                            let mut buf = vec![0u8; 65536];
                            let n = match stream.read(&mut buf) {
                                Ok(n) => n,
                                Err(_) => return,
                            };
                            let request = String::from_utf8_lossy(&buf[..n]).into_owned();
                            let first = request.lines().next().unwrap_or("").to_owned();
                            let range = request
                                .lines()
                                .find_map(|l| l.to_ascii_lowercase().strip_prefix("range:").map(|v| v.trim().to_owned()))
                                .unwrap_or_default();
                            requests.lock().unwrap().push(format!("{first} range={range}"));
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
                            let path = first.split_whitespace().nth(1).unwrap_or("").to_owned();
                            if path.contains("/api/models/") {
                                let body = format!(
                                    "{{\"id\":\"fake-owner/fake-tiny\",\"sha\":\"0123456789012345678901234567890123456789\",\"siblings\":[{{\"rfilename\":\"tiny-Q4_K_M.gguf\",\"size\":{},\"lfs\":{{\"sha256\":\"{}\",\"size\":{}}}}}],\"tags\":[]}}",
                                    model.len(),
                                    sha256_hex(&model),
                                    model.len()
                                );
                                respond("200 OK", &[("Content-Type", "application/json".into())], body.as_bytes());
                            } else if path.contains("/resolve/") {
                                let (start, end) = if let Some(spec) = range.strip_prefix("bytes=") {
                                    let (a, b) = spec.split_once('-').unwrap_or(("0", ""));
                                    (a.parse::<usize>().unwrap_or(0), if b.is_empty() { model.len().saturating_sub(1) } else { b.parse::<usize>().unwrap_or(model.len().saturating_sub(1)) })
                                } else {
                                    (0, model.len().saturating_sub(1))
                                };
                                let end = end.min(model.len().saturating_sub(1));
                                respond(
                                    if start > 0 { "206 Partial Content" } else { "200 OK" },
                                    &[
                                        ("Content-Type", "application/octet-stream".into()),
                                        ("Content-Range", format!("bytes {start}-{end}/{}", model.len())),
                                        ("ETag", format!("\"{}\"", sha256_hex(&model))),
                                    ],
                                    &model[start..=end],
                                );
                            } else {
                                respond("404 Not Found", &[], b"nope");
                            }
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
                    Err(_) => break,
                }
            }
        });
    }
    (port, stop, requests)
}
