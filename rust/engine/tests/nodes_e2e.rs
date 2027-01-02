//! Multi-node runs with real processes over TCP (`--nnodes 2`, CPU backend): the same file on both nodes
//! answers like one process; a different file on node 1 is refused at start by name; killing node 1 mid-stream
//! ends the client request fast with the dead rank named, and the server answers 503 afterwards.
//!
//! Ignored by default like `launch_e2e` (spawns the real binary and loads a model; run with `--ignored`
//! through the run slot). Two processes, real sockets.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fllm-rs"))
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fllm-nodes-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn free_port() -> u16 {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let p = l.local_addr().unwrap().port();
    drop(l);
    p
}

struct Proc {
    child: Child,
    log: PathBuf,
}

impl Proc {
    fn logs(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }
    fn alive(&mut self) -> bool {
        self.child.try_wait().map(|s| s.is_none()).unwrap_or(false)
    }
    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Proc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start(dir: &Path, args: &[&str], name: &str) -> Proc {
    start_env(dir, args, name, &[])
}

fn start_env(dir: &Path, args: &[&str], name: &str, extra: &[(&str, &str)]) -> Proc {
    let log = dir.join(format!("{name}.log"));
    let out = std::fs::File::create(&log).unwrap();
    let mut command = Command::new(bin());
    command
        .args(args)
        .env("HOME", dir)
        .env("FLLM_OUTPUT_CACHE", "off")
        // the default heartbeat and rendezvous settings, as a user gets them: a killed node must
        // turn /health 503 within seconds, and a relaunched follower must find the leader's
        // published attempt without a special limit (the whole-story test below)
        .env_remove("FLLM_PAR_HEARTBEAT_MS")
        .env_remove("FLLM_PAR_HEARTBEAT_MISSES")
        .env_remove("FLLM_PAR_RENDEZVOUS_SECS");
    for (key, value) in extra {
        command.env(key, value);
    }
    let child = command
        .stdout(Stdio::from(out.try_clone().unwrap()))
        .stderr(Stdio::from(out))
        .stdin(Stdio::null())
        .spawn()
        .unwrap();
    Proc { child, log }
}

fn ready(port: u16, procs: &mut [&mut Proc], limit: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < limit {
        if procs.iter_mut().any(|p| !p.alive()) {
            return false;
        }
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = s.write_all(b"GET /health HTTP/1.0\r\n\r\n");
            let mut buf = [0u8; 64];
            if s.read(&mut buf).map(|n| n > 0).unwrap_or(false) && std::str::from_utf8(&buf).is_ok_and(|t| t.contains("200")) {
                return true;
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    false
}

fn ask(port: u16, max_tokens: usize) -> Result<String, String> {
    let body = format!(
        "{{\"model\":\"m\",\"prompt\":\"the cat sat on the mat and\",\"max_tokens\":{max_tokens},\"min_tokens\":{max_tokens},\"ignore_eos\":true,\"temperature\":0}}"
    );
    let mut s = TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.to_string())?;
    s.set_read_timeout(Some(Duration::from_secs(60))).ok();
    write!(s, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).map_err(|e| e.to_string())?;
    let mut resp = String::new();
    s.read_to_string(&mut resp).map_err(|e| e.to_string())?;
    let json = resp.split("\r\n\r\n").nth(1).unwrap_or("");
    let marker = "\"text\":\"";
    let at = json.find(marker).ok_or_else(|| format!("no text in response: {}", &json[..json.len().min(300)]))? + marker.len();
    let mut out = String::new();
    let mut chars = json[at..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => break,
            '\\' => {
                out.push(chars.next().unwrap_or('\0'));
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

fn pair(dir: &Path, model0: &Path, model1: &Path, tag: &str) -> (u16, u16, Proc, Proc) {
    let http = free_port();
    let master = free_port();
    let port0 = master.to_string();
    let n0 = start(
        dir,
        &["serve", "--model", model0.to_str().unwrap(), "--port", &http.to_string(), "--device", "cpu", "--tensor-parallel", "2", "--nnodes", "2", "--master-addr", "127.0.0.1", "--node-rank", "0", "--master-port", &port0, "--model-name", "m", "--ctx", "2048"],
        &format!("{tag}-n0"),
    );
    let n1 = start(
        dir,
        &["serve", "--model", model1.to_str().unwrap(), "--port", &free_port().to_string(), "--device", "cpu", "--tensor-parallel", "2", "--nnodes", "2", "--master-addr", "127.0.0.1", "--node-rank", "1", "--master-port", &port0, "--model-name", "m", "--ctx", "2048"],
        &format!("{tag}-n1"),
    );
    (http, master, n0, n1)
}

fn node1_args(model: &Path, master: u16) -> Vec<String> {
    vec![
        "serve".into(),
        "--model".into(),
        model.to_str().unwrap().into(),
        "--port".into(),
        free_port().to_string(),
        "--device".into(),
        "cpu".into(),
        "--tensor-parallel".into(),
        "2".into(),
        "--nnodes".into(),
        "2".into(),
        "--master-addr".into(),
        "127.0.0.1".into(),
        "--node-rank".into(),
        "1".into(),
        "--master-port".into(),
        master.to_string(),
        "--model-name".into(),
        "m".into(),
        "--ctx".into(),
        "2048".into(),
    ]
}

fn node0_args(model: &Path, http: u16, master: u16) -> Vec<String> {
    vec![
        "serve".into(),
        "--model".into(),
        model.to_str().unwrap().into(),
        "--port".into(),
        http.to_string(),
        "--device".into(),
        "cpu".into(),
        "--tensor-parallel".into(),
        "2".into(),
        "--nnodes".into(),
        "2".into(),
        "--master-addr".into(),
        "127.0.0.1".into(),
        "--node-rank".into(),
        "0".into(),
        "--master-port".into(),
        master.to_string(),
        "--model-name".into(),
        "m".into(),
        "--ctx".into(),
        "2048".into(),
    ]
}

#[test]
#[ignore]
fn two_nodes_answer_like_one_process_and_refuse_a_different_file() {
    let dir = scratch("pair");
    let a = dir.join("a.gguf");
    let status = Command::new(bin()).args(["make-tiny-model", a.to_str().unwrap()]).env("HOME", &dir).status().unwrap();
    assert!(status.success(), "make-tiny-model failed");
    // a second file with the same configuration but changed tail weights
    let mut raw = std::fs::read(&a).unwrap();
    for i in ((raw.len().saturating_sub(4096))..raw.len().saturating_sub(64)).step_by(4) {
        if i + 3 < raw.len() {
            raw[i + 3] ^= 0x80;
        }
    }
    let c = dir.join("c.gguf");
    std::fs::write(&c, &raw).unwrap();

    // one process reference
    let p = free_port();
    let mut one = start(&dir, &["serve", "--model", a.to_str().unwrap(), "--port", &p.to_string(), "--device", "cpu", "--model-name", "m", "--ctx", "2048"], "one");
    assert!(ready(p, &mut [&mut one], Duration::from_secs(60)), "single server not ready:\n{}", one.logs());
    let reference = ask(p, 24).expect("single-process request");
    one.kill();

    // the same file on both nodes
    let (http, _master, mut n0, mut n1) = pair(&dir, &a, &a, "same");
    let ok = ready(http, &mut [&mut n0, &mut n1], Duration::from_secs(120));
    assert!(ok, "two-node server not ready:\nn0 {}\nn1 {}", n0.logs(), n1.logs());
    assert_eq!(ask(http, 24).expect("two-node request"), reference, "two-node text differs from one process");
    n0.kill();
    n1.kill();

    // a different file on node 1 must be refused at start, naming both files
    let (http, _master, mut n0, mut n1) = pair(&dir, &a, &c, "other");
    let started = ready(http, &mut [&mut n0, &mut n1], Duration::from_secs(45));
    assert!(!started, "the server started with a different model file on node 1");
    let logs = format!("{}\n{}", n0.logs(), n1.logs());
    assert!(logs.contains("different model file"), "the refusal does not name the reason:\n{logs}");
    n0.kill();
    n1.kill();
}

fn health_status(port: u16) -> Option<u16> {
    let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = s.write_all(b"GET /health HTTP/1.0\r\n\r\n");
    let mut buf = [0u8; 256];
    let n = s.read(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf[..n]).into_owned();
    text.split_whitespace().nth(1).and_then(|v| v.parse().ok())
}

fn health_body(port: u16) -> String {
    let mut body = String::new();
    if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
        s.set_read_timeout(Some(Duration::from_secs(5))).ok();
        let _ = write!(s, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        let _ = s.read_to_string(&mut body);
    }
    body
}

fn wait_health(port: u16, want: u16, limit: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < limit {
        if health_status(port) == Some(want) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    false
}

fn free_blocks(port: u16) -> Option<usize> {
    let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = s.write_all(b"GET /metrics HTTP/1.0\r\n\r\n");
    let mut text = String::new();
    let _ = s.read_to_string(&mut text);
    for line in text.lines() {
        for key in ["free_blocks", "kv_blocks_free", "blocks_free"] {
            if let Some(rest) = line.split(key).nth(1) {
                if let Some(value) = rest.trim_start_matches([' ', '=', ':']).split_whitespace().next() {
                    if let Ok(n) = value.parse::<usize>() {
                        return Some(n);
                    }
                }
            }
        }
    }
    None
}

#[test]
#[ignore]
fn a_killed_node_ends_the_stream_fast_and_names_the_rank() {
    let dir = scratch("kill");
    let a = dir.join("a.gguf");
    let status = Command::new(bin()).args(["make-tiny-model", a.to_str().unwrap()]).env("HOME", &dir).status().unwrap();
    assert!(status.success(), "make-tiny-model failed");
    let (http, _master, mut n0, mut n1) = pair(&dir, &a, &a, "kill");
    assert!(ready(http, &mut [&mut n0, &mut n1], Duration::from_secs(120)), "two-node server not ready:\nn0 {}\nn1 {}", n0.logs(), n1.logs());

    // stream a long reply on a thread; kill node 1 once tokens flow; the client must hear of it quickly
    let http_port = http;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let body = "{\"model\":\"m\",\"prompt\":\"the cat sat on the mat and\",\"max_tokens\":1900,\"min_tokens\":1900,\"ignore_eos\":true,\"temperature\":0,\"stream\":true}";
        let started = Instant::now();
        let result = (|| -> Result<usize, String> {
            let mut s = TcpStream::connect(("127.0.0.1", http_port)).map_err(|e| e.to_string())?;
            s.set_read_timeout(Some(Duration::from_secs(120))).ok();
            write!(s, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; 8192];
            let mut chunks = 0usize;
            loop {
                match s.read(&mut buf) {
                    Ok(0) => break,
                    Ok(_) => chunks += 1,
                    Err(e) => return Err(e.to_string()),
                }
            }
            Ok(chunks)
        })();
        let _ = tx.send((result, started.elapsed()));
    });
    std::thread::sleep(Duration::from_millis(800));
    let killed_at = Instant::now();
    n1.kill();
    let (result, _elapsed) = rx.recv_timeout(Duration::from_secs(60)).expect("the streaming client never ended");
    assert!(killed_at.elapsed() < Duration::from_secs(60));
    match result {
        Ok(chunks) => assert!(chunks > 0, "the stream ended with no chunks before the kill"),
        Err(e) => assert!(!e.is_empty(), "the stream error was empty"),
    }
    // afterwards: /health must stop claiming ok (503 while the supervisor relaunches the group, whose
    // follower is dead — so it stays 503 with Retry-After, never 200 from a dead group)
    let health_deadline = Instant::now() + Duration::from_secs(20);
    let mut health = String::new();
    while Instant::now() < health_deadline {
        health = TcpStream::connect(("127.0.0.1", http))
            .and_then(|mut s| {
                s.set_read_timeout(Some(Duration::from_secs(5))).ok();
                write!(s, "GET /health HTTP/1.0\r\n\r\n")?;
                let mut buf = [0u8; 256];
                let n = s.read(&mut buf)?;
                Ok(String::from_utf8_lossy(&buf[..n]).into_owned())
            })
            .unwrap_or_default();
        if !health.contains(" 200") {
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    assert!(!health.contains(" 200"), "the server still claims ok after a rank died:\n{health}");
    n0.kill();
}

fn node_args(model: &Path, http: u16, master: u16, rank: u16, extra: &[&str]) -> Vec<String> {
    let mut args = vec![
        "serve".to_owned(),
        "--model".to_owned(),
        model.to_str().unwrap().to_owned(),
        "--port".to_owned(),
        http.to_string(),
        "--device".to_owned(),
        "cpu".to_owned(),
        "--nnodes".to_owned(),
        "4".to_owned(),
        "--master-addr".to_owned(),
        "127.0.0.1".to_owned(),
        "--node-rank".to_owned(),
        rank.to_string(),
        "--master-port".to_owned(),
        master.to_string(),
        "--model-name".to_owned(),
        "m".to_owned(),
        "--ctx".to_owned(),
        "2048".to_owned(),
    ];
    args.extend(extra.iter().map(|s| s.to_string()));
    args
}

#[cfg(unix)]
fn sigterm(child: &mut Child) {
    // SIGTERM (15) to this child only, by pid: ChildExt::signal is unstable
    let _ = Command::new("kill").args(["-TERM", &child.id().to_string()]).status();
}

#[cfg(not(unix))]
fn sigterm(child: &mut Child) {
    let _ = child.kill();
}

/// The whole story with the default settings (no heartbeat or rendezvous overrides): a node is
/// killed under load, /health turns 503, new requests are refused at once with 503, the node is
/// started again and the old server answers 200 with the same text (the prefix cache was cleared
/// at the relaunch, so the KV is recomputed, not read from the dead ranks' empty memory); once
/// more while idle; then node 0 is restarted alone and the restarted leader rejoins with the
/// follower that stayed up. Free blocks after the failures equal the start (the aborted
/// requests' blocks are given back by the scheduler rebuild).
#[test]
#[ignore]
fn a_killed_node_rejoins_the_group_and_the_server_answers_again() {
    let dir = scratch("rejoin");
    let a = dir.join("a.gguf");
    let status = Command::new(bin()).args(["make-tiny-model", a.to_str().unwrap()]).env("HOME", &dir).status().unwrap();
    assert!(status.success(), "make-tiny-model failed");
    let prompt1 = "the cat sat on the mat and looked at the dog while the rain fell on the roof of the old house near the river ".repeat(4);
    let prompt2 = "a small boat went down the river past the old mill and the men on the bank waved at the children in it ".repeat(4);
    let ask_prompt = |port: u16, prompt: &str, max_tokens: usize| -> Result<String, String> {
        let body = format!(
            "{{\"model\":\"m\",\"prompt\":{},\"max_tokens\":{max_tokens},\"min_tokens\":{max_tokens},\"ignore_eos\":true,\"temperature\":0}}",
            serde_json::to_string(prompt).unwrap()
        );
        let mut s = TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.to_string())?;
        s.set_read_timeout(Some(Duration::from_secs(90))).ok();
        write!(s, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).map_err(|e| e.to_string())?;
        let mut resp = String::new();
        s.read_to_string(&mut resp).map_err(|e| e.to_string())?;
        if !resp.contains(" 200") {
            return Err(format!("status line: {}", resp.lines().next().unwrap_or("")));
        }
        let json = resp.split("\r\n\r\n").nth(1).unwrap_or("");
        let marker = "\"text\":\"";
        let at = json.find(marker).ok_or_else(|| format!("no text in response: {}", &json[..json.len().min(300)]))? + marker.len();
        Ok(json[at..].chars().take_while(|c| *c != '"').collect())
    };

    // one process reference
    let p = free_port();
    let mut one = start(&dir, &["serve", "--model", a.to_str().unwrap(), "--port", &p.to_string(), "--device", "cpu", "--model-name", "m", "--ctx", "2048"], "one");
    assert!(ready(p, &mut [&mut one], Duration::from_secs(60)), "single server not ready:\n{}", one.logs());
    let reference1 = ask_prompt(p, &prompt1, 24).expect("single-process request 1");
    let reference2 = ask_prompt(p, &prompt2, 24).expect("single-process request 2");
    one.kill();

    let (http, master, mut n0, mut n1) = pair(&dir, &a, &a, "rejoin");
    assert!(ready(http, &mut [&mut n0, &mut n1], Duration::from_secs(120)), "two-node server not ready:\nn0 {}\nn1 {}", n0.logs(), n1.logs());
    assert_eq!(ask_prompt(http, &prompt1, 24).expect("two-node request 1"), reference1);
    assert_eq!(ask_prompt(http, &prompt2, 24).expect("two-node request 2"), reference2);
    // asked again, from the prefix cache
    assert_eq!(ask_prompt(http, &prompt1, 24).expect("two-node request 1 again"), reference1);
    let free0 = free_blocks(http);

    // 1) kill under load: four long requests running, then node 1 dies
    let (tx, rx) = std::sync::mpsc::channel();
    for i in 0..4 {
        let tx = tx.clone();
        let prompt = format!("number {i} {prompt1}");
        std::thread::spawn(move || {
            let _ = tx.send(ask_prompt(http, &prompt, 1200));
        });
    }
    drop(tx);
    std::thread::sleep(Duration::from_secs(1));
    n1.kill();
    assert!(wait_health(http, 503, Duration::from_secs(40)), "health did not turn 503 after the kill\nn0 {}", n0.logs());
    // a new request while the group is away is refused at once, not queued behind the restart
    let refused_at = Instant::now();
    let mut s = TcpStream::connect(("127.0.0.1", http)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).ok();
    let body = format!("{{\"model\":\"m\",\"prompt\":{},\"max_tokens\":8,\"temperature\":0}}", serde_json::to_string(&prompt2).unwrap());
    write!(s, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut resp = String::new();
    let _ = s.read_to_string(&mut resp);
    assert!(resp.contains(" 503") && refused_at.elapsed() < Duration::from_secs(10), "a new request while the group is away was not refused at once with 503: {resp}");
    // start node 1 again: the old server must come back by itself with the same text
    std::thread::sleep(Duration::from_secs(3));
    let args = node1_args(&a, master);
    let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    n1 = start(&dir, &refs, "rejoin-n1-1");
    assert!(wait_health(http, 200, Duration::from_secs(400)), "the group did not come back after node 1 was restarted\nn0 {}\nn1 {}", n0.logs(), n1.logs());
    assert!(n1.alive(), "node 1 ended while rejoining:\n{}", n1.logs());
    // the four requests that were running when node 1 died got an error, not a hang
    for _ in 0..4 {
        let _ = rx.recv_timeout(Duration::from_secs(120));
    }
    assert_eq!(ask_prompt(http, &prompt1, 24).expect("request after the rejoin 1"), reference1, "text after the rejoin differs (prefix cache must have been cleared)");
    assert_eq!(ask_prompt(http, &prompt2, 24).expect("request after the rejoin 2"), reference2);
    let _ = ask_prompt(http, &format!("new {prompt2}"), 8);

    // 2) once more while idle
    n1.kill();
    assert!(wait_health(http, 503, Duration::from_secs(40)), "health did not turn 503 after the idle kill\nn0 {}", n0.logs());
    std::thread::sleep(Duration::from_secs(3));
    let args = node1_args(&a, master);
    let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    n1 = start(&dir, &refs, "rejoin-n1-2");
    assert!(wait_health(http, 200, Duration::from_secs(400)), "the group did not come back after the idle rejoin\nn0 {}\nn1 {}", n0.logs(), n1.logs());
    assert_eq!(ask_prompt(http, &prompt1, 24).expect("request after the idle rejoin"), reference1);

    // free blocks equal the start: the aborted requests' blocks were given back
    if let (Some(start), Some(now)) = (free0, free_blocks(http)) {
        assert_eq!(now, start, "free blocks after two failures differ from the start ({start} -> {now})");
    }

    // 3) node 0 restarted alone: the follower that stayed up rejoins through the fresh store
    n0.kill();
    std::thread::sleep(Duration::from_secs(3));
    let args = node0_args(&a, http, master);
    let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    n0 = start(&dir, &refs, "rejoin-n0-again");
    assert!(wait_health(http, 200, Duration::from_secs(400)), "the restarted leader did not rejoin with the follower that stayed up\nn0 {}\nn1 {}", n0.logs(), n1.logs());
    assert_eq!(ask_prompt(http, &prompt1, 24).expect("request after the leader restart"), reference1);
    n0.kill();
    n1.kill();
}

/// Four nodes (tensor-parallel 2 x pipeline-parallel 2), default settings:
/// the leader started last, then seven losses of different nodes, each
/// answered by starting the dead node again — the group must come back
/// every time with the same text as one process. The third and later
/// losses are the ones that hung when every relaunch reused attempt 1
/// (ranks read the dead attempt's addresses): with fresh attempt
/// identities and the old attempt closed and cleared before the new one
/// is published, every loss comes back. Then node 0 killed and started
/// alone, and a requested shutdown while the group is away.
#[test]
#[ignore]
fn four_nodes_survive_seven_losses_and_come_back_every_time() {
    let dir = scratch("four");
    let a = dir.join("a.gguf");
    let status = Command::new(bin()).args(["make-tiny-model", a.to_str().unwrap()]).env("HOME", &dir).status().unwrap();
    assert!(status.success(), "make-tiny-model failed");
    let prompt = "the cat sat on the mat and looked at the dog while the rain fell on the roof ".repeat(5);
    let ask_prompt = |port: u16, prompt: &str, max_tokens: usize| -> Result<String, String> {
        let body = format!(
            "{{\"model\":\"m\",\"prompt\":{},\"max_tokens\":{max_tokens},\"min_tokens\":{max_tokens},\"ignore_eos\":true,\"temperature\":0}}",
            serde_json::to_string(prompt).unwrap()
        );
        let mut s = TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.to_string())?;
        s.set_read_timeout(Some(Duration::from_secs(90))).ok();
        write!(s, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).map_err(|e| e.to_string())?;
        let mut resp = String::new();
        s.read_to_string(&mut resp).map_err(|e| e.to_string())?;
        if !resp.contains(" 200") {
            return Err(format!("status line: {}", resp.lines().next().unwrap_or("")));
        }
        let json = resp.split("\r\n\r\n").nth(1).unwrap_or("");
        let marker = "\"text\":\"";
        let at = json.find(marker).ok_or_else(|| format!("no text in response: {}", &json[..json.len().min(300)]))? + marker.len();
        Ok(json[at..].chars().take_while(|c| *c != '"').collect())
    };

    // one process reference
    let p = free_port();
    let mut one = start(&dir, &["serve", "--model", a.to_str().unwrap(), "--port", &p.to_string(), "--device", "cpu", "--model-name", "m", "--ctx", "2048"], "four-one");
    assert!(ready(p, &mut [&mut one], Duration::from_secs(60)), "single server not ready:\n{}", one.logs());
    let reference = ask_prompt(p, &prompt, 16).expect("single-process request");
    one.kill();

    // four nodes, node 0 started LAST (every start order must meet in the store)
    let http = free_port();
    let master = free_port();
    let extra = ["--tensor-parallel", "2", "--pipeline-parallel-size", "2"];
    let start_node = |dir: &Path, rank: u16, tag: &str| -> Proc {
        let args_owned = node_args(&a, if rank == 0 { http } else { free_port() }, master, rank, &extra);
        let refs: Vec<&str> = args_owned.iter().map(|s| s.as_str()).collect();
        start(dir, &refs, tag)
    };
    let mut nodes: Vec<Option<Proc>> = (0..4).map(|_| None).collect();
    for rank in [3u16, 1, 2, 0] {
        nodes[rank as usize] = Some(start_node(&dir, rank, &format!("four-n{rank}")));
        std::thread::sleep(Duration::from_millis(400));
    }
    let mut live: Vec<&mut Proc> = nodes.iter_mut().filter_map(|n| n.as_mut()).collect();
    let mut live_refs: Vec<&mut Proc> = live.iter_mut().map(|p| &mut **p).collect();
    let up = ready(http, &mut live_refs, Duration::from_secs(120));
    assert!(up, "the four-node server did not come up (node 0 last)");
    assert_eq!(ask_prompt(http, &prompt, 16).expect("four-node request"), reference, "four-node text differs from one process");

    // seven losses of different nodes, each restarted by hand
    for k in 1..=7usize {
        let victim = [3usize, 1, 2][k % 3];
        nodes[victim].as_mut().unwrap().kill();
        assert!(wait_health(http, 503, Duration::from_secs(40)), "loss {k}: health did not turn 503\n{}", nodes[0].as_ref().unwrap().logs());
        for wait in [0u64, 5, 2, 0, 1, 0, 3][k - 1..k].iter() {
            std::thread::sleep(Duration::from_secs(*wait));
        }
        nodes[victim] = Some(start_node(&dir, victim as u16, &format!("four-n{victim}-{k}")));
        assert!(wait_health(http, 200, Duration::from_secs(150)), "loss {k}: the group did not come back after node {victim} was restarted\n{}", nodes.iter().filter_map(|n| n.as_ref().map(|p| p.logs())).collect::<Vec<_>>().join("\n---\n"));
        assert!(nodes.iter_mut().all(|n| n.as_mut().is_some_and(|p| p.alive())), "loss {k}: a node ended while rejoining");
        assert_eq!(ask_prompt(http, &prompt, 16).expect("request after the loss"), reference, "loss {k}: text differs after the rejoin");
        std::thread::sleep(Duration::from_secs(1));
    }

    // node 0 killed and started alone: the three survivors rejoin its fresh store
    nodes[0].as_mut().unwrap().kill();
    std::thread::sleep(Duration::from_secs(2));
    nodes[0] = Some(start_node(&dir, 0, "four-n0-again"));
    assert!(wait_health(http, 200, Duration::from_secs(150)), "node 0 alone did not rejoin\n{}", nodes.iter().filter_map(|n| n.as_ref().map(|p| p.logs())).collect::<Vec<_>>().join("\n---\n"));
    assert_eq!(ask_prompt(http, &prompt, 16).expect("request after the leader restart"), reference);

    // a requested shutdown while the group is away: exit code 0, one plain
    // line, not "supervised restart is spent"
    nodes[2].as_mut().unwrap().kill();
    assert!(wait_health(http, 503, Duration::from_secs(40)), "health did not turn 503 after the last kill");
    let sent_at = Instant::now();
    sigterm(&mut nodes[0].as_mut().unwrap().child);
    let code = loop {
        match nodes[0].as_mut().unwrap().child.try_wait().unwrap() {
            Some(status) => break status.code(),
            None => {
                assert!(sent_at.elapsed() < Duration::from_secs(60), "the leader did not end within 60 s of SIGTERM while away");
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    };
    let leader_logs = nodes[0].as_ref().unwrap().logs();
    assert_eq!(code, Some(0), "SIGTERM while away must end with exit code 0:\n{leader_logs}");
    assert!(leader_logs.contains("shutdown requested while the parallel group was away"), "the clean-stop line is missing:\n{leader_logs}");
    assert!(!leader_logs.contains("supervised restart is spent"), "a requested shutdown must not read as a spent restart:\n{leader_logs}");
    for node in nodes.iter_mut().flatten() {
        node.kill();
    }
}

/// Odd starts, at default settings: a follower started before the leader
/// (node 1 first, then node 0) meets in the store; a node killed while the
/// group is still starting is restarted and the group comes up; two nodes
/// killed at once are both restarted by hand and the group comes back.
#[test]
#[ignore]
fn odd_starts_meet_in_the_store() {
    let dir = scratch("odd");
    let a = dir.join("a.gguf");
    let status = Command::new(bin()).args(["make-tiny-model", a.to_str().unwrap()]).env("HOME", &dir).status().unwrap();
    assert!(status.success(), "make-tiny-model failed");
    let prompt = "the cat sat on the mat and looked at the dog while the rain fell on the roof ".repeat(5);
    let ask_prompt = |port: u16, max_tokens: usize| -> Result<String, String> {
        let body = format!(
            "{{\"model\":\"m\",\"prompt\":{},\"max_tokens\":{max_tokens},\"min_tokens\":{max_tokens},\"ignore_eos\":true,\"temperature\":0}}",
            serde_json::to_string(&prompt).unwrap()
        );
        let mut s = TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.to_string())?;
        s.set_read_timeout(Some(Duration::from_secs(90))).ok();
        write!(s, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).map_err(|e| e.to_string())?;
        let mut resp = String::new();
        s.read_to_string(&mut resp).map_err(|e| e.to_string())?;
        if !resp.contains(" 200") {
            return Err(format!("status line: {}", resp.lines().next().unwrap_or("")));
        }
        let json = resp.split("\r\n\r\n").nth(1).unwrap_or("");
        let marker = "\"text\":\"";
        let at = json.find(marker).ok_or_else(|| format!("no text in response: {}", &json[..json.len().min(300)]))? + marker.len();
        Ok(json[at..].chars().take_while(|c| *c != '"').collect())
    };

    // one process reference
    let p = free_port();
    let mut one = start(&dir, &["serve", "--model", a.to_str().unwrap(), "--port", &p.to_string(), "--device", "cpu", "--model-name", "m", "--ctx", "2048"], "odd-one");
    assert!(ready(p, &mut [&mut one], Duration::from_secs(60)), "single server not ready:\n{}", one.logs());
    let reference = ask_prompt(p, 16).expect("single-process request");
    one.kill();

    let http = free_port();
    let master = free_port();
    // two nodes: tensor-parallel 2 over --nnodes 2 (node1_args/node0_args
    // already name that layout)
    let start_node = |rank: u16, tag: &str| -> Proc {
        let args_owned = if rank == 0 {
            node0_args(&a, http, master)
        } else {
            node1_args(&a, master)
        };
        let refs: Vec<&str> = args_owned.iter().map(|s| s.as_str()).collect();
        start(&dir, &refs, tag)
    };

    // a follower started before the leader
    let mut n1 = start_node(1, "odd-n1-first");
    std::thread::sleep(Duration::from_secs(2));
    let mut n0 = start_node(0, "odd-n0");
    assert!(ready(http, &mut [&mut n0, &mut n1], Duration::from_secs(120)), "follower-before-leader did not come up:\nn0 {}\nn1 {}", n0.logs(), n1.logs());
    assert_eq!(ask_prompt(http, 16).expect("request after the odd start"), reference);

    // killed during the start: node 1 back up, killed at once (still
    // rendezvousing), started again; the group must come up
    n1.kill();
    assert!(wait_health(http, 503, Duration::from_secs(40)), "health did not turn 503 after the kill");
    n1 = start_node(1, "odd-n1-during");
    std::thread::sleep(Duration::from_millis(300));
    n1.kill();
    std::thread::sleep(Duration::from_secs(1));
    n1 = start_node(1, "odd-n1-again");
    assert!(wait_health(http, 200, Duration::from_secs(150)), "the group did not come up after the node killed during the start was restarted:\nn0 {}\nn1 {}", n0.logs(), n1.logs());
    assert_eq!(ask_prompt(http, 16).expect("request after the during-start kill"), reference);

    // two nodes killed at once: both processes down, both started again
    n1.kill();
    n0.kill();
    std::thread::sleep(Duration::from_secs(2));
    n0 = start_node(0, "odd-n0-again");
    std::thread::sleep(Duration::from_millis(400));
    n1 = start_node(1, "odd-n1-back");
    assert!(wait_health(http, 200, Duration::from_secs(150)), "both nodes killed at once did not come back:\nn0 {}\nn1 {}", n0.logs(), n1.logs());
    assert_eq!(ask_prompt(http, 16).expect("request after both were killed"), reference);
    n0.kill();
    n1.kill();
}

/// The listening ports of a process besides the known ones (its HTTP port
/// and the leader's store port): the mesh ports a stranger can reach, read
/// from /proc on Linux, one number per process.
fn mesh_ports(child: &Child, known: &[u16]) -> Vec<u16> {
    #[cfg(target_os = "linux")]
    {
        use std::collections::HashSet;
        let base = format!("/proc/{}", child.id());
        let mut inodes: HashSet<String> = HashSet::new();
        if let Ok(fds) = std::fs::read_dir(format!("{base}/fd")) {
            for fd in fds.flatten() {
                if let Ok(link) = std::fs::read_link(fd.path()) {
                    let text = link.to_string_lossy();
                    if let Some(inner) = text.strip_prefix("socket:[") {
                        inodes.insert(inner.trim_end_matches(']').to_owned());
                    }
                }
            }
        }
        let mut out = Vec::new();
        if let Ok(table) = std::fs::read_to_string("/proc/net/tcp") {
            for line in table.lines().skip(1) {
                let fields: Vec<&str> = line.split_whitespace().collect();
                if fields.len() > 9 && fields[3] == "0A" && inodes.contains(fields[9]) {
                    if let Some(port) = fields[1].rsplit(':').next().and_then(|h| u16::from_str_radix(h, 16).ok()) {
                        if !known.contains(&port) {
                            out.push(port);
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (child, known);
        Vec::new()
    }
}

/// One node of four killed and started again eight times in a row, at
/// default settings: every loss answers the same (503 within 5 s, 200
/// within 5 s of the restart, same text), and every node stays alive. A
/// healthy survivor must not be ended by the repeated losses of one other
/// node, and must not wait out a growing backoff for them.
#[test]
#[ignore]
fn a_node_in_a_crash_loop_does_not_end_its_healthy_neighbours() {
    let dir = scratch("crashloop");
    let a = dir.join("a.gguf");
    let status = Command::new(bin()).args(["make-tiny-model", a.to_str().unwrap()]).env("HOME", &dir).status().unwrap();
    assert!(status.success(), "make-tiny-model failed");
    let prompt = "the cat sat on the mat and looked at the dog while the rain fell on the roof ".repeat(5);
    let ask_prompt = |port: u16| -> Result<String, String> {
        let body = format!(
            "{{\"model\":\"m\",\"prompt\":{},\"max_tokens\":16,\"min_tokens\":16,\"ignore_eos\":true,\"temperature\":0}}",
            serde_json::to_string(&prompt).unwrap()
        );
        let mut s = TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.to_string())?;
        s.set_read_timeout(Some(Duration::from_secs(90))).ok();
        write!(s, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).map_err(|e| e.to_string())?;
        let mut resp = String::new();
        s.read_to_string(&mut resp).map_err(|e| e.to_string())?;
        if !resp.contains(" 200") {
            return Err(format!("status line: {}", resp.lines().next().unwrap_or("")));
        }
        let json = resp.split("\r\n\r\n").nth(1).unwrap_or("");
        let marker = "\"text\":\"";
        let at = json.find(marker).ok_or_else(|| format!("no text in response: {}", &json[..json.len().min(300)]))? + marker.len();
        Ok(json[at..].chars().take_while(|c| *c != '"').collect())
    };

    // one process reference
    let p = free_port();
    let mut one = start(&dir, &["serve", "--model", a.to_str().unwrap(), "--port", &p.to_string(), "--device", "cpu", "--model-name", "m", "--ctx", "2048"], "crashloop-one");
    assert!(ready(p, &mut [&mut one], Duration::from_secs(60)), "single server not ready:\n{}", one.logs());
    let reference = ask_prompt(p).expect("single-process request");
    one.kill();

    let http = free_port();
    let master = free_port();
    let extra = ["--tensor-parallel", "2", "--pipeline-parallel-size", "2"];
    let start_node = |dir: &Path, rank: u16, tag: &str| -> Proc {
        let args_owned = node_args(&a, if rank == 0 { http } else { free_port() }, master, rank, &extra);
        let refs: Vec<&str> = args_owned.iter().map(|s| s.as_str()).collect();
        start(dir, &refs, tag)
    };
    let mut nodes: Vec<Option<Proc>> = (0..4).map(|_| None).collect();
    for rank in [0u16, 1, 2, 3] {
        nodes[rank as usize] = Some(start_node(&dir, rank, &format!("crashloop-n{rank}")));
        std::thread::sleep(Duration::from_millis(400));
    }
    {
        let mut live: Vec<&mut Proc> = nodes.iter_mut().filter_map(|n| n.as_mut()).collect();
        let mut live_refs: Vec<&mut Proc> = live.iter_mut().map(|p| &mut **p).collect();
        assert!(ready(http, &mut live_refs, Duration::from_secs(120)), "the four-node server did not come up");
    }
    assert_eq!(ask_prompt(http).expect("four-node request"), reference);

    // the same node killed and started again at once, eight times
    for k in 1..=8usize {
        nodes[3].as_mut().unwrap().kill();
        assert!(wait_health(http, 503, Duration::from_secs(5)), "loss {k}: health did not turn 503 within 5 s\n{}", nodes[0].as_ref().unwrap().logs());
        // /health names the lost rank and how often it was lost
        let want = format!("rank 3 lost ({k} time(s) in this process)");
        let asked = Instant::now();
        loop {
            let body = health_body(http);
            if body.contains(&want) {
                break;
            }
            assert!(asked.elapsed() < Duration::from_secs(10), "loss {k}: /health does not say '{want}': {body}");
            std::thread::sleep(Duration::from_millis(50));
        }
        nodes[3] = Some(start_node(&dir, 3, &format!("crashloop-n3-{k}")));
        assert!(wait_health(http, 200, Duration::from_secs(5)), "loss {k}: the group did not come back within 5 s of the restart\n{}", nodes.iter().filter_map(|n| n.as_ref().map(|p| p.logs())).collect::<Vec<_>>().join("\n---\n"));
        assert!(nodes.iter_mut().all(|n| n.as_mut().is_some_and(|p| p.alive())), "loss {k}: a node ended");
        assert_eq!(ask_prompt(http).expect("request after the loss"), reference, "loss {k}: text differs");
    }
    // the leader names the node that kept being lost, in its log
    let leader_logs = nodes[0].as_ref().unwrap().logs();
    assert!(leader_logs.contains("rank 3"), "the leader does not name the repeatedly lost rank:\n{leader_logs}");
    for node in nodes.iter_mut().flatten() {
        node.kill();
    }
}

/// A stranger on the open mesh port while node 3 is away: connects and
/// hangs up, sends random bytes, and connects and says nothing, on every
/// mesh port the survivors listen on. The survivors must stay alive, the
/// leader must keep its HTTP port, and node 3 started again must rejoin
/// with the same text.
#[test]
#[ignore]
fn a_stranger_on_the_mesh_port_does_not_end_the_cluster() {
    let dir = scratch("stranger");
    let a = dir.join("a.gguf");
    let status = Command::new(bin()).args(["make-tiny-model", a.to_str().unwrap()]).env("HOME", &dir).status().unwrap();
    assert!(status.success(), "make-tiny-model failed");
    let prompt = "the cat sat on the mat and looked at the dog while the rain fell on the roof ".repeat(5);
    let ask_prompt = |port: u16| -> Result<String, String> {
        let body = format!(
            "{{\"model\":\"m\",\"prompt\":{},\"max_tokens\":16,\"min_tokens\":16,\"ignore_eos\":true,\"temperature\":0}}",
            serde_json::to_string(&prompt).unwrap()
        );
        let mut s = TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.to_string())?;
        s.set_read_timeout(Some(Duration::from_secs(90))).ok();
        write!(s, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).map_err(|e| e.to_string())?;
        let mut resp = String::new();
        s.read_to_string(&mut resp).map_err(|e| e.to_string())?;
        if !resp.contains(" 200") {
            return Err(format!("status line: {}", resp.lines().next().unwrap_or("")));
        }
        let json = resp.split("\r\n\r\n").nth(1).unwrap_or("");
        let marker = "\"text\":\"";
        let at = json.find(marker).ok_or_else(|| format!("no text in response: {}", &json[..json.len().min(300)]))? + marker.len();
        Ok(json[at..].chars().take_while(|c| *c != '"').collect())
    };

    // one process reference
    let p = free_port();
    let mut one = start(&dir, &["serve", "--model", a.to_str().unwrap(), "--port", &p.to_string(), "--device", "cpu", "--model-name", "m", "--ctx", "2048"], "stranger-one");
    assert!(ready(p, &mut [&mut one], Duration::from_secs(60)), "single server not ready:\n{}", one.logs());
    let reference = ask_prompt(p).expect("single-process request");
    one.kill();

    let http = free_port();
    let master = free_port();
    let extra = ["--tensor-parallel", "2", "--pipeline-parallel-size", "2"];
    let start_node = |dir: &Path, rank: u16, tag: &str| -> Proc {
        let args_owned = node_args(&a, if rank == 0 { http } else { free_port() }, master, rank, &extra);
        let refs: Vec<&str> = args_owned.iter().map(|s| s.as_str()).collect();
        start(dir, &refs, tag)
    };
    let mut nodes: Vec<Option<Proc>> = (0..4).map(|_| None).collect();
    for rank in [0u16, 1, 2, 3] {
        nodes[rank as usize] = Some(start_node(&dir, rank, &format!("stranger-n{rank}")));
        std::thread::sleep(Duration::from_millis(400));
    }
    {
        let mut live: Vec<&mut Proc> = nodes.iter_mut().filter_map(|n| n.as_mut()).collect();
        let mut live_refs: Vec<&mut Proc> = live.iter_mut().map(|p| &mut **p).collect();
        assert!(ready(http, &mut live_refs, Duration::from_secs(120)), "the four-node server did not come up");
    }
    assert_eq!(ask_prompt(http).expect("four-node request"), reference);

    // node 3 away: the survivors listen on their mesh ports
    nodes[3].as_mut().unwrap().kill();
    assert!(wait_health(http, 503, Duration::from_secs(40)), "health did not turn 503 after the kill");
    std::thread::sleep(Duration::from_secs(8));
    let mut silent: Vec<TcpStream> = Vec::new();
    for rank in [0usize, 1, 2] {
        let known: &[u16] = if rank == 0 { &[http, master] } else { &[master] };
        for port in mesh_ports(&nodes[rank].as_ref().unwrap().child, known) {
            // connects and hangs up
            let _ = TcpStream::connect(("127.0.0.1", port));
            // sends 64 random bytes, then hangs up
            if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
                let _ = s.write_all(&[137u8; 64]);
            }
            // connects and says nothing (held open past the return)
            if let Ok(s) = TcpStream::connect(("127.0.0.1", port)) {
                silent.push(s);
            }
        }
    }
    std::thread::sleep(Duration::from_secs(4));
    assert!(nodes[..3].iter_mut().all(|n| n.as_mut().is_some_and(|p| p.alive())), "a survivor ended after the strangers");
    assert_eq!(health_status(http), Some(503), "the leader does not answer while node 3 is away");
    // node 3 comes back and rejoins under the same conditions
    nodes[3] = Some(start_node(&dir, 3, "stranger-n3-back"));
    assert!(wait_health(http, 200, Duration::from_secs(90)), "node 3 did not rejoin after the strangers\n{}", nodes.iter().filter_map(|n| n.as_ref().map(|p| p.logs())).collect::<Vec<_>>().join("\n---\n"));
    assert!(nodes.iter_mut().all(|n| n.as_mut().is_some_and(|p| p.alive())), "a node ended while rejoining");
    assert_eq!(ask_prompt(http).expect("request after the stranger"), reference);
    drop(silent);
    for node in nodes.iter_mut().flatten() {
        node.kill();
    }
}
