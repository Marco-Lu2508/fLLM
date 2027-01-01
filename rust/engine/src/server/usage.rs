//! Append-only usage records: one JSON object per line per finished request, with the
//! tenant (key id and label), the model, the token counts (prompt, completion, cached)
//! and the time. No prompt text is stored unless `FLLM_USAGE_INCLUDE_PROMPT=1` /
//! `--usage-include-prompt` is set; the export then still never carries it, the flag
//! only decides what lands in the file.
//!
//! The writer is a bounded queue in front of one background thread: requests never wait
//! for the disk, and when the queue is full the oldest records are dropped and counted
//! (a usage record is worth less than a token). `records_dropped` shows in `/metrics`
//! and in the export header, so loss is visible, never silent.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

/// Capacity of the writer queue in records.
const QUEUE_CAPACITY: usize = 8192;

/// One finished request.
#[derive(Clone, Debug)]
pub struct UsageRecord {
    pub ts: u64,
    pub tenant_id: String,
    pub tenant_label: String,
    pub model: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub latency_ms: u64,
    pub status: u16,
    /// Kept only when the include-prompt switch is on; never exported.
    pub prompt_text: Option<String>,
}

impl UsageRecord {
    fn to_json(&self) -> serde_json::Value {
        let mut row = serde_json::json!({
            "ts": self.ts,
            "tenant_id": self.tenant_id,
            "tenant_label": self.tenant_label,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "latency_ms": self.latency_ms,
            "status": self.status,
        });
        if let Some(text) = &self.prompt_text {
            row["prompt_text"] = serde_json::Value::String(text.clone());
        }
        row
    }
}

enum Message {
    Record(UsageRecord),
    /// Flush request: the thread answers after everything queued before it is on disk.
    Flush { done: mpsc::Sender<()> },
    Stop,
}

impl Drop for UsageLog {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.try_send(Message::Stop);
        }
    }
}

pub struct UsageLog {
    tx: Option<mpsc::SyncSender<Message>>,
    dropped: Arc<AtomicU64>,
    written: Arc<AtomicU64>,
    include_prompt: bool,
    path: PathBuf,
}

impl UsageLog {
    /// Opens the append-only file and starts the writer thread. `include_prompt` keeps the
    /// prompt text in the file (off by default). When the file cannot be opened the log is
    /// disabled and [`Self::available`] says so; records are then dropped and counted.
    pub fn open(path: &Path, include_prompt: bool) -> UsageLog {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let file = std::fs::OpenOptions::new().create(true).append(true).open(path).ok();
        let dropped = Arc::new(AtomicU64::new(0));
        let written = Arc::new(AtomicU64::new(0));
        let tx = file.map(|file| {
            let (tx, rx) = mpsc::sync_channel::<Message>(QUEUE_CAPACITY);
            let written_thread = written.clone();
            std::thread::Builder::new()
                .name("fllm-usage".into())
                .spawn(move || writer_loop(file, rx, written_thread))
                .ok();
            tx
        });
        UsageLog { tx, dropped, written, include_prompt, path: path.to_path_buf() }
    }

    /// Whether records reach a file (false after an open failure at start).
    pub fn available(&self) -> bool {
        self.tx.is_some()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn include_prompt(&self) -> bool {
        self.include_prompt
    }

    /// Records dropped because the queue was full (or the file never opened).
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Records written to the file so far.
    pub fn written(&self) -> u64 {
        self.written.load(Ordering::Relaxed)
    }

    /// Queues one record without blocking. A full queue drops this record and counts it.
    pub fn record(&self, mut record: UsageRecord) {
        if !self.include_prompt {
            record.prompt_text = None;
        }
        let Some(tx) = &self.tx else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        };
        match tx.try_send(Message::Record(record)) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Waits until everything queued so far is on disk (used by the export routes and tests).
    pub fn flush(&self) {
        let Some(tx) = &self.tx else { return };
        let (done, rx) = mpsc::channel();
        if tx.send(Message::Flush { done }).is_ok() {
            let _ = rx.recv();
        }
    }

    /// Reads at most the last `max_records` records (the tail of the file), for the
    /// aggregated `/admin/usage` view: seeks to `max_bytes_from_end` before the end
    /// instead of reading the whole (possibly multi-GB) file. Prompt text is stripped
    /// like in `read_back`.
    pub fn read_tail(&self, max_records: usize, max_bytes_from_end: u64) -> Result<Vec<UsageRecord>, String> {
        use std::io::{Read, Seek, SeekFrom};
        self.flush();
        let mut file = std::fs::File::open(&self.path).map_err(|e| format!("cannot read the usage file: {e}"))?;
        let len = file.metadata().map_err(|e| format!("cannot read the usage file: {e}"))?.len();
        let start = len.saturating_sub(max_bytes_from_end);
        if start > 0 {
            file.seek(SeekFrom::Start(start)).map_err(|e| format!("cannot read the usage file: {e}"))?;
        }
        let mut text = String::new();
        file.read_to_string(&mut text).map_err(|e| format!("cannot read the usage file: {e}"))?;
        let mut lines: Vec<&str> = text.lines().filter(|line| !line.trim().is_empty()).collect();
        // a seek into the middle of the file leaves a partial first line: drop it
        if start > 0 && !lines.is_empty() {
            lines.remove(0);
        }
        if lines.len() > max_records {
            lines.drain(..lines.len() - max_records);
        }
        let mut out = Vec::with_capacity(lines.len());
        for line in lines {
            let row: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("damaged usage record: {e}"))?;
            out.push(UsageRecord {
                ts: row["ts"].as_u64().unwrap_or(0),
                tenant_id: row["tenant_id"].as_str().unwrap_or("").to_owned(),
                tenant_label: row["tenant_label"].as_str().unwrap_or("").to_owned(),
                model: row["model"].as_str().unwrap_or("").to_owned(),
                prompt_tokens: row["prompt_tokens"].as_u64().unwrap_or(0),
                completion_tokens: row["completion_tokens"].as_u64().unwrap_or(0),
                cached_tokens: row["cached_tokens"].as_u64().unwrap_or(0),
                latency_ms: row["latency_ms"].as_u64().unwrap_or(0),
                status: row["status"].as_u64().unwrap_or(0) as u16,
                prompt_text: None,
            });
        }
        Ok(out)
    }

    /// Reads every record of the file back (after a flush), for the export routes.
    /// Records with `prompt_text` are returned without the text: an export never
    /// carries prompt text, whatever the include-prompt switch says.
    pub fn read_back(&self) -> Result<Vec<UsageRecord>, String> {
        self.flush();
        let text = std::fs::read_to_string(&self.path).map_err(|e| format!("cannot read the usage file: {e}"))?;
        let mut out = Vec::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let row: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("damaged usage record: {e}"))?;
            out.push(UsageRecord {
                ts: row["ts"].as_u64().unwrap_or(0),
                tenant_id: row["tenant_id"].as_str().unwrap_or("").to_owned(),
                tenant_label: row["tenant_label"].as_str().unwrap_or("").to_owned(),
                model: row["model"].as_str().unwrap_or("").to_owned(),
                prompt_tokens: row["prompt_tokens"].as_u64().unwrap_or(0),
                completion_tokens: row["completion_tokens"].as_u64().unwrap_or(0),
                cached_tokens: row["cached_tokens"].as_u64().unwrap_or(0),
                latency_ms: row["latency_ms"].as_u64().unwrap_or(0),
                status: row["status"].as_u64().unwrap_or(0) as u16,
                prompt_text: None,
            });
        }
        Ok(out)
    }
}

fn writer_loop(mut file: std::fs::File, rx: mpsc::Receiver<Message>, written: Arc<AtomicU64>) {
    let mut pending: Vec<UsageRecord> = Vec::new();
    let mut flush = |pending: &mut Vec<UsageRecord>| {
        if pending.is_empty() {
            return;
        }
        let mut text = String::new();
        for record in pending.iter() {
            text.push_str(&record.to_json().to_string());
            text.push('\n');
        }
        if file.write_all(text.as_bytes()).is_ok() {
            let _ = file.flush();
            written.fetch_add(pending.len() as u64, Ordering::Relaxed);
        }
        pending.clear();
    };
    loop {
        match rx.recv() {
            Ok(Message::Record(record)) => {
                pending.push(record);
                let mut flush_request: Option<mpsc::Sender<()>> = None;
                loop {
                    match rx.try_recv() {
                        Ok(Message::Record(more)) => {
                            pending.push(more);
                            if pending.len() >= 512 {
                                break;
                            }
                        }
                        Ok(Message::Flush { done }) => {
                            flush_request = Some(done);
                            break;
                        }
                        Ok(Message::Stop) => {
                            flush(&mut pending);
                            return;
                        }
                        Err(_) => break,
                    }
                }
                flush(&mut pending);
                if let Some(done) = flush_request {
                    let _ = done.send(());
                }
            }
            Ok(Message::Flush { done }) => {
                flush(&mut pending);
                let _ = done.send(());
            }
            Ok(Message::Stop) => {
                flush(&mut pending);
                return;
            }
            Err(_) => {
                flush(&mut pending);
                return;
            }
        }
    }
}

/// Sums records per tenant and model, with totals. Pure function for the export routes.
pub fn aggregate(records: &[UsageRecord]) -> Vec<serde_json::Value> {
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut index: std::collections::HashMap<(String, String), usize> = std::collections::HashMap::new();
    for record in records {
        let key = (record.tenant_id.clone(), record.model.clone());
        let position = *index.entry(key).or_insert_with(|| {
            rows.push(serde_json::json!({
                "tenant_id": record.tenant_id,
                "tenant_label": record.tenant_label,
                "model": record.model,
                "requests": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "latency_ms_total": 0,
            }));
            rows.len() - 1
        });
        let row = &mut rows[position];
        if record.status >= 400 {
            row["errors"] = serde_json::json!(row["errors"].as_u64().unwrap_or(0) + 1);
        }
        row["requests"] = serde_json::json!(row["requests"].as_u64().unwrap_or(0) + 1);
        row["prompt_tokens"] = serde_json::json!(row["prompt_tokens"].as_u64().unwrap_or(0) + record.prompt_tokens);
        row["completion_tokens"] = serde_json::json!(row["completion_tokens"].as_u64().unwrap_or(0) + record.completion_tokens);
        row["cached_tokens"] = serde_json::json!(row["cached_tokens"].as_u64().unwrap_or(0) + record.cached_tokens);
        row["latency_ms_total"] = serde_json::json!(row["latency_ms_total"].as_u64().unwrap_or(0) + record.latency_ms);
    }
    rows
}

/// The usage file as CSV (header row plus one record per line, prompt text never included).
pub fn to_csv(records: &[UsageRecord]) -> String {
    let mut out = String::from("ts,tenant_id,tenant_label,model,prompt_tokens,completion_tokens,cached_tokens,latency_ms,status\n");
    for record in records {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{},{}\n",
            record.ts,
            csv_field(&record.tenant_id),
            csv_field(&record.tenant_label),
            csv_field(&record.model),
            record.prompt_tokens,
            record.completion_tokens,
            record.cached_tokens,
            record.latency_ms,
            record.status,
        ));
    }
    out
}

fn csv_field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_owned()
    }
}

/// The shared usage log of the process (set at start when `--usage-log` is given).
static SHARED: Mutex<Option<Arc<UsageLog>>> = Mutex::new(None);

pub fn set_shared(log: Arc<UsageLog>) {
    *SHARED.lock().unwrap_or_else(|e| e.into_inner()) = Some(log);
}

pub fn shared() -> Option<Arc<UsageLog>> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(ts: u64) -> UsageRecord {
        UsageRecord {
            ts,
            tenant_id: "key-3".into(),
            tenant_label: "team-a".into(),
            model: "llama".into(),
            prompt_tokens: 100,
            completion_tokens: 20,
            cached_tokens: 40,
            latency_ms: 250,
            status: 200,
            prompt_text: None,
        }
    }

    #[test]
    fn records_round_trip_and_export_without_prompt_text() {
        let dir = std::env::temp_dir().join(format!("fllm-usage-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("usage.jsonl");
        let log = UsageLog::open(&path, false);
        assert!(log.available());
        let mut record = sample(1_700_000_000);
        record.prompt_text = Some("secret prompt".into());
        log.record(record);
        log.record(sample(1_700_000_060));
        let back = log.read_back().unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].cached_tokens, 40);
        assert!(back[0].prompt_text.is_none(), "the include-prompt switch is off: the text is not kept");
        let csv = to_csv(&back);
        assert!(csv.starts_with("ts,tenant_id,tenant_label,model,"), "{csv}");
        assert!(!csv.contains("secret prompt"), "exports never carry prompt text: {csv}");
        let rows = aggregate(&back);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["requests"], 2);
        assert_eq!(rows[0]["prompt_tokens"], 200);
        assert_eq!(rows[0]["completion_tokens"], 40);
        assert_eq!(rows[0]["cached_tokens"], 80);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_text_is_kept_only_with_the_switch_and_never_exported() {
        let dir = std::env::temp_dir().join(format!("fllm-usage-prompt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("usage.jsonl");
        let log = UsageLog::open(&path, true);
        let mut record = sample(1_700_000_000);
        record.prompt_text = Some("kept prompt".into());
        log.record(record);
        log.flush();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("kept prompt"), "the switch keeps the text in the file: {text}");
        let back = log.read_back().unwrap();
        assert!(back[0].prompt_text.is_none(), "read_back strips the text for exports");
        assert!(!to_csv(&back).contains("kept prompt"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
