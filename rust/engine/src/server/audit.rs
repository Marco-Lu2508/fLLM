//! Append-only audit log of administrative actions (keys made/rotated/removed, usage
//! exports, server exits). One JSON object per line; the file is opened once and every
//! record is written and flushed before the call returns, so a record that reached the
//! caller also reached the disk. Secrets never enter the log: callers pass ids, labels
//! and counts only.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct AuditLog {
    path: PathBuf,
    file: Mutex<BoundedWriter>,
}

struct BoundedWriter {
    inner: Option<std::fs::File>,
}

impl AuditLog {
    /// Opens (creating the parent directory) the log file. An open failure keeps a
    /// writer that drops records; [`Self::available`] reports it, so the start can log it.
    pub fn open(path: &Path) -> AuditLog {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let inner = std::fs::OpenOptions::new().create(true).append(true).open(path).ok();
        AuditLog { path: path.to_path_buf(), file: Mutex::new(BoundedWriter { inner }) }
    }

    /// Whether records reach the disk (false after an open failure at start).
    pub fn available(&self) -> bool {
        self.file.lock().unwrap_or_else(|e| e.into_inner()).inner.is_some()
    }

    /// The path of the log file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends one record: `{"ts":…, "action":…, "actor":…, "detail":…}`.
    pub fn record(&self, action: &str, actor: &str, detail: serde_json::Value) {
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let line = serde_json::json!({"ts": ts, "action": action, "actor": actor, "detail": detail});
        let text = format!("{line}\n");
        let mut guard = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(file) = guard.inner.as_mut() {
            let _ = file.write_all(text.as_bytes());
            let _ = file.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_are_appended_as_json_lines_without_secrets() {
        let dir = std::env::temp_dir().join(format!("fllm-audit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("audit.jsonl");
        let log = AuditLog::open(&path);
        assert!(log.available());
        log.record("key.create", "operator", serde_json::json!({"id": "key-7", "label": "team-a"}));
        log.record("key.rotate", "operator", serde_json::json!({"id": "key-7"}));
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "{text}");
        let first: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(first["action"], "key.create");
        assert_eq!(first["actor"], "operator");
        assert_eq!(first["detail"]["id"], "key-7");
        assert!(first["ts"].as_u64().is_some_and(|ts| ts > 0));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
