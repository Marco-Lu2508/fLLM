//! Recurrent-state checkpoints on disk, beside the KV blocks of `mem::kv_tier`, so that a conversation of a model with recurrent
//! layers survives a restart of the server: its KV blocks come back through the disk tier as before, and its state comes back from
//! the file of the checkpointed boundary.
//!
//! One file per checkpoint (`<chain hash>.state` in the tier directory, which already carries the model identity in its folder
//! name). The file is versioned and carries the engine identity beside the checkpoint's own fingerprint: a file of another model,
//! another version or a broken one is ignored with a log line by the caller, never read as a state. Layout (little endian):
//!
//! ```text
//! magic "FLLMST01" | version u32 | fingerprint len u32 | fingerprint | chain hash u64 | token count u64 |
//! payload len u64 | salted flag u8 | payload checksum u64 (FNV-1a over the payload) | payload
//! (exact snapshot bytes, `CachedSequenceSnapshot::encode_exact`)
//! ```
//!
//! Only checkpoints of requests without a `cache_salt` are written (the salt is not known after a restart, the privacy rule of the
//! KV tier): the chain hash of a salted checkpoint can never be recomputed by a later server, so its file would be dead weight that
//! names a tenant's prompt length. The salt of the deployment itself (`FLLM_PREFIX_SALT`) is inside the chain hash and stays valid
//! across restarts of the same deployment, exactly as for KV blocks.
use crate::mem::kv_tier::{KvTier, STATE_FORMAT_VERSION, STATE_MAGIC};
use std::path::Path;

/// Fixed part of a state file (without the fingerprint text).
pub const HEADER: usize = 8 + 4 + 4 + 8 + 8 + 8 + 1 + 8;

/// FNV-1a over the payload: one flipped byte in the payload is noticed on read.
pub fn payload_checksum(payload: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in payload {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// What one state file carries besides its payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateFile {
    pub fingerprint: String,
    pub hash: u64,
    pub tokens: usize,
    pub salted: bool,
    pub payload: Vec<u8>,
}

/// Builds the file bytes of one checkpoint (the spill thread writes them; encoding a 100 MiB state must not sit on the step thread).
pub fn encode_file(fingerprint: &str, hash: u64, tokens: usize, salted: bool, payload: &[u8]) -> Vec<u8> {
    let mut buffer = Vec::with_capacity(HEADER + fingerprint.len() + payload.len());
    buffer.extend_from_slice(STATE_MAGIC);
    buffer.extend_from_slice(&STATE_FORMAT_VERSION.to_le_bytes());
    buffer.extend_from_slice(&(fingerprint.len() as u32).to_le_bytes());
    buffer.extend_from_slice(fingerprint.as_bytes());
    buffer.extend_from_slice(&hash.to_le_bytes());
    buffer.extend_from_slice(&(tokens as u64).to_le_bytes());
    buffer.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    buffer.push(u8::from(salted));
    buffer.extend_from_slice(&payload_checksum(payload).to_le_bytes());
    buffer.extend_from_slice(payload);
    buffer
}

/// Writes one checkpoint and returns the hashes whose files were deleted to make room (the caller drops them from its index).
pub fn write(tier: &KvTier, fingerprint: &str, hash: u64, tokens: usize, salted: bool, payload: &[u8]) -> Vec<u64> {
    let buffer = encode_file(fingerprint, hash, tokens, salted, payload);
    tier.spill_state(hash, &buffer)
}

/// Parses only the header fields (fingerprint, tokens, salted) of a file that may be longer than `buffer`.
pub fn parse_header(buffer: &[u8], hash: u64) -> Result<(String, usize, bool), String> {
    if buffer.len() < 16 || &buffer[..8] != STATE_MAGIC {
        return Err("not a state checkpoint file".into());
    }
    let version = u32::from_le_bytes(buffer[8..12].try_into().unwrap());
    if version != STATE_FORMAT_VERSION {
        return Err(format!("state format version {version}, this build reads {STATE_FORMAT_VERSION}"));
    }
    let name_len = u32::from_le_bytes(buffer[12..16].try_into().unwrap()) as usize;
    let fixed = 16 + name_len + 8 + 8 + 8 + 1 + 8;
    if buffer.len() < fixed {
        return Err("truncated state checkpoint file".into());
    }
    let fingerprint = String::from_utf8_lossy(&buffer[16..16 + name_len]).into_owned();
    let at = 16 + name_len;
    let stored = u64::from_le_bytes(buffer[at..at + 8].try_into().unwrap());
    if stored != hash {
        return Err("state checkpoint file carries another chain hash".into());
    }
    let tokens = u64::from_le_bytes(buffer[at + 8..at + 16].try_into().unwrap()) as usize;
    Ok((fingerprint, tokens, buffer[at + 24] != 0))
}

/// Reads one checkpoint file and checks it against `fingerprint`. `Err` says why the file was refused (foreign, wrong version,
/// truncated); the caller logs it and goes on without the checkpoint, which costs a re-read of the prompt and nothing else.
pub fn read(tier: &KvTier, fingerprint: &str, hash: u64) -> Result<StateFile, String> {
    let buffer = tier.load_state(hash).ok_or_else(|| "no state file".to_string())?;
    let parsed = parse(&buffer, hash).map_err(|why| format!("state checkpoint {hash:016x}: {why}"))?;
    if parsed.fingerprint != fingerprint {
        return Err(format!("state checkpoint {hash:016x}: written for another model or engine identity"));
    }
    if parsed.salted {
        return Err(format!("state checkpoint {hash:016x}: written for a salted request namespace and not reusable"));
    }
    Ok(parsed)
}

/// Checks the header of one file buffer and returns what it carries.
pub fn parse(buffer: &[u8], hash: u64) -> Result<StateFile, String> {
    if buffer.len() < 16 || &buffer[..8] != STATE_MAGIC {
        return Err("not a state checkpoint file".into());
    }
    let version = u32::from_le_bytes(buffer[8..12].try_into().unwrap());
    if version != STATE_FORMAT_VERSION {
        return Err(format!("state format version {version}, this build reads {STATE_FORMAT_VERSION}"));
    }
    let name_len = u32::from_le_bytes(buffer[12..16].try_into().unwrap()) as usize;
    let fixed = 16 + name_len + 8 + 8 + 8 + 1 + 8;
    if buffer.len() < fixed {
        return Err("truncated state checkpoint file".into());
    }
    let fingerprint = String::from_utf8_lossy(&buffer[16..16 + name_len]).into_owned();
    let at = 16 + name_len;
    let stored = u64::from_le_bytes(buffer[at..at + 8].try_into().unwrap());
    let tokens = u64::from_le_bytes(buffer[at + 8..at + 16].try_into().unwrap()) as usize;
    let payload_len = u64::from_le_bytes(buffer[at + 16..at + 24].try_into().unwrap()) as usize;
    let salted = buffer[at + 24] != 0;
    let checksum = u64::from_le_bytes(buffer[at + 25..at + 33].try_into().unwrap());
    if stored != hash {
        return Err("state checkpoint file carries another chain hash".into());
    }
    if buffer.len() != fixed + payload_len {
        return Err("truncated or overlong state checkpoint file".into());
    }
    if payload_checksum(&buffer[fixed..]) != checksum {
        return Err("state checkpoint payload checksum does not match (a byte changed on disk)".into());
    }
    Ok(StateFile { fingerprint, hash, tokens, salted, payload: buffer[fixed..].to_vec() })
}

/// The fingerprint a state file is written under and read back with: the KV identity of the runtime (weights, KV geometry, block
/// size) plus the recurrent state layout, so a build with another layout never reads the file as its own.
pub fn fingerprint(kv_identity: &str) -> String {
    format!("{kv_identity}|state-v{STATE_FORMAT_VERSION}")
}

/// Every state file of the tier whose header parses, with the hash it is named by. Only headers are read (a listing must not
/// take the whole 2 GiB budget into RAM); broken files are skipped here, `read` names the reason when one is asked for.
pub fn entries(tier: &KvTier) -> Vec<(u64, String, usize)> {
    tier.state_entries()
        .into_iter()
        .filter_map(|(hash, _)| {
            let (fingerprint, tokens, _salted) = tier.read_state_header(hash)?;
            Some((hash, fingerprint, tokens))
        })
        .collect()
}

/// Whether `path` is a file of this store (for tests and tools that scan the directory).
pub fn is_state_file(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some("state")
}

#[cfg(test)]
mod tests {
    use super::*;
    fn temporary(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("fllm-state-disk-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_state_file_round_trips_and_a_foreign_one_is_refused() {
        let tier = KvTier::at(temporary("roundtrip"), 1 << 20);
        assert!(write(&tier, "model|kv", 0xabc, 48, false, b"state bytes").is_empty() || tier.has_state(0xabc));
        let read_back = read(&tier, "model|kv", 0xabc).unwrap();
        assert_eq!((read_back.tokens, read_back.payload.as_slice()), (48, &b"state bytes"[..]));
        assert!(read(&tier, "other|kv", 0xabc).unwrap_err().contains("another model"));
        // a salted checkpoint file is never reusable after a restart
        assert!(write(&tier, "model|kv", 0xdef, 16, true, b"x").is_empty() || tier.has_state(0xdef));
        assert!(read(&tier, "model|kv", 0xdef).unwrap_err().contains("salted"));
        // foreign and truncated files are refused by name
        let path = tier.dir().unwrap().join("0000000000000100.state");
        std::fs::write(&path, b"not a state").unwrap();
        assert!(read(&tier, "model|kv", 0x100).unwrap_err().contains("not a state"));
        let mut torn = Vec::new();
        torn.extend_from_slice(STATE_MAGIC);
        assert!(parse(&torn, 1).is_err());
    }

    #[test]
    fn a_changed_payload_byte_is_noticed_by_the_checksum() {
        let tier = KvTier::at(temporary("checksum"), 1 << 20);
        write(&tier, "model|kv", 0x55, 16, false, b"payload bytes here");
        let path = tier.dir().unwrap().join("0000000000000055.state");
        let mut bytes = std::fs::read(&path).unwrap();
        let n = bytes.len();
        bytes[n - 1] ^= 0x41;
        std::fs::write(&path, &bytes).unwrap();
        assert!(read(&tier, "model|kv", 0x55).unwrap_err().contains("checksum"), "one flipped byte must be noticed");
    }

    #[test]
    fn the_state_budget_drops_the_oldest_file() {
        let tier = KvTier::at(temporary("budget"), 1 << 20).with_state_max(88);
        write(&tier, "m", 1, 16, false, &[0u8; 200]);
        assert!(!tier.has_state(1), "a file larger than the budget alone is refused");
        write(&tier, "m", 2, 16, false, b"ok");
        assert!(tier.has_state(2));
        assert_eq!(entries(&tier).len(), 1);
        // a second file that only fits when the first makes room; the oldest goes
        std::thread::sleep(std::time::Duration::from_millis(12));
        write(&tier, "m", 3, 16, false, b"ok2");
        assert!(!tier.has_state(2), "the oldest state file went first");
        assert!(tier.has_state(3));
    }
}
