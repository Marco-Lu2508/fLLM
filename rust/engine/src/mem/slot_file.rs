//! A whole slot snapshot on disk: the prompt tokens, every cached KV block of the prompt (the `KvChain` of
//! `kv_transfer`), the recurrent-state checkpoint at the end of the prompt when the model has one, and the model
//! identity. Layout (little endian), versioned like the state files:
//!
//! ```text
//! magic "FLLMSLOT" | version u32 | fingerprint len u32 | fingerprint | block size u64 |
//! token count u64 | tokens i64* | chain len u64 | chain bytes (KvChain::encode) |
//! state flag u8 | state payload len u64 | payload checksum u64 | state payload | checkpoint tokens u64
//! ```
//!
//! The fingerprint binds the file to the weights and the KV geometry (`InferenceRuntime::kv_fingerprint`): a file of
//! another model or another KV layout is refused by name, never read as this model's cache. The chain inside is the
//! salt-0 namespace only: a slot whose prompt was read under a `cache_salt` cannot be saved, because the file would
//! name blocks nobody else may reuse and its chain hashes could never be recomputed after a restart.
use crate::kv_transfer::KvChain;

const SLOT_MAGIC: &[u8; 8] = b"FLLMSLOT";
/// Slot file format version: bump on any layout change; a file of another version is refused by name.
pub const SLOT_FORMAT_VERSION: u32 = 1;

/// One slot snapshot, parsed.
#[derive(Debug)]
pub struct SlotFile {
    pub fingerprint: String,
    pub block_size: usize,
    pub tokens: Vec<i64>,
    pub chain: KvChain,
    /// Exact recurrent-state bytes at the end of the prompt, when the model has recurrent layers (empty payload and
    /// `checkpoint_tokens` 0 for a stateless model, whose snapshot is its KV chain alone).
    pub state_payload: Vec<u8>,
    pub checkpoint_tokens: usize,
}

/// Encodes one slot snapshot.
pub fn encode(
    fingerprint: &str,
    block_size: usize,
    tokens: &[i64],
    chain: &KvChain,
    state_payload: &[u8],
    checkpoint_tokens: usize,
) -> Vec<u8> {
    let chain_bytes = chain.encode();
    let mut out = Vec::with_capacity(64 + fingerprint.len() + tokens.len() * 8 + chain_bytes.len() + state_payload.len());
    out.extend_from_slice(SLOT_MAGIC);
    out.extend_from_slice(&SLOT_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(fingerprint.len() as u32).to_le_bytes());
    out.extend_from_slice(fingerprint.as_bytes());
    out.extend_from_slice(&(block_size as u64).to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for token in tokens {
        out.extend_from_slice(&token.to_le_bytes());
    }
    out.extend_from_slice(&(chain_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&chain_bytes);
    out.push(u8::from(!state_payload.is_empty() || checkpoint_tokens > 0));
    out.extend_from_slice(&(state_payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&crate::mem::state_disk::payload_checksum(state_payload).to_le_bytes());
    out.extend_from_slice(state_payload);
    out.extend_from_slice(&(checkpoint_tokens as u64).to_le_bytes());
    out
}

/// Parses and checks one slot snapshot against the fingerprint and block size this runtime runs. `Err` names the reason.
pub fn decode(bytes: &[u8], fingerprint: &str, block_size: usize) -> Result<SlotFile, String> {
    let mut at = 0usize;
    let take = |at: &mut usize, n: usize| -> Result<&[u8], String> {
        let end = at.checked_add(n).ok_or("slot file size overflow")?;
        let out = bytes.get(*at..end).ok_or("truncated slot file")?;
        *at = end;
        Ok(out)
    };
    if take(&mut at, 8)? != SLOT_MAGIC {
        return Err("not a slot file (bad magic)".into());
    }
    let version = u32::from_le_bytes(take(&mut at, 4)?.try_into().unwrap());
    if version != SLOT_FORMAT_VERSION {
        return Err(format!("slot file format version {version}, this build reads {SLOT_FORMAT_VERSION}"));
    }
    let name_len = u32::from_le_bytes(take(&mut at, 4)?.try_into().unwrap()) as usize;
    let stored_fp = String::from_utf8_lossy(take(&mut at, name_len)?).into_owned();
    if stored_fp != fingerprint {
        return Err("slot file was written for another model or KV layout".into());
    }
    let stored_block = u64::from_le_bytes(take(&mut at, 8)?.try_into().unwrap()) as usize;
    if stored_block != block_size {
        return Err(format!("slot file block size {stored_block}, this runtime runs {block_size}"));
    }
    let count = u64::from_le_bytes(take(&mut at, 8)?.try_into().unwrap()) as usize;
    let raw = take(&mut at, count.checked_mul(8).ok_or("slot file size overflow")?)?;
    let tokens: Vec<i64> = raw.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect();
    let chain_len = u64::from_le_bytes(take(&mut at, 8)?.try_into().unwrap()) as usize;
    let chain_bytes = take(&mut at, chain_len)?.to_vec();
    let chain = KvChain::decode(&chain_bytes)?;
    let has_state = take(&mut at, 1)?[0] != 0;
    let state_len = u64::from_le_bytes(take(&mut at, 8)?.try_into().unwrap()) as usize;
    let checksum = u64::from_le_bytes(take(&mut at, 8)?.try_into().unwrap());
    let state_payload = if has_state { take(&mut at, state_len)?.to_vec() } else { Vec::new() };
    if has_state && crate::mem::state_disk::payload_checksum(&state_payload) != checksum {
        return Err("slot file state payload checksum does not match (a byte changed on disk)".into());
    }
    let checkpoint_tokens = u64::from_le_bytes(take(&mut at, 8)?.try_into().unwrap()) as usize;
    if at != bytes.len() {
        return Err("trailing bytes in slot file".into());
    }
    Ok(SlotFile { fingerprint: stored_fp, block_size: stored_block, tokens, chain, state_payload, checkpoint_tokens })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain(tokens: &[i64]) -> KvChain {
        KvChain {
            fingerprint: "m|16|f16:f16".into(),
            salt: 0,
            block_size: 16,
            blocks: tokens.chunks(16).map(|b| crate::kv_transfer::KvBlock { tokens: b.to_vec(), bytes: vec![7u8; 32] }).collect(),
        }
    }

    #[test]
    fn a_slot_file_round_trips_and_foreign_ones_are_refused_by_name() {
        let tokens: Vec<i64> = (0..40).collect();
        let bytes = encode("m|16|f16:f16", 16, &tokens, &chain(&tokens), b"state", 32);
        let back = decode(&bytes, "m|16|f16:f16", 16).unwrap();
        assert_eq!(back.tokens, tokens);
        assert_eq!(back.chain.blocks.len(), 3);
        assert_eq!((back.state_payload.as_slice(), back.checkpoint_tokens), (&b"state"[..], 32));
        assert!(decode(&bytes, "other", 16).unwrap_err().contains("another model"));
        assert!(decode(&bytes, "m|16|f16:f16", 32).unwrap_err().contains("block size"));
        assert!(decode(&bytes[..bytes.len() - 3], "m|16|f16:f16", 16).is_err(), "truncated");
        assert!(decode(b"junk", "m|16|f16:f16", 16).is_err());
    }
}
