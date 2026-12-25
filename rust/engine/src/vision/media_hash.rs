//! Content hash of media items, for the prefix cache key.
//!
//! Placeholder tokens are identical for different pictures of the same size, so without this
//! hash a cached block (and, for a recurrent model, its state checkpoint) computed from one
//! picture would be reused for another. The media hash is folded into the block chain of the
//! sequence: see `scheduler::Sequence::media_hash` and `scheduler::media_chain_root`.
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Hash of the media items of one prompt, in prompt order.
///
/// Each item is (`bytes`, fps for clips): the bytes are the resolved image data (for a data
/// URL its base64 text, which determines the decoded bytes). Two different pictures of the
/// same size get different hashes; the same picture sent again gets the same hash, so its
/// blocks and recurrent state can be reused. Resizing inside the encoder is deterministic,
/// so equal bytes always give equal embeddings.
pub fn media_hash(items: &[(&[u8], Option<f32>)]) -> u64 {
    let mut hasher = DefaultHasher::new();
    "media-v1".hash(&mut hasher);
    items.len().hash(&mut hasher);
    for (bytes, fps) in items {
        bytes.len().hash(&mut hasher);
        bytes.hash(&mut hasher);
        match fps {
            Some(f) => {
                1u8.hash(&mut hasher);
                f.to_bits().hash(&mut hasher);
            }
            None => 0u8.hash(&mut hasher),
        }
    }
    hasher.finish()
}
