//! Content hash of media items, for the prefix cache key.
//!
//! Placeholder tokens are identical for different pictures of the same size, so without this
//! hash a cached block (and, for a recurrent model, its state checkpoint) computed from one
//! picture would be reused for another. The hash names the embeddings a picture produces
//! (plus its token grid, kind and frame runs), so two prompts share the blocks from a picture
//! on only when the picture is the same. The scheduler mixes each item hash into the first
//! block that holds one of its placeholder tokens (`scheduler::chain_hashes`); blocks before
//! it keep the plain text chain and stay shareable with text prompts.
use super::{EncodedMedia, MediaKind};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

fn nonzero(hash: u64) -> u64 {
    if hash == 0 { 1 } else { hash }
}

fn hash_one_item(media: &EncodedMedia) -> u64 {
    let mut hasher = DefaultHasher::new();
    "media-item-v1".hash(&mut hasher);
    match media.kind {
        MediaKind::Image => 0u8.hash(&mut hasher),
        MediaKind::Video => 2u8.hash(&mut hasher),
        MediaKind::Audio => 3u8.hash(&mut hasher),
    }
    media.grid.hash(&mut hasher);
    match media.fps {
        Some(fps) => {
            1u8.hash(&mut hasher);
            fps.to_bits().hash(&mut hasher);
        }
        None => 0u8.hash(&mut hasher),
    }
    media.runs.hash(&mut hasher);
    media.timestamps.len().hash(&mut hasher);
    for stamp in &media.timestamps {
        stamp.to_bits().hash(&mut hasher);
    }
    media.embeddings.len().hash(&mut hasher);
    for row in &media.embeddings {
        row.len().hash(&mut hasher);
        for value in row {
            value.to_bits().hash(&mut hasher);
        }
    }
    for rows in &media.deepstack {
        rows.len().hash(&mut hasher);
        for row in rows {
            row.len().hash(&mut hasher);
            for value in row {
                value.to_bits().hash(&mut hasher);
            }
        }
    }
    nonzero(hasher.finish())
}

/// Hash of the media items of one prompt, in prompt order: the overall hash and one hash per
/// item (the per-item hashes are the ones mixed into the block chain). An empty list gives
/// `(None, [])`: a text-only prompt has no media hash.
pub fn hash_media(media: &[EncodedMedia]) -> (Option<u64>, Vec<u64>) {
    if media.is_empty() {
        return (None, Vec::new());
    }
    let items: Vec<u64> = media.iter().map(hash_one_item).collect();
    let mut hasher = DefaultHasher::new();
    "media-v1".hash(&mut hasher);
    items.len().hash(&mut hasher);
    for item in &items {
        item.hash(&mut hasher);
    }
    (Some(nonzero(hasher.finish())), items)
}

/// Hash of raw image bytes (and the frame rate of a clip): the same pictures always give the
/// same hash. Used where the bytes are at hand and the embeddings are not (yet).
pub fn hash_bytes(items: &[(&[u8], Option<f32>)]) -> u64 {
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
    nonzero(hasher.finish())
}

/// Hash of embedding overrides attached by hand (position, row): two different pictures of
/// the same size give different hashes.
pub fn hash_overrides(overrides: &[(usize, Vec<f32>)]) -> u64 {
    let mut hasher = DefaultHasher::new();
    "media-overrides-v1".hash(&mut hasher);
    overrides.len().hash(&mut hasher);
    for (position, row) in overrides {
        position.hash(&mut hasher);
        row.len().hash(&mut hasher);
        for value in row {
            value.to_bits().hash(&mut hasher);
        }
    }
    nonzero(hasher.finish())
}
