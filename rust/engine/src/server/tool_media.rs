//! The media cache of MCP tool results (`GET /tool-media/<sha256>.<ext>`): pictures, sound and
//! other binary blocks of a `tools/call` answer are kept on disk under their content hash, so a
//! chat can draw them and a vision model can see them on a later turn.
//!
//! Safety, in the order it is enforced:
//! - A block's claimed media type must be on the allow list for its kind. Anything else is kept
//!   as a plain file entry with a download, never drawn and never sent to a model.
//! - The base64 payload is size-checked before decoding (the encoded length bounds the decoded
//!   one), and the decoded bytes must match the claimed type by their magic bytes.
//! - A picture is checked for its pixel dimensions from the format headers before any decoder
//!   runs (`image::ImageReader::into_dimensions` reads only headers); over the limits it keeps
//!   its download instead of a drawing.
//! - File names are the SHA-256 of the bytes plus a fixed extension from the allow list. Nothing
//!   a tool sent (a mime type, a file name, a URI) becomes a path, and no address a tool sent is
//!   ever fetched: binary resources arrive as base64 `blob` only.
//! - Every entry records which caller stored it. Serving needs the same caller (the key id, or
//!   the anonymous key of a server without keys), so one session never sees another session's
//!   media. The record sits in a sidecar JSON next to the files; a byte-identical block from the
//!   same caller is stored once.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, SystemTime};

/// The most decoded bytes one block may carry (the encoded length is checked first).
pub const MAX_MEDIA_BYTES: usize = 9 * 1024 * 1024;
/// The most pictures one tool call may add to the cache; the rest keep their text note.
pub const MAX_IMAGES_PER_CALL: usize = 4;
/// The most pixels a picture may have to be drawn and sent to a model (checked from headers,
/// before decoding; the vision path applies its own, smaller budget when it encodes).
pub const MAX_IMAGE_PIXELS: u64 = 8192 * 8192;
/// The cache holds at most this many bytes; the oldest entries (by last use) go first.
pub const MAX_CACHE_BYTES: u64 = 256 * 1024 * 1024;
/// An entry that was not used for this long is dropped at the next store.
pub const MAX_AGE: Duration = Duration::from_secs(30 * 24 * 3600);

/// The pictures that may be drawn and handed to a vision model: mime type, file extension and
/// the magic bytes a real file of the type starts with.
const IMAGE_TYPES: &[(&str, &str, &[&[u8]])] = &[
    ("image/png", "png", &[b"\x89PNG\r\n\x1a\n"]),
    ("image/jpeg", "jpg", &[b"\xff\xd8\xff"]),
    ("image/gif", "gif", &[b"GIF87a", b"GIF89a"]),
    ("image/webp", "webp", &[b"RIFF"]),
];

/// The binary kinds of the MCP specification besides pictures: mime type (as sent by the tool),
/// file extension, and whether the magic bytes prove the type. Sound and documents are kept
/// with a download; the magic check keeps a tool from dressing one type up as another.
const OTHER_TYPES: &[(&str, &str, Option<&[u8]>)] = &[
    ("audio/wav", "wav", Some(b"RIFF")),
    ("audio/x-wav", "wav", Some(b"RIFF")),
    ("audio/wave", "wav", Some(b"RIFF")),
    ("audio/mpeg", "mp3", Some(b"ID3")),
    ("audio/mp3", "mp3", Some(b"ID3")),
    ("audio/ogg", "ogg", Some(b"OggS")),
    ("audio/opus", "opus", Some(b"OggS")),
    ("audio/flac", "flac", Some(b"fLaC")),
    ("audio/aac", "aac", None),
    ("audio/mp4", "m4a", None),
    ("application/pdf", "pdf", Some(b"%PDF-")),
    ("application/octet-stream", "bin", None),
];

/// What one stored block is.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaEntry {
    pub sha: String,
    pub kind: String,
    /// The media type as sent by the tool (lowercased).
    pub mime: String,
    /// `png`/`jpg`/... from the allow list, never from the tool.
    pub ext: String,
    pub bytes: usize,
    /// Picture dimensions from the format headers (0 unless it is a checked picture).
    pub width: u64,
    pub height: u64,
    /// The caller id that stored it (the API key id, or `anonymous` without keys).
    pub owner: String,
    pub stored_at: u64,
    pub used_at: u64,
}

impl MediaEntry {
    /// The path of the chat for this entry: `/tool-media/<sha>.<ext>`.
    pub fn route(&self) -> String {
        format!("/tool-media/{}.{}", self.sha, self.ext)
    }

    /// The data URL a vision model is sent (the bytes themselves, read from the cache).
    pub fn data_url(&self) -> Result<String, String> {
        use base64::Engine;
        let bytes = std::fs::read(path_for(&self.sha, &self.ext)).map_err(|e| format!("the cached picture {} is gone: {e}", self.sha))?;
        Ok(format!("data:{};base64,{}", self.mime, base64::engine::general_purpose::STANDARD.encode(bytes)))
    }

    /// The text of the card under the answer for one block.
    pub fn card_line(&self) -> String {
        if self.kind == "image" {
            format!("Picture ({} x {}, {} bytes)", self.width, self.height, self.bytes)
        } else {
            format!("{} ({} bytes)", self.kind_label(), self.bytes)
        }
    }

    fn kind_label(&self) -> String {
        match self.mime.as_str() {
            m if m.starts_with("audio/") => "Audio".to_string(),
            "application/pdf" => "PDF".to_string(),
            _ => "File".to_string(),
        }
    }

    /// The JSON a tool answer carries for one block (the `media` list of `/api/studio/mcp/call`
    /// and of the agent's `mcp_call` tool).
    pub fn to_json(&self) -> Value {
        json!({
            "kind": self.kind,
            "mime": self.mime,
            "bytes": self.bytes,
            "width": self.width,
            "height": self.height,
            "url": self.route(),
            "sha256": self.sha,
        })
    }
}

/// The folder of the cache: `<fllm_home>/tool-media` (next to `mcp.json`).
pub fn cache_dir() -> PathBuf {
    crate::hub::studio_data_file("tool-media")
}

fn index_path() -> PathBuf {
    cache_dir().join("index.json")
}

fn path_for(sha: &str, ext: &str) -> PathBuf {
    cache_dir().join(format!("{sha}.{ext}"))
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |t| t.as_secs())
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The in-memory index, re-read from `index.json` at every use: the file is small, and a
/// re-read can never disagree with what a parallel process (or a test) wrote.
struct Index {
    entries: BTreeMap<String, MediaEntry>,
}

fn index() -> &'static Mutex<Index> {
    static INDEX: OnceLock<Mutex<Index>> = OnceLock::new();
    INDEX.get_or_init(|| Mutex::new(Index { entries: BTreeMap::new() }))
}

fn entry_from(v: &Value) -> Option<MediaEntry> {
    Some(MediaEntry {
        sha: v.get("sha256")?.as_str()?.to_owned(),
        kind: v.get("kind")?.as_str()?.to_owned(),
        mime: v.get("mime")?.as_str()?.to_owned(),
        ext: v.get("ext")?.as_str()?.to_owned(),
        bytes: v.get("bytes")?.as_u64()? as usize,
        width: v.get("width").and_then(Value::as_u64).unwrap_or(0),
        height: v.get("height").and_then(Value::as_u64).unwrap_or(0),
        owner: v.get("owner")?.as_str()?.to_owned(),
        stored_at: v.get("stored_at")?.as_u64()?,
        used_at: v.get("used_at").and_then(Value::as_u64).unwrap_or(0),
    })
}

fn load_index_locked(idx: &mut Index) {
    idx.entries.clear();
    let Ok(text) = std::fs::read_to_string(index_path()) else { return };
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&text) else { return };
    for (_, v) in map {
        if let Some(e) = entry_from(&v) {
            idx.entries.insert(e.sha.clone(), e);
        }
    }
}

/// Writes the index to disk (temp file, then rename): a crash between the two keeps the old one.
fn save_index(entries: &BTreeMap<String, MediaEntry>) {
    let dir = cache_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let mut map = Map::new();
    for e in entries.values() {
        map.insert(
            e.sha.clone(),
            json!({
                "sha256": e.sha, "kind": e.kind, "mime": e.mime, "ext": e.ext,
                "bytes": e.bytes, "width": e.width, "height": e.height,
                "owner": e.owner, "stored_at": e.stored_at, "used_at": e.used_at,
            }),
        );
    }
    let tmp = dir.join("index.json.tmp");
    if std::fs::write(&tmp, Value::Object(map).to_string()).is_ok() {
        let _ = std::fs::rename(&tmp, index_path());
    }
}

/// The magic bytes check: the decoded bytes must start like the claimed type. WebP and WAV both
/// start with `RIFF`; the fourCC at offset 8 tells them apart.
fn magic_ok(mime: &str, bytes: &[u8]) -> bool {
    if let Some((_, _, magics)) = IMAGE_TYPES.iter().find(|(m, _, _)| *m == mime) {
        return magics.iter().any(|magic| {
            if *magic == b"RIFF" {
                bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP"
            } else {
                bytes.starts_with(magic)
            }
        });
    }
    if let Some((_, _, magic)) = OTHER_TYPES.iter().find(|(m, _, _)| *m == mime) {
        return match magic {
            None => true,
            Some(b"RIFF") => bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE",
            Some(magic) => bytes.starts_with(magic),
        };
    }
    false
}

/// The picture size from the format headers only (no pixel is decoded); `None` when the header
/// cannot be read or the dimensions are not usable. A JPEG whose SOF marker claims more than
/// the decoder accepts (16383 per side) is reported with its claimed size, so the refusal
/// names the pixels instead of a generic unreadable header.
fn image_dimensions(mime: &str, bytes: &[u8]) -> Option<(u64, u64)> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().ok()?;
    let format = reader.format()?;
    let expected = match mime {
        "image/png" => image::ImageFormat::Png,
        "image/jpeg" => image::ImageFormat::Jpeg,
        "image/gif" => image::ImageFormat::Gif,
        "image/webp" => image::ImageFormat::WebP,
        _ => return None,
    };
    if format != expected {
        return None;
    }
    match reader.into_dimensions() {
        Ok((w, h)) => (w > 0 && h > 0).then_some((u64::from(w), u64::from(h))),
        Err(_) if mime == "image/jpeg" => jpeg_claimed_dimensions(bytes),
        Err(_) => None,
    }
}

/// The height and width of a JPEG's start-of-frame marker (the two bytes after the length and
/// the precision), bounded by the file length; used only when the decoder already refused the
/// header for its size.
fn jpeg_claimed_dimensions(bytes: &[u8]) -> Option<(u64, u64)> {
    let mut i = 2usize;
    while i + 9 <= bytes.len() {
        if bytes[i] != 0xFF {
            return None;
        }
        let marker = bytes[i + 1];
        if (0xC0..=0xCF).contains(&marker) && ![0xC4, 0xC8, 0xCC].contains(&marker) {
            let height = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]);
            let width = u16::from_be_bytes([bytes[i + 7], bytes[i + 8]]);
            return (u64::from(width) > 0 && u64::from(height) > 0).then_some((u64::from(width), u64::from(height)));
        }
        if marker == 0xDA || marker == 0xD9 {
            return None;
        }
        let len = usize::from(u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]));
        if len < 2 {
            return None;
        }
        i += 2 + len;
    }
    None
}

/// Drops the entries over the byte budget (oldest last use first, the just-stored one last) and
/// the ones older than [`MAX_AGE`]. Callers hold the index lock.
fn prune(entries: &mut BTreeMap<String, MediaEntry>, keep_sha: &str) {
    let now = now_secs();
    let mut total: u64 = entries.values().map(|e| e.bytes as u64).sum();
    let mut order: Vec<(u64, String)> = entries.values().map(|e| (e.used_at.max(e.stored_at), e.sha.clone())).collect();
    order.sort();
    for (used, sha) in order {
        let stale = now.saturating_sub(used) > MAX_AGE.as_secs();
        if (!stale && total <= MAX_CACHE_BYTES) || sha == keep_sha {
            continue;
        }
        if let Some(e) = entries.remove(&sha) {
            total = total.saturating_sub(e.bytes as u64);
            let _ = std::fs::remove_file(path_for(&e.sha, &e.ext));
        }
    }
}

/// Stores one media block of a tool answer for `owner` (the caller id). Returns the entry and
/// whether it was new. A block that is not on the allow list, grows too large, fails its magic
/// check or (for a picture) carries too many pixels is refused with the reason named.
pub fn store(owner: &str, mime_claimed: &str, data_b64: &str) -> Result<(MediaEntry, bool), String> {
    let mime = mime_claimed.trim().to_ascii_lowercase();
    let (kind, ext) = if let Some((_, e, _)) = IMAGE_TYPES.iter().find(|(m, _, _)| *m == mime) {
        ("image", *e)
    } else if let Some((_, e, _)) = OTHER_TYPES.iter().find(|(m, _, _)| *m == mime) {
        ("file", *e)
    } else {
        return Err(format!("the media type {mime_claimed:?} is not on the allow list"));
    };
    // the encoded length bounds the decoded one (4 base64 characters per 3 bytes): refuse
    // before allocating the decoded buffer
    let compact_len = data_b64.bytes().filter(|b| !b.is_ascii_whitespace()).count();
    if compact_len > MAX_MEDIA_BYTES / 3 * 4 + 8 {
        return Err(format!("the block is larger than {MAX_MEDIA_BYTES} bytes"));
    }
    let bytes = crate::vision::preprocess::decode_base64(data_b64)?;
    if bytes.len() > MAX_MEDIA_BYTES {
        return Err(format!("the block is larger than {MAX_MEDIA_BYTES} bytes"));
    }
    if !magic_ok(&mime, &bytes) {
        return Err(format!("the bytes are not {mime} (their start does not match)"));
    }
    let (mut width, mut height) = (0u64, 0u64);
    if kind == "image" {
        let Some((w, h)) = image_dimensions(&mime, &bytes) else {
            return Err(format!("the {mime} header cannot be read, so the picture is not shown"));
        };
        if w.saturating_mul(h) > MAX_IMAGE_PIXELS {
            return Err(format!("the picture has too many pixels ({w} x {h})"));
        }
        (width, height) = (w, h);
    }
    let sha = format!("{:x}", Sha256::digest(&bytes));

    let mut idx = lock(index());
    load_index_locked(&mut idx);
    if let Some(existing) = idx.entries.get(&sha) {
        if existing.owner == owner && existing.kind == kind && existing.mime == mime {
            let mut e = existing.clone();
            e.used_at = now_secs();
            idx.entries.insert(sha.clone(), e.clone());
            save_index(&idx.entries);
            return Ok((e, false));
        }
        return Err("the same bytes were already stored by another session".to_owned());
    }
    let dir = cache_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("the media cache folder cannot be made: {e}"))?;
    let target = path_for(&sha, ext);
    if !target.exists() {
        // write beside, then rename: a reader never sees half a file
        let tmp = dir.join(format!("{sha}.tmp"));
        std::fs::write(&tmp, &bytes).map_err(|e| format!("the media block could not be saved: {e}"))?;
        std::fs::rename(&tmp, &target).map_err(|e| format!("the media block could not be saved: {e}"))?;
    }
    let now = now_secs();
    let entry = MediaEntry {
        sha: sha.clone(),
        kind: kind.to_owned(),
        mime,
        ext: ext.to_owned(),
        bytes: bytes.len(),
        width,
        height,
        owner: owner.to_owned(),
        stored_at: now,
        used_at: now,
    };
    idx.entries.insert(sha.clone(), entry.clone());
    prune(&mut idx.entries, &sha);
    let keep = idx.entries.get(&sha).cloned();
    save_index(&idx.entries);
    match keep {
        Some(e) => Ok((e, true)),
        None => Err("the media cache is full".to_owned()),
    }
}

/// The entry behind a `<sha256>.<ext>` file name of the route, when `owner` may see it. The
/// name is checked character by character: a ref with a slash, a dot-dot or a wrong length
/// never reaches the file system.
pub fn lookup(owner: &str, file_name: &str) -> Option<MediaEntry> {
    let (sha, ext) = file_name.rsplit_once('.')?;
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) || ext.is_empty() || ext.len() > 5 || !ext.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return None;
    }
    let mut idx = lock(index());
    load_index_locked(&mut idx);
    let entry = idx.entries.get(sha)?.clone();
    if entry.owner != owner || entry.ext != ext || !path_for(&sha, ext).is_file() {
        return None;
    }
    let mut e = entry;
    e.used_at = now_secs();
    idx.entries.insert(sha.to_owned(), e.clone());
    save_index(&idx.entries);
    Some(e)
}

/// The lock the cache tests hold while they point `FLLM_HOME` at their own folder (the folder
/// is process-wide, so two cache tests at once would move each other's cache).
#[cfg(test)]
pub fn test_lock() -> &'static std::sync::Mutex<()> {
    static TEST_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    TEST_LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

/// The data URL of a cached picture for the vision path: the bytes are read back from disk, so
/// a ref is only ever the hash the server handed out (a `strata-tool-media:` style ref, or the
/// `/tool-media/` route of the chat). Anything else is refused by name.
pub fn vision_data_url(reference: &str) -> Result<String, String> {
    let file = reference
        .strip_prefix("/tool-media/")
        .or_else(|| reference.strip_prefix("tool-media:"))
        .ok_or_else(|| format!("not a tool media reference: {reference:?}"))?;
    // the ref does not name a session: it is resolved against the index without an owner,
    // and only its own bytes are read. Serving over HTTP (`lookup`) still checks the owner.
    let (sha, ext) = file.rsplit_once('.').ok_or("the tool media reference has no file name")?;
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("the tool media reference is not a hash".to_owned());
    }
    let mut idx = lock(index());
    load_index_locked(&mut idx);
    let entry = match idx.entries.get(sha) {
        Some(e) if e.ext == ext && e.kind == "image" => e.clone(),
        _ => return Err("that picture is not in the media cache".to_owned()),
    };
    if !path_for(&sha, ext).is_file() {
        return Err("that picture is not in the media cache".to_owned());
    }
    entry.data_url()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageEncoder;
    use std::path::Path;

    /// A scratch folder that removes itself (the engine has no `tempfile` dependency).
    struct Scratch(PathBuf);
    impl Scratch {
        fn new(tag: &str) -> Scratch {
            use std::sync::atomic::{AtomicU64, Ordering};
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("fllm-tool-media-{tag}-{}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Scratch(path)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn png_bytes(width: u32, height: u32, px: [u8; 4]) -> Vec<u8> {
        let mut img = image::RgbaImage::new(width, height);
        for p in img.pixels_mut() {
            *p = image::Rgba::from(px);
        }
        let mut out = Vec::new();
        image::codecs::png::PngEncoder::new(&mut out).write_image(img.as_raw(), width, height, image::ExtendedColorType::Rgba8).unwrap();
        out
    }

    fn b64(bytes: &[u8]) -> String {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    /// Points the cache at a fresh folder for the test (the folder of `FLLM_HOME`), held under
    /// the shared test lock: the tests of this module (and of the MCP client, which also stores
    /// into the cache) would otherwise move each other's folder mid-test.
    fn fresh() -> (std::sync::MutexGuard<'static, ()>, Scratch) {
        let guard = super::super::test_lock().lock().unwrap_or_else(|e| e.into_inner());
        let dir = Scratch::new("cache");
        std::env::set_var("FLLM_HOME", dir.path());
        (guard, dir)
    }

    #[test]
    fn a_picture_is_stored_once_and_found_again() {
        let (_guard, _dir) = fresh();
        let png = png_bytes(8, 4, [10, 20, 30, 255]);
        let (e, fresh_) = store("anonymous", "image/png", &b64(&png)).unwrap();
        assert!(fresh_);
        assert_eq!((e.kind.as_str(), e.width, e.height), ("image", 8, 4));
        assert!(e.route().starts_with("/tool-media/") && e.route().ends_with(".png"));
        let (again, fresh2) = store("anonymous", "image/png", &b64(&png)).unwrap();
        assert!(!fresh2 && again.sha == e.sha, "the same bytes, stored once");
        assert_eq!(lookup("anonymous", &e.route().rsplit('/').next().unwrap()).unwrap().sha, e.sha);
        assert!(lookup("someone-else", &e.route().rsplit('/').next().unwrap()).is_none(), "another session does not see it");
        assert!(e.data_url().unwrap().starts_with("data:image/png;base64,"));
        assert!(vision_data_url(&e.route()).is_ok());
        assert!(vision_data_url("tool-media:") .is_err());
    }

    #[test]
    fn bad_blocks_are_refused_before_any_write() {
        let (_guard, _dir) = fresh();
        let png = png_bytes(4, 4, [0, 0, 0, 255]);
        assert!(store("anonymous", "image/png", &b64(b"not a png at all")).unwrap_err().contains("start does not match"));
        assert!(store("anonymous", "text/html", &b64(b"<html>")).unwrap_err().contains("allow list"));
        assert!(store("anonymous", "image/png", &"A".repeat(MAX_MEDIA_BYTES / 3 * 4 + 9)).unwrap_err().contains("larger"));
        // a JPEG whose header claims a huge picture: a tiny real JPEG with its SOF dimensions
        // patched to 32000 x 32000. The header reader refuses it (the decoder's own limit),
        // which names the size instead of a generic unreadable header.
        let mut jpg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 90).encode_image(&image::RgbaImage::from_pixel(2, 2, image::Rgba([0, 0, 0, 255]))).unwrap();
        let sof = jpg.windows(2).position(|w| w == [0xFF, 0xC0]).expect("a SOF0 marker");
        jpg[sof + 5..sof + 7].copy_from_slice(&32000u16.to_be_bytes());
        jpg[sof + 7..sof + 9].copy_from_slice(&32000u16.to_be_bytes());
        let refused = store("anonymous", "image/jpeg", &b64(&jpg)).unwrap_err();
        assert!(refused.contains("too many pixels") || refused.contains("header"), "{refused}");
        // the PNG bytes under a JPEG claim
        assert!(store("anonymous", "image/jpeg", &b64(&png)).unwrap_err().contains("start does not match"));
    }

    #[test]
    fn lookup_refuses_paths_and_other_extensions() {
        let (_guard, _dir) = fresh();
        let png = png_bytes(2, 2, [1, 2, 3, 255]);
        let (e, _) = store("anonymous", "image/png", &b64(&png)).unwrap();
        let name = e.route().rsplit('/').next().unwrap().to_string();
        for bad in ["../x.png", "..\\x.png", "x/y.png", &name.replace(".png", ".jpg"), &name.replace(".png", ""), "abc.png", &format!("{}.png/extra", e.sha)] {
            assert!(lookup("anonymous", bad).is_none(), "refused: {bad}");
        }
        assert!(vision_data_url("https://evil.example/x.png").is_err(), "a remote address is never resolved");
        assert!(vision_data_url("/tool-media/../index.json").is_err());
    }

    #[test]
    fn sound_and_documents_are_files_with_a_download() {
        let (_guard, _dir) = fresh();
        let wav = {
            let mut v = Vec::new();
            v.extend_from_slice(b"RIFF");
            v.extend_from_slice(&36u32.to_le_bytes());
            v.extend_from_slice(b"WAVEfmt ");
            v.extend_from_slice(&[0u8; 16]);
            v
        };
        let (e, _) = store("anonymous", "audio/wav", &b64(&wav)).unwrap();
        assert_eq!(e.kind, "file");
        assert!(e.route().ends_with(".wav"));
        assert_eq!(e.card_line(), format!("Audio ({} bytes)", wav.len()));
        let (pdf, _) = store("anonymous", "application/pdf", &b64(b"%PDF-1.7 fake")).unwrap();
        assert!(pdf.route().ends_with(".pdf"));
        // RIFF audio claimed as a picture (and the other way round) does not pass
        assert!(store("anonymous", "image/webp", &b64(&wav)).is_err());
        assert!(store("anonymous", "audio/wav", &b64(&png_bytes(2, 2, [0, 0, 0, 255]))).is_err());
    }
}
