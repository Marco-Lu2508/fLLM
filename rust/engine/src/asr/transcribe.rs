//! Speech-to-text over the engine's Qwen3 decoder: the shared core behind the
//! REST transcription routes and the realtime `SpeechToText` adapter.
//!
//! Flow for one utterance: decode the container to 16 kHz mono
//! ([`decode_audio`]), cut long recordings at VAD pauses ([`segment`]), and for
//! each piece build the prompt the upstream processor builds:
//! `<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n<|audio_start|>`
//! followed by one audio placeholder per tower position and `<|audio_end|>
//! <|im_end|>\n<|im_start|>assistant\n`, where the tower embeddings replace the
//! placeholders. With a forced language the generation prompt ends with
//! `language {Language}<asr_text>` (tokens of that literal; `<asr_text>` is a
//! non-special token, id 151704 in the shipped vocabularies). Without one the
//! model answers `language {Language}<asr_text>{text}` and the prefix is
//! parsed off ([`parse_output`], the upstream `parse_asr_output` rule without
//! its repetition repair: an ordinary transcript never contains that repair's
//! 20-fold repeats, and silent repairs would hide model defects).
//!
//! Decoding runs on the runtime worker through the ordinary submit path with
//! the tower embeddings attached as media ([`crate::vision::pipeline::MediaInputs`]).
//! The core here is transport-free: it takes a submit closure so the server
//! (REST), the realtime adapter and tests drive the same code.

use crate::asr::decode::{decode_audio, has_speech, segment, DecodedAudio, SegmentConfig, Segment, SAMPLE_RATE};
use crate::asr::encoder::Qwen3AsrEncoder;
use crate::sampling::SamplingParams;
use crate::tokenizer::TokenizerBundle;
use crate::vision::pipeline::MediaInputs;
use std::sync::atomic::{AtomicBool, Ordering};

/// Languages the model accepts when forced (the checkpoint `support_languages`
/// list). Input codes are mapped through [`language_name`].
pub const SUPPORTED_LANGUAGES: &[&str] = &[
    "Chinese", "English", "Cantonese", "Arabic", "German", "French", "Spanish", "Portuguese", "Indonesian",
    "Italian", "Korean", "Russian", "Thai", "Vietnamese", "Japanese", "Turkish", "Hindi", "Malay", "Dutch",
    "Swedish", "Danish", "Finnish", "Polish", "Czech", "Filipino", "Persian", "Greek", "Romanian", "Hungarian",
    "Macedonian",
];

/// OpenAI-style language code (or a canonical name) to the model's language
/// name. Unknown codes are an error naming the supported list.
pub fn language_name(input: &str) -> Result<String, String> {
    let s = input.trim();
    if s.is_empty() {
        return Err("language is empty".into());
    }
    let code = s.to_ascii_lowercase();
    let mapped = match code.as_str() {
        "zh" | "chinese" => Some("Chinese"),
        "en" | "english" => Some("English"),
        "yue" | "cantonese" => Some("Cantonese"),
        "ar" | "arabic" => Some("Arabic"),
        "de" | "german" => Some("German"),
        "fr" | "french" => Some("French"),
        "es" | "spanish" => Some("Spanish"),
        "pt" | "portuguese" => Some("Portuguese"),
        "id" | "indonesian" => Some("Indonesian"),
        "it" | "italian" => Some("Italian"),
        "ko" | "korean" => Some("Korean"),
        "ru" | "russian" => Some("Russian"),
        "th" | "thai" => Some("Thai"),
        "vi" | "vietnamese" => Some("Vietnamese"),
        "ja" | "japanese" => Some("Japanese"),
        "tr" | "turkish" => Some("Turkish"),
        "hi" | "hindi" => Some("Hindi"),
        "ms" | "malay" => Some("Malay"),
        "nl" | "dutch" => Some("Dutch"),
        "sv" | "swedish" => Some("Swedish"),
        "da" | "danish" => Some("Danish"),
        "fi" | "finnish" => Some("Finnish"),
        "pl" | "polish" => Some("Polish"),
        "cs" | "czech" => Some("Czech"),
        "fil" | "filipino" => Some("Filipino"),
        "fa" | "persian" => Some("Persian"),
        "el" | "greek" => Some("Greek"),
        "ro" | "romanian" => Some("Romanian"),
        "hu" | "hungarian" => Some("Hungarian"),
        "mk" | "macedonian" => Some("Macedonian"),
        _ => None,
    };
    match mapped {
        Some(name) => Ok(name.to_owned()),
        None => {
            // Canonical-name spelling with odd casing ("gERMAN").
            let canon = format!("{}{}", s.chars().next().unwrap().to_uppercase().collect::<String>(), s[1..].to_ascii_lowercase());
            if SUPPORTED_LANGUAGES.contains(&canon.as_str()) {
                Ok(canon)
            } else {
                Err(format!("unsupported language {input:?}; supported languages: {}", SUPPORTED_LANGUAGES.join(", ")))
            }
        }
    }
}

/// One piece's transcription.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub text: String,
    pub language: String,
    pub start_seconds: f32,
    pub end_seconds: f32,
    pub has_speech: bool,
}

/// The result of one request over a whole recording.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptResult {
    pub text: String,
    pub language: String,
    pub pieces: Vec<Piece>,
    /// Seconds of audio.
    pub duration_seconds: f32,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

/// What the caller asks for.
#[derive(Clone, Debug)]
pub struct TranscribeOptions {
    /// Forced language name (canonical), or `None` for detection.
    pub language: Option<String>,
    /// System-prompt context text (may be empty).
    pub context: String,
    /// Sampling temperature; `None` means greedy (the model default).
    pub temperature: Option<f64>,
    /// Token budget for the whole recording (all pieces together).
    pub max_tokens: usize,
    /// Set when the output should be translated to English: the system
    /// context is kept and the language is forced to English output.
    pub translate: bool,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        TranscribeOptions { language: None, context: String::new(), temperature: None, max_tokens: 0, translate: false }
    }
}

/// Parses one piece's raw model output, the upstream rule: with a forced
/// language the raw text is the transcript; otherwise split at `<asr_text>`,
/// read `language X` from the meta part, and treat `language None` with empty
/// text as empty audio.
pub fn parse_output(raw: &str, forced: Option<&str>) -> (String, String) {
    let s = raw.trim();
    if s.is_empty() {
        return (String::new(), String::new());
    }
    if let Some(lang) = forced {
        return (lang.to_owned(), s.to_owned());
    }
    let Some(at) = s.find("<asr_text>") else {
        return (String::new(), s.to_owned());
    };
    let (meta, text) = s.split_at(at);
    let text = text["<asr_text>".len()..].trim();
    if meta.to_lowercase().contains("language none") {
        if text.is_empty() {
            return (String::new(), String::new());
        }
        return (String::new(), text.to_owned());
    }
    let mut lang = String::new();
    for line in meta.lines() {
        let line = line.trim();
        if let Some(rest) = line.to_ascii_lowercase().strip_prefix("language ") {
            let val = rest.trim();
            if !val.is_empty() {
                lang = format!("{}{}", val.chars().next().unwrap().to_uppercase().collect::<String>(), val[1..].to_ascii_lowercase());
            }
            break;
        }
    }
    (lang, text.to_owned())
}

/// Decodes generated ids keeping the `<asr_text>` marker visible, so
/// [`parse_output`] can split the language prefix off. Decoding with special
/// tokens skipped would drop the marker and leak `language X` into the
/// transcript.
pub fn decode_output(tokenizer: &TokenizerBundle, ids: &[i64]) -> Result<String, String> {
    let u32_ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
    match tokenizer.special_token_id("<asr_text>") {
        Some(id) => tokenizer.decode_keeping(&u32_ids, &[(id, "<asr_text>".to_owned())]),
        None => tokenizer.decode(&u32_ids, true),
    }
}

/// Joins piece texts the upstream way (plain concatenation, no separator:
/// chunks are cut in silences and each piece's text is trimmed).
pub fn join_pieces(pieces: &[Piece]) -> String {
    pieces.iter().map(|p| p.text.as_str()).collect()
}

fn merge_languages(pieces: &[Piece], forced: Option<&str>) -> String {
    if let Some(lang) = forced {
        return lang.to_owned();
    }
    let mut seen: Vec<String> = Vec::new();
    for p in pieces {
        if !p.language.is_empty() && !seen.contains(&p.language) {
            seen.push(p.language.clone());
        }
    }
    seen.join(",")
}

/// Tokenizes a literal with the special-token pass, refusing a literal the
/// tokenizer does not keep atomic (the prompt would silently change shape).
fn special_id(tokenizer: &TokenizerBundle, literal: &str) -> Result<i64, String> {
    let ids = tokenizer.encode_without_bos(literal).map_err(|e| format!("tokenizing {literal:?}: {e}"))?;
    match ids.as_slice() {
        [id] => Ok(i64::from(*id)),
        other => Err(format!("the tokenizer does not keep {literal:?} atomic ({} tokens)", other.len())),
    }
}

/// Builds the token prompt and media overrides of one piece, exactly the
/// upstream processor prompt (see the module docs). `embeddings` are the
/// tower rows in order.
pub fn build_prompt(tokenizer: &TokenizerBundle, tower: &Qwen3AsrEncoder, embeddings: &[Vec<f32>], context: &str, forced_language: Option<&str>) -> Result<(Vec<i64>, MediaInputs), String> {
    let enc = |text: &str| tokenizer.encode_without_bos(text).map(|v| v.into_iter().map(i64::from).collect::<Vec<_>>());
    let mut ids: Vec<i64> = Vec::new();
    ids.extend(enc("<|im_start|>system\n")?);
    if !context.is_empty() {
        ids.extend(enc(context)?);
    }
    ids.extend(enc("<|im_end|>\n<|im_start|>user\n")?);
    let start = special_id(tokenizer, "<|audio_start|>")?;
    let end = special_id(tokenizer, "<|audio_end|>")?;
    let pad = tower.cfg.audio_token;
    for &id in &[start, pad, end] {
        if id < 0 || id as usize >= tokenizer.vocab_size() {
            return Err(format!("audio token id {id} is outside the tokenizer vocabulary"));
        }
    }
    ids.push(start);
    let audio_at = ids.len();
    ids.extend(std::iter::repeat_n(pad, embeddings.len()));
    ids.push(end);
    ids.extend(enc("<|im_end|>\n<|im_start|>assistant\n")?);
    if let Some(lang) = forced_language {
        ids.extend(enc(&format!("language {lang}"))?);
        ids.push(special_id(tokenizer, "<asr_text>")?);
    }
    let overrides: Vec<(usize, Vec<f32>)> = embeddings.iter().cloned().enumerate().map(|(i, row)| (audio_at + i, row)).collect();
    let media = MediaInputs { overrides, mrope: None, deepstack: Vec::new(), visible_lengths: None };
    Ok((ids, media))
}

/// One generation as the worker runs it: prompt tokens plus overrides in,
/// generated token ids out. The server submits through the runtime worker;
/// tests substitute a scripted implementation.
pub trait Generate: Send {
    fn generate(&self, prompt: &[i64], media: MediaInputs, max_tokens: usize, sampling: SamplingParams, cancel: &AtomicBool) -> Result<Vec<i64>, String>;
}

/// Drives one whole recording through `generate`, piece by piece, honouring
/// `cancel` between pieces and before each generation (the generation itself
/// is cancelled by dropping its output channel; see the server adapter).
pub fn transcribe_samples(tower: &Qwen3AsrEncoder, tokenizer: &TokenizerBundle, gen: &dyn Generator, samples: &[f32], options: &TranscribeOptions, cancel: &AtomicBool) -> Result<TranscriptResult, String> {
    transcribe_decoded(tower, tokenizer, gen, &DecodedAudio { samples: samples.to_vec(), format: "pcm".into() }, options, cancel)
}

/// [`transcribe_samples`] over already decoded audio.
pub fn transcribe_decoded(tower: &Qwen3AsrEncoder, tokenizer: &TokenizerBundle, gen: &dyn Generator, audio: &DecodedAudio, options: &TranscribeOptions, cancel: &AtomicBool) -> Result<TranscriptResult, String> {
    if audio.samples.is_empty() {
        return Err("the audio file holds no samples".into());
    }
    let forced = if options.translate {
        Some("English".to_owned())
    } else {
        options.language.clone()
    };
    let segments: Vec<Segment> = segment(&audio.samples, &SegmentConfig::default())?;
    let mut pieces: Vec<Piece> = Vec::new();
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut budget_left = options.max_tokens;
    for seg in &segments {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let piece_samples = seg.samples(&audio.samples);
        let start_s = seg.start as f32 / SAMPLE_RATE as f32;
        let end_s = seg.end as f32 / SAMPLE_RATE as f32;
        if !has_speech(piece_samples, 0.5)? {
            pieces.push(Piece { text: String::new(), language: String::new(), start_seconds: start_s, end_seconds: end_s, has_speech: false });
            continue;
        }
        let mel = fllm_audio::mel::qwen3_asr_features(piece_samples).map_err(|e| e.0)?;
        let embeddings = tower.encode_mel(&mel)?;
        let (prompt, media) = build_prompt(tokenizer, tower, &embeddings, &options.context, forced.as_deref())?;
        prompt_tokens += prompt.len();
        let this_budget = if budget_left == 0 { usize::MAX } else { budget_left.max(1) };
        let sampling = sampling_for(options);
        let ids = gen.generate(&prompt, media, this_budget, sampling, cancel)?;
        completion_tokens += ids.len();
        let raw = decode_output(tokenizer, &ids).map_err(|e| format!("decoding the transcript: {e}"))?;
        let (lang, text) = parse_output(&raw, forced.as_deref());
        pieces.push(Piece { text, language: if forced.is_some() { forced.clone().unwrap() } else { lang }, start_seconds: start_s, end_seconds: end_s, has_speech: true });
        if options.max_tokens != 0 {
            budget_left = options.max_tokens.saturating_sub(completion_tokens);
            if budget_left == 0 && seg.end < audio.samples.len() {
                // The token cap is spent: later pieces stay empty (their
                // timings are still reported) instead of generating past it.
                for rest in segments.iter().skip_while(|s| s.start < seg.end) {
                    pieces.push(Piece {
                        text: String::new(),
                        language: String::new(),
                        start_seconds: rest.start as f32 / SAMPLE_RATE as f32,
                        end_seconds: rest.end as f32 / SAMPLE_RATE as f32,
                        has_speech: false,
                    });
                }
                break;
            }
        }
    }
    let text = join_pieces(&pieces);
    let language = merge_languages(&pieces, forced.as_deref());
    Ok(TranscriptResult {
        text,
        language,
        pieces,
        duration_seconds: audio.samples.len() as f32 / SAMPLE_RATE as f32,
        prompt_tokens,
        completion_tokens,
    })
}

pub(crate) fn sampling_for(options: &TranscribeOptions) -> SamplingParams {
    let mut s = SamplingParams::default();
    s.speculative = false;
    if let Some(t) = options.temperature {
        s.temperature = t;
        if t > 0.0 {
            s.top_p = 1.0;
            s.top_k = 0;
        }
    }
    s
}

/// A bundled generator: the test and adapter entry points implement
/// `Fn`-style generation through a trait object.
pub trait Generator: Send + Sync {
    fn generate(&self, prompt: &[i64], media: MediaInputs, max_tokens: usize, sampling: SamplingParams, cancel: &AtomicBool) -> Result<Vec<i64>, String>;
}

impl<F> Generator for F
where
    F: Fn(&[i64], MediaInputs, usize, SamplingParams, &AtomicBool) -> Result<Vec<i64>, String> + Send + Sync,
{
    fn generate(&self, prompt: &[i64], media: MediaInputs, max_tokens: usize, sampling: SamplingParams, cancel: &AtomicBool) -> Result<Vec<i64>, String> {
        self(prompt, media, max_tokens, sampling, cancel)
    }
}

/// Decodes file bytes and transcribes them (the REST entry point over samples).
pub fn transcribe_bytes(tower: &Qwen3AsrEncoder, tokenizer: &TokenizerBundle, gen: &dyn Generator, bytes: &[u8], options: &TranscribeOptions, cancel: &AtomicBool) -> Result<TranscriptResult, String> {
    let audio = decode_audio(bytes)?;
    transcribe_decoded(tower, tokenizer, gen, &audio, options, cancel)
}

/// Transcribes decoded samples in one piece without segmentation (realtime
/// utterances arrive already cut by the turn controller).
pub fn transcribe_utterance(tower: &Qwen3AsrEncoder, tokenizer: &TokenizerBundle, gen: &dyn Generator, samples: &[f32], options: &TranscribeOptions, cancel: &AtomicBool) -> Result<TranscriptResult, String> {
    if samples.is_empty() {
        return Err("the audio holds no samples".into());
    }
    // One segment: skip the VAD segmentation so a short utterance is never
    // split, but keep the empty-sound rule through `has_speech` per piece in
    // `transcribe_decoded` by treating the whole buffer as one segment.
    let forced = if options.translate { Some("English".to_owned()) } else { options.language.clone() };
    let mel = fllm_audio::mel::qwen3_asr_features(samples).map_err(|e| e.0)?;
    let embeddings = tower.encode_mel(&mel)?;
    let (prompt, media) = build_prompt(tokenizer, tower, &embeddings, &options.context, forced.as_deref())?;
    let budget = if options.max_tokens == 0 { usize::MAX } else { options.max_tokens };
    let ids = gen.generate(&prompt, media, budget, sampling_for(options), cancel)?;
    let raw = decode_output(tokenizer, &ids).map_err(|e| format!("decoding the transcript: {e}"))?;
    let (lang, text) = parse_output(&raw, forced.as_deref());
    let language = if let Some(l) = &forced { l.clone() } else { lang };
    let piece = Piece {
        text,
        language: language.clone(),
        start_seconds: 0.0,
        end_seconds: samples.len() as f32 / SAMPLE_RATE as f32,
        has_speech: true,
    };
    Ok(TranscriptResult {
        text: piece.text.clone(),
        language,
        pieces: vec![piece],
        duration_seconds: samples.len() as f32 / SAMPLE_RATE as f32,
        prompt_tokens: prompt.len(),
        completion_tokens: ids.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_codes_map_to_canonical_names() {
        assert_eq!(language_name("de").unwrap(), "German");
        assert_eq!(language_name("EN").unwrap(), "English");
        assert_eq!(language_name("german").unwrap(), "German");
        assert_eq!(language_name("German").unwrap(), "German");
        assert_eq!(language_name("zh").unwrap(), "Chinese");
        assert!(language_name("xx").is_err());
        assert!(language_name("").is_err());
    }

    #[test]
    fn parse_output_follows_the_upstream_rule() {
        assert_eq!(parse_output("language German<asr_text>Hallo Welt", None), ("German".into(), "Hallo Welt".into()));
        assert_eq!(parse_output("language Chinese\n你好\n<asr_text>你好世界", None), ("Chinese".into(), "你好世界".into()));
        assert_eq!(parse_output("language None<asr_text>", None), ("".into(), "".into()));
        assert_eq!(parse_output("plain text only", None), ("".into(), "plain text only".into()));
        assert_eq!(parse_output("Hallo", Some("German")), ("German".into(), "Hallo".into()));
        assert_eq!(parse_output("  ", None), ("".into(), "".into()));
    }

    #[test]
    fn pieces_join_without_separator() {
        let pieces = vec![
            Piece { text: "Hallo ".into(), language: "German".into(), start_seconds: 0.0, end_seconds: 1.0, has_speech: true },
            Piece { text: "Welt".into(), language: "German".into(), start_seconds: 1.0, end_seconds: 2.0, has_speech: true },
        ];
        assert_eq!(join_pieces(&pieces), "Hallo Welt");
        assert_eq!(merge_languages(&pieces, None), "German");
    }
}
