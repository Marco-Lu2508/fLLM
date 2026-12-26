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

use crate::asr::decode::{has_speech, segment, DecodedAudio, SegmentConfig, Segment, SAMPLE_RATE};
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
            let mut chars = s.chars();
            let first = chars.next().unwrap_or('\0');
            let canon = format!("{}{}", first.to_uppercase().collect::<String>(), chars.as_str().to_ascii_lowercase());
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
    /// Mean log-probability of the tokens this piece generated, when the
    /// runtime reported them (`None` when it did not).
    pub avg_logprob: Option<f32>,
    /// True when the token budget ended this piece before the model stopped.
    pub truncated: bool,
}

/// The result of one request over a whole recording.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptResult {
    pub text: String,
    pub language: String,
    pub pieces: Vec<Piece>,
    /// True when the token budget ended a piece early (the answer says so).
    pub truncated: bool,
    /// Seconds of audio.
    pub duration_seconds: f32,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

/// What the caller asks for.
#[derive(Clone, Debug, Default)]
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
                let mut vchars = val.chars();
                let vfirst = vchars.next().unwrap_or('\0');
                lang = format!("{}{}", vfirst.to_uppercase().collect::<String>(), vchars.as_str().to_ascii_lowercase());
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

/// Joins piece texts. The upstream package joins chunk texts with `""`.join
/// because its chunks are cut at fixed lengths and keep their spaces; our
/// pieces are trimmed at VAD cuts, so a separator is added except between
/// Chinese, Japanese or Thai characters, which take no spaces.
pub fn join_pieces(pieces: &[Piece]) -> String {
    let mut out = String::new();
    for piece in pieces {
        if piece.text.is_empty() {
            continue;
        }
        if !out.is_empty() && needs_space(out.chars().last().unwrap(), piece.text.chars().next().unwrap()) {
            out.push(' ');
        }
        out.push_str(piece.text.trim());
    }
    out
}

fn needs_space(left: char, right: char) -> bool {
    fn cjk_or_thai(c: char) -> bool {
        matches!(c, '\u{4e00}'..='\u{9fff}' | '\u{3040}'..='\u{30ff}' | '\u{0e00}'..='\u{0e7f}')
    }
    !cjk_or_thai(left) && !cjk_or_thai(right)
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
pub fn build_prompt(tokenizer: &TokenizerBundle, tower: &Qwen3AsrEncoder, embeddings: &[f32], context: &str, forced_language: Option<&str>) -> Result<(Vec<i64>, MediaInputs), String> {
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
    let rows = embeddings.len() / tower.cfg.output_dim;
    for &id in &[start, pad, end] {
        if id < 0 || id as usize >= tokenizer.vocab_size() {
            return Err(format!("audio token id {id} is outside the tokenizer vocabulary"));
        }
    }
    ids.push(start);
    let audio_at = ids.len();
    ids.extend(std::iter::repeat_n(pad, rows));
    ids.push(end);
    ids.extend(enc("<|im_end|>\n<|im_start|>assistant\n")?);
    if let Some(lang) = forced_language {
        ids.extend(enc(&format!("language {lang}"))?);
        ids.push(special_id(tokenizer, "<asr_text>")?);
    }
    let overrides: Vec<(usize, Vec<f32>)> = embeddings.chunks_exact(tower.cfg.output_dim).enumerate().map(|(i, row)| (audio_at + i, row.to_vec())).collect();
    let media = MediaInputs { overrides, mrope: None, deepstack: Vec::new(), visible_lengths: None };
    Ok((ids, media))
}

/// One generation as the worker runs it: prompt tokens plus overrides in,
/// generated token ids (and their per-token log-probabilities, when the
/// runtime reported them) out. The server submits through the runtime
/// worker; tests substitute a scripted implementation.
pub type Generated = (Vec<i64>, Vec<f32>);

/// Drives one whole recording through `generate`, piece by piece, honouring
/// `cancel` between pieces and before each generation (the generation itself
/// is cancelled by dropping its output channel; see the server adapter).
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
    let mut truncated = false;
    for seg in &segments {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let piece_samples = seg.samples(&audio.samples);
        let start_s = seg.start as f32 / SAMPLE_RATE as f32;
        let end_s = seg.end as f32 / SAMPLE_RATE as f32;
        if !has_speech(piece_samples, 0.5)? {
            pieces.push(Piece { text: String::new(), language: String::new(), start_seconds: start_s, end_seconds: end_s, has_speech: false, avg_logprob: None, truncated: false });
            continue;
        }
        let mel = fllm_audio::mel::qwen3_asr_features(piece_samples).map_err(|e| e.0)?;
        let embeddings = tower.encode_mel_flat(&mel)?;
        let (prompt, media) = build_prompt(tokenizer, tower, &embeddings, &options.context, forced.as_deref())?;
        prompt_tokens += prompt.len();
        let this_budget = if budget_left == 0 { usize::MAX } else { budget_left.max(1) };
        let sampling = sampling_for(options);
        let (ids, logprobs) = gen.generate(&prompt, media, this_budget, sampling, cancel)?;
        completion_tokens += ids.len();
        let raw = decode_output(tokenizer, &ids).map_err(|e| format!("decoding the transcript: {e}"))?;
        let (lang, text) = parse_output(&raw, forced.as_deref());
        let avg_logprob = if logprobs.is_empty() { None } else { Some(logprobs.iter().sum::<f32>() / logprobs.len() as f32) };
        // A piece that spent the whole remaining budget without a stop token
        // was cut by the cap, not finished by the model.
        let piece_truncated = this_budget != usize::MAX && ids.len() >= this_budget && !ends_with_stop(tokenizer, &ids);
        truncated |= piece_truncated;
        pieces.push(Piece { text, language: if forced.is_some() { forced.clone().unwrap() } else { lang }, start_seconds: start_s, end_seconds: end_s, has_speech: true, avg_logprob, truncated: piece_truncated });
        if options.max_tokens != 0 {
            budget_left = options.max_tokens.saturating_sub(completion_tokens);
            if budget_left == 0 && seg.end < audio.samples.len() {
                for rest in segments.iter().skip_while(|s| s.start < seg.end) {
                    pieces.push(Piece {
                        text: String::new(),
                        language: String::new(),
                        start_seconds: rest.start as f32 / SAMPLE_RATE as f32,
                        end_seconds: rest.end as f32 / SAMPLE_RATE as f32,
                        has_speech: false,
                        avg_logprob: None,
                        truncated: false,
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
        truncated,
        duration_seconds: audio.samples.len() as f32 / SAMPLE_RATE as f32,
        prompt_tokens,
        completion_tokens,
    })
}

fn ends_with_stop(tokenizer: &TokenizerBundle, ids: &[i64]) -> bool {
    ids.last().is_some_and(|&id| tokenizer.eos_ids().contains(&(id as u32)))
}

pub fn sampling_for(options: &TranscribeOptions) -> SamplingParams {
    let mut s = SamplingParams { speculative: false, ..Default::default() };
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
    fn generate(&self, prompt: &[i64], media: MediaInputs, max_tokens: usize, sampling: SamplingParams, cancel: &AtomicBool) -> Result<Generated, String>;
}

impl<F> Generator for F
where
    F: Fn(&[i64], MediaInputs, usize, SamplingParams, &AtomicBool) -> Result<Generated, String> + Send + Sync,
{
    fn generate(&self, prompt: &[i64], media: MediaInputs, max_tokens: usize, sampling: SamplingParams, cancel: &AtomicBool) -> Result<Generated, String> {
        self(prompt, media, max_tokens, sampling, cancel)
    }
}

/// Transcribes decoded samples in one piece without segmentation (realtime
/// utterances arrive already cut by the turn controller).
pub fn transcribe_utterance(tower: &Qwen3AsrEncoder, tokenizer: &TokenizerBundle, gen: &dyn Generator, samples: &[f32], options: &TranscribeOptions, cancel: &AtomicBool) -> Result<TranscriptResult, String> {
    if samples.is_empty() {
        return Err("the audio holds no samples".into());
    }
    let forced = if options.translate { Some("English".to_owned()) } else { options.language.clone() };
    let mel = fllm_audio::mel::qwen3_asr_features(samples).map_err(|e| e.0)?;
    let embeddings = tower.encode_mel_flat(&mel)?;
    let (prompt, media) = build_prompt(tokenizer, tower, &embeddings, &options.context, forced.as_deref())?;
    let budget = if options.max_tokens == 0 { usize::MAX } else { options.max_tokens };
    let (ids, logprobs) = gen.generate(&prompt, media, budget, sampling_for(options), cancel)?;
    let raw = decode_output(tokenizer, &ids).map_err(|e| format!("decoding the transcript: {e}"))?;
    let (lang, text) = parse_output(&raw, forced.as_deref());
    let language = if let Some(l) = &forced { l.clone() } else { lang };
    let avg_logprob = if logprobs.is_empty() { None } else { Some(logprobs.iter().sum::<f32>() / logprobs.len() as f32) };
    let piece_truncated = budget != usize::MAX && ids.len() >= budget && !ends_with_stop(tokenizer, &ids);
    let piece = Piece {
        text,
        language: language.clone(),
        start_seconds: 0.0,
        end_seconds: samples.len() as f32 / SAMPLE_RATE as f32,
        has_speech: true,
        avg_logprob,
        truncated: piece_truncated,
    };
    Ok(TranscriptResult {
        text: piece.text.clone(),
        language,
        pieces: vec![piece],
        truncated: piece_truncated,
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
        // A first character of more than one byte is an error, not a panic.
        assert!(language_name("\u{e9}").is_err());
        assert!(language_name("\u{4e2d}\u{6587}").is_err());
    }

    #[test]
    fn parse_output_follows_the_upstream_rule() {
        assert_eq!(parse_output("language German<asr_text>Hallo Welt", None), ("German".into(), "Hallo Welt".into()));
        assert_eq!(parse_output("language Chinese\n\u{4f60}\u{597d}\n<asr_text>\u{4f60}\u{597d}\u{4e16}\u{754c}", None), ("Chinese".into(), "\u{4f60}\u{597d}\u{4e16}\u{754c}".into()));
        assert_eq!(parse_output("language None<asr_text>", None), ("".into(), "".into()));
        assert_eq!(parse_output("plain text only", None), ("".into(), "plain text only".into()));
        assert_eq!(parse_output("Hallo", Some("German")), ("German".into(), "Hallo".into()));
        assert_eq!(parse_output("  ", None), ("".into(), "".into()));
        // A multi-byte first letter in the reported language must not panic.
        let (_, text) = parse_output("language \u{e9}tude<asr_text>texte", None);
        assert_eq!(text, "texte");
    }

    #[test]
    fn pieces_join_with_a_space_except_between_cjk_or_thai() {
        fn piece(text: &str) -> Piece {
            Piece { text: text.into(), language: "German".into(), start_seconds: 0.0, end_seconds: 1.0, has_speech: true, avg_logprob: None, truncated: false }
        }
        // The cut pieces of a long recording: no trailing space to hide behind.
        assert_eq!(join_pieces(&[piece("Ende"), piece("Naechster Satz.")]), "Ende Naechster Satz.");
        assert_eq!(join_pieces(&[piece("Hallo "), piece("Welt")]), "Hallo Welt");
        assert_eq!(join_pieces(&[piece(""), piece("Text"), piece("")]), "Text");
        assert_eq!(join_pieces(&[piece("\u{4f60}\u{597d}"), piece("\u{4e16}\u{754c}")]), "\u{4f60}\u{597d}\u{4e16}\u{754c}");
        assert_eq!(join_pieces(&[piece("\u{3053}\u{3093}"), piece("\u{306b}\u{3061}\u{306f}")]), "\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}");
        assert_eq!(merge_languages(&[piece("a")], None), "German");
    }
}
