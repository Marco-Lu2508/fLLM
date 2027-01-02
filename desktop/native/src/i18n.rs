//! Language of the interface: the catalogue lookup for the native app.
//!
//! One catalogue file per language lives in `rust/engine/src/webui/i18n/<lang>.json` (the same files the
//! Studio embeds, so both interfaces share one text). A key is the English string the code passes to
//! [`tr`]; `{0}` `{1}` ... are the placeholders; a plural value is an object with `one`/`other` and, for
//! Russian and Hebrew, `few`/`many`/`two`. English is the fallback for a missing key.
//!
//! The language never changes what the model gets: system prompts, tool descriptions and API answers are
//! untouched by this module. Only what the window draws goes through [`tr`].
//!
//! The first start follows the system language and offers [`picker`] before any download; the
//! installer sibling's first-start flow calls that picker where its page is built (it owns `selfupdate.rs`
//! and its new module, so the picker lives here, in its own module).

use std::collections::BTreeMap;
use std::sync::RwLock;

/// The ten interface languages, in the order the picker shows them.
pub const LANGUAGES: [&str; 10] = ["en", "de", "fr", "es", "pt", "ru", "zh", "ja", "ko", "he"];

/// What each language calls itself.
pub fn native_name(code: &str) -> &'static str {
    match code {
        "de" => "Deutsch",
        "fr" => "Français",
        "es" => "Español",
        "pt" => "Português",
        "ru" => "Русский",
        "zh" => "简体中文",
        "ja" => "日本語",
        "ko" => "한국어",
        "he" => "עברית",
        _ => "English",
    }
}

pub fn is_valid(code: &str) -> bool {
    LANGUAGES.contains(&code)
}

/// The language for a system tag (`de-DE`, `zh_Hans`, `pt-BR` ...), or `None` when it is not one of the ten.
pub fn from_tag(tag: &str) -> Option<&'static str> {
    let t = tag.trim().to_lowercase().replace('_', "-");
    if LANGUAGES.contains(&t.as_str()) {
        return LANGUAGES.iter().find(|l| **l == t).copied();
    }
    let head = t.split('-').next().unwrap_or("");
    // zh-TW / zh-HK keep the simplified catalogue: there is no second Chinese catalogue.
    LANGUAGES.iter().find(|l| **l == head).copied()
}

/// The language for a chosen `FLLM_UI_LANG` value and a system-preference list, in this order:
/// the environment override first, then the system preferences in their own order. The POSIX
/// category chain (`LANGUAGE`, `LC_ALL`, `LC_MESSAGES`, `LANG`) is folded into the system list
/// by `system_language`, so this stays a pure function the tests can drive on every platform.
/// An unknown value is English, never an error.
pub fn system_language_from(forced: Option<&str>, system: &[String]) -> &'static str {
    if let Some(v) = forced {
        for part in v.split(':') {
            if let Some(l) = from_tag(part) {
                return l;
            }
        }
    }
    for tag in system {
        if let Some(l) = from_tag(tag) {
            return l;
        }
    }
    "en"
}

/// The language the system asks for: `FLLM_UI_LANG`, the POSIX category chain, then on Windows
/// and macOS the operating system's own preferred-language list (`sys_locale`, MIT/Apache-2.0 —
/// `GetUserPreferredUILanguages` / `CFLocaleCopyPreferredLanguages`; a Finder-started macOS app
/// and a Windows app rarely inherit the POSIX variables at all). An unknown value is English.
pub fn system_language() -> &'static str {
    let forced = std::env::var("FLLM_UI_LANG").ok();
    let mut system: Vec<String> = Vec::new();
    for var in ["LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(v) = std::env::var(var) {
            for part in v.split(':') {
                system.push(part.to_string());
            }
        }
    }
    // Windows and macOS only need the system calls; on Unix the POSIX chain above already ran
    // (and sys-locale would only re-read the same variables there).
    #[cfg(any(windows, target_os = "macos"))]
    {
        for tag in sys_locale::get_locales() {
            system.push(tag);
        }
    }
    system_language_from(forced.as_deref(), &system)
}

/// Whether the language is written right to left (only Hebrew here).
pub fn is_rtl(code: &str) -> bool {
    code == "he"
}

/// The BCP 47 tag for number and date formats of a language.
pub fn locale_tag(code: &str) -> &'static str {
    match code {
        "zh" => "zh-CN",
        "he" => "he-IL",
        "en" => "en-US",
        "de" => "de-DE",
        "fr" => "fr-FR",
        "es" => "es-ES",
        "pt" => "pt-BR",
        "ru" => "ru-RU",
        "ja" => "ja-JP",
        "ko" => "ko-KR",
        _ => "en-US",
    }
}

/// One catalogue entry: a plain text, or the plural forms of a count.
#[derive(Debug, Clone, PartialEq)]
pub enum Entry {
    Text(String),
    Plural(BTreeMap<String, String>),
}

fn parse_catalogue(json: &str) -> BTreeMap<String, Entry> {
    let mut out = BTreeMap::new();
    let Ok(value) = serde_json::from_str::<serde_json::Value>(json) else {
        return out;
    };
    let Some(obj) = value.as_object() else {
        return out;
    };
    for (key, v) in obj {
        if key.starts_with('_') {
            continue;
        }
        match v {
            serde_json::Value::String(s) => {
                out.insert(key.clone(), Entry::Text(s.clone()));
            }
            serde_json::Value::Object(forms) => {
                let mut map = BTreeMap::new();
                for (k2, v2) in forms {
                    if let Some(s2) = v2.as_str() {
                        map.insert(k2.clone(), s2.to_string());
                    }
                }
                if !map.is_empty() {
                    // a group such as "catalogue" holds its keys one level down
                    if map.contains_key("other") || map.contains_key("one") {
                        out.insert(key.clone(), Entry::Plural(map));
                    } else {
                        for (k2, s2) in map {
                            out.insert(format!("{key}.{k2}"), Entry::Text(s2));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn load_all() -> BTreeMap<&'static str, BTreeMap<String, Entry>> {
    let mut all = BTreeMap::new();
    // Pseudo language: every key becomes "⟦key⟧" so a window test can fail on any
    // on-screen text that never reached tr(). Built always (one extra map) but only reachable
    // when a test sets it; no production path produces the code.
    {
        let en = parse_catalogue(include_str!("../../../rust/engine/src/webui/i18n/en.json"));
        let pseudo: BTreeMap<String, Entry> = en
            .into_iter()
            .map(|(k, v)| {
                let marked = match &v {
                    Entry::Text(_) => Entry::Text(format!("⟦{k}⟧")),
                    Entry::Plural(forms) => Entry::Plural(forms.keys().map(|c| (c.clone(), format!("⟦{k}⟧"))).collect()),
                };
                (k, marked)
            })
            .collect();
        all.insert("pseudo", pseudo);
    }
    for code in LANGUAGES {
        let json = match code {
            "en" => include_str!("../../../rust/engine/src/webui/i18n/en.json"),
            "de" => include_str!("../../../rust/engine/src/webui/i18n/de.json"),
            "fr" => include_str!("../../../rust/engine/src/webui/i18n/fr.json"),
            "es" => include_str!("../../../rust/engine/src/webui/i18n/es.json"),
            "pt" => include_str!("../../../rust/engine/src/webui/i18n/pt.json"),
            "ru" => include_str!("../../../rust/engine/src/webui/i18n/ru.json"),
            "zh" => include_str!("../../../rust/engine/src/webui/i18n/zh.json"),
            "ja" => include_str!("../../../rust/engine/src/webui/i18n/ja.json"),
            "ko" => include_str!("../../../rust/engine/src/webui/i18n/ko.json"),
            "he" => include_str!("../../../rust/engine/src/webui/i18n/he.json"),
            _ => continue,
        };
        all.insert(code, parse_catalogue(json));
    }
    all
}

static CATALOGUES: std::sync::OnceLock<BTreeMap<&'static str, BTreeMap<String, Entry>>> = std::sync::OnceLock::new();
static CURRENT: RwLock<&'static str> = RwLock::new("en");

fn catalogues() -> &'static BTreeMap<&'static str, BTreeMap<String, Entry>> {
    CATALOGUES.get_or_init(load_all)
}

thread_local! {
    /// The language of this thread, when it set one. In the program only the window thread does, always together with
    /// `CURRENT`; the threads beside it read `CURRENT`. The tests run side by side in one process, each on a thread of its own.
    static HERE: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// The language every `tr` answers in right now.
pub fn current() -> &'static str {
    if let Some(lang) = HERE.get() {
        return lang;
    }
    *CURRENT.read().unwrap_or_else(|e| e.into_inner())
}

/// Sets the language `tr` answers in. Unknown codes are ignored (the language stays).
pub fn set_language(code: &str) {
    if let Some(lang) = set_language_here(code) {
        *CURRENT.write().unwrap_or_else(|e| e.into_inner()) = lang;
    }
}

/// Sets the language of this thread only: a test that switches it does not disturb the tests beside it. `pseudo` (every text
/// marked) is accepted here and nowhere else; the picker and `system_language()` only produce codes from `LANGUAGES`.
pub fn set_language_here(code: &str) -> Option<&'static str> {
    let lang = if code == "pseudo" { Some("pseudo") } else { LANGUAGES.iter().copied().find(|l| *l == code) };
    if lang.is_some() {
        HERE.set(lang);
    }
    lang
}

/// The catalogue of one language (empty when the code is unknown).
pub fn catalogue(code: &str) -> Option<&'static BTreeMap<String, Entry>> {
    catalogues().get(code)
}

/// The English catalogue, the fallback and the key list.
pub fn english() -> &'static BTreeMap<String, Entry> {
    catalogues().get("en").expect("the English catalogue is embedded")
}

fn fill(text: &str, values: &[String]) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && j < bytes.len() && bytes[j] == b'}' {
                if let Ok(n) = text[i + 1..j].parse::<usize>() {
                    if let Some(v) = values.get(n) {
                        out.push_str(v);
                        i = j + 1;
                        continue;
                    }
                }
            }
        }
        // copy one UTF-8 char
        let ch_len = utf8_len(bytes[i]);
        out.push_str(&text[i..(i + ch_len).min(text.len())]);
        i += ch_len;
    }
    out
}

fn utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b >= 0xF0 {
        4
    } else if b >= 0xE0 {
        3
    } else if b >= 0xC0 {
        2
    } else {
        1
    }
}

fn entry_text<'a>(entry: &'a Entry, category: &str) -> Option<&'a str> {
    match entry {
        Entry::Text(s) => Some(s.as_str()),
        Entry::Plural(forms) => forms.get(category).or_else(|| forms.get("other")).or_else(|| forms.get("one")).map(|s| s.as_str()),
    }
}

/// The plural category of `n` in `code` (the CLDR rules for the ten languages, integers).
pub fn plural_category(code: &str, n: i64) -> &'static str {
    let n = n.abs();
    match code {
        "ru" => {
            let m10 = n % 10;
            let m100 = n % 100;
            if m10 == 1 && m100 != 11 {
                "one"
            } else if (2..=4).contains(&m10) && !(12..=14).contains(&m100) {
                "few"
            } else if m10 == 0 || (5..=9).contains(&m10) || (11..=14).contains(&m100) {
                "many"
            } else {
                "other"
            }
        }
        "he" => {
            if n == 1 {
                "one"
            } else if n == 2 {
                "two"
            } else if n > 10 && n % 10 == 0 {
                "many"
            } else {
                "other"
            }
        }
        _ => {
            if n == 1 {
                "one"
            } else {
                "other"
            }
        }
    }
}

/// Translates `key` (an English string) into the current language, filling `{0}` `{1}` ... from `values`.
/// A missing key falls back to the English text, then to the key itself.
pub fn tr(key: &str, values: &[String]) -> String {
    let lang = current();
    // The pseudo catalogue marks every key it knows with ⟦key⟧. A key that is not in the
    // English catalogue at all - a variable label the scan cannot see ("Manual", "By speed")
    // - is marked ⟦?key⟧ instead, and the pseudo proof fails on it unless it is data.
    // A missing catalogue entry must stay visible, never pass silently as plain English.
    if lang == "pseudo" {
        let known = english().contains_key(key);
        let text = if known { format!("⟦{key}⟧") } else { format!("⟦?{key}⟧") };
        return if values.is_empty() { text } else { fill(&text, values) };
    }
    let text = catalogue(lang)
        .and_then(|c| c.get(key))
        .and_then(|e| entry_text(e, "other"))
        .or_else(|| english().get(key).and_then(|e| entry_text(e, "other")))
        .unwrap_or(key);
    if values.is_empty() {
        text.to_string()
    } else {
        fill(text, values)
    }
}

/// Translates a plural entry: `key` holds `{one, other, ...}` and `{0}` is the count.
pub fn tr_plural(key: &str, n: i64, rest: &[String]) -> String {
    let lang = current();
    // pseudo: known keys read ⟦key⟧, unknown ones ⟦?key⟧ (the same hole as in tr()).
    if lang == "pseudo" {
        let known = english().contains_key(key);
        let text = if known { format!("⟦{key}⟧") } else { format!("⟦?{key}⟧") };
        let mut values = vec![format_number(lang, n)];
        values.extend(rest.iter().cloned());
        return fill(&text, &values);
    }
    let category = plural_category(lang, n);
    let text = catalogue(lang)
        .and_then(|c| c.get(key))
        .and_then(|e| entry_text(e, category))
        .or_else(|| english().get(key).and_then(|e| entry_text(e, category)))
        .unwrap_or(key);
    let mut values = vec![format_number(lang, n)];
    values.extend(rest.iter().cloned());
    fill(text, &values)
}

/// Translates `key` in one fixed language (the fixtures compare the English words here
/// without depending on the language the window thread happens to carry).
pub fn tr_in(lang: &str, key: &str, values: &[String]) -> String {
    if lang == "pseudo" {
        let known = english().contains_key(key);
        let text = if known { format!("\u{27e6}{key}\u{27e7}") } else { format!("\u{27e6}?{key}\u{27e7}") };
        return if values.is_empty() { text } else { fill(&text, values) };
    }
    let text = catalogue(lang)
        .and_then(|c| c.get(key))
        .and_then(|e| entry_text(e, "other"))
        .or_else(|| english().get(key).and_then(|e| entry_text(e, "other")))
        .unwrap_or(key);
    if values.is_empty() {
        text.to_string()
    } else {
        fill(text, values)
    }
}

/// The plural form of `key` in one fixed language; `{0}` is the count.
pub fn tr_plural_in(lang: &str, key: &str, n: i64, rest: &[String]) -> String {
    if lang == "pseudo" {
        let known = english().contains_key(key);
        let text = if known { format!("\u{27e6}{key}\u{27e7}") } else { format!("\u{27e6}?{key}\u{27e7}") };
        let mut values = vec![format_number(lang, n)];
        values.extend(rest.iter().cloned());
        return fill(&text, &values);
    }
    let category = plural_category(lang, n);
    let text = catalogue(lang)
        .and_then(|c| c.get(key))
        .and_then(|e| entry_text(e, category))
        .or_else(|| english().get(key).and_then(|e| entry_text(e, category)))
        .unwrap_or(key);
    let mut values = vec![format_number(lang, n)];
    values.extend(rest.iter().cloned());
    fill(text, &values)
}

/// The flat text of a key in a language (for settings rows that were drawn before the language changed).
pub fn text_in(lang: &str, key: &str) -> String {
    catalogue(lang)
        .and_then(|c| c.get(key))
        .and_then(|e| entry_text(e, "other"))
        .or_else(|| english().get(key).and_then(|e| entry_text(e, "other")))
        .unwrap_or(key)
        .to_string()
}

/// Numbers grouped as the language groups them (`1,234` in English, `1.234` in German, `1 234` in Russian).
pub fn format_number(lang: &str, n: i64) -> String {
    let (sep, dec) = match lang {
        "de" | "pt" => ('.', ','),
        "fr" | "es" | "ru" => (' ', ','),
        "zh" | "ja" | "ko" => (',', '.'),
        "he" => (',', '.'),
        _ => (',', '.'),
    };
    let _ = dec;
    let negative = n < 0;
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(sep);
        }
        out.push(ch);
    }
    if negative {
        format!("-{out}")
    } else {
        out
    }
}

/// A count with grouped digits, e.g. `1,234 tokens`.
pub fn format_count(lang: &str, n: i64) -> String {
    format_number(lang, n)
}

/// Bytes as the Studio writes them (`formatBytes` of `core.js`), with the digits of the language.
/// A number with a fixed count of decimals, the decimal point of the language.
pub fn format_fixed(lang: &str, value: f64, decimals: usize) -> String {
    let s = format!("{value:.decimals$}");
    match lang {
        "de" | "pt" | "fr" | "es" | "ru" => s.replace('.', ","),
        _ => s,
    }
}

pub fn format_bytes(lang: &str, bytes: u64) -> String {
    if bytes == 0 {
        return "0 B".to_string();
    }
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut i = 0;
    while value >= 1024.0 && i < UNITS.len() - 1 {
        value /= 1024.0;
        i += 1;
    }
    let digits = if i == 0 {
        format_number(lang, bytes as i64)
    } else {
        let whole = value.trunc() as i64;
        let frac = ((value - whole as f64) * 10.0).round() as i64;
        let (sep, dec) = match lang {
            "de" | "pt" => ('.', ','),
            "fr" | "es" | "ru" => (' ', ','),
            _ => (',', '.'),
        };
        let _ = sep;
        if frac == 0 {
            format_number(lang, whole)
        } else {
            format!("{}{}{}", format_number(lang, whole), dec, frac)
        }
    };
    format!("{digits} {}", UNITS[i])
}

/// The date and time of a millisecond timestamp in the language (`toLocaleString` of the Studio).
pub fn format_datetime(lang: &str, ms: i64) -> String {
    let Some(dt) = chrono::DateTime::from_timestamp_millis(ms) else {
        return String::new();
    };
    let (date_fmt, sep) = match lang {
        "de" => ("%d.%m.%Y", ", "),
        "en" => ("%m/%d/%Y", ", "),
        _ => ("%Y-%m-%d", ", "),
    };
    format!("{}{}{}", dt.format(date_fmt), sep, dt.format("%H:%M:%S"))
}

/// The date of a millisecond timestamp in the language (`toLocaleDateString` of the Studio).
pub fn format_date(lang: &str, ms: i64) -> String {
    let Some(dt) = chrono::DateTime::from_timestamp_millis(ms) else {
        return String::new();
    };
    match lang {
        "de" => dt.format("%d.%m.%Y").to_string(),
        "en" => dt.format("%m/%d/%Y").to_string(),
        _ => dt.format("%Y-%m-%d").to_string(),
    }
}

/// The font family that carries the glyphs of a language on a system without them.
/// The app prefers the system fonts (`Font::with_name`); it bundles only the Hebrew face (112 KB, OFL),
/// because Chinese, Japanese and Korean full faces are 9 to 18 MB each and a system without any of them
/// is told what is missing instead (see `docs/user/localization.md`).
pub fn font_family_for(lang: &str) -> Option<(&'static str, &'static [u8])> {
    match lang {
        "he" => Some(("Noto Sans Hebrew", FONT_HEBREW)),
        _ => None,
    }
}

/// The bundled Hebrew face (Noto Sans Hebrew, SIL Open Font License 1.1; `licenses/OFL-NotoSansHebrew.txt`).
pub const FONT_HEBREW: &[u8] = include_bytes!("../assets/fonts/NotoSansHebrew.ttf");

/// What an iced `Font` of the language is: the UI font of the app, plus the bundled Hebrew face for Hebrew.
/// Chinese, Japanese and Korean come from the system (iced falls back to the platform fonts); when a system
/// has none, the picker text says so in that language (key `font.missing`).
pub fn font_for(lang: &str) -> iced::Font {
    match font_family_for(lang) {
        Some((family, _)) => iced::Font::with_name(family),
        None => crate::app::UI_FONT,
    }
}

/// The fonts to load at the start (the two Inter faces and, for Hebrew, the bundled one).
pub fn bundled_fonts() -> Vec<&'static [u8]> {
    vec![crate::app::FONT_REGULAR, crate::app::FONT_SEMIBOLD, FONT_HEBREW]
}

/// Removes every face of the font database that says `unitsPerEm = 0` or has no readable `head` table, and returns their names.
/// The text shaper divides by that number: one such face puts every later glyph of the line at infinity (macOS has one, and uses it
/// as the monospace fallback for Japanese and Chinese). Call it before the first text is laid out.
///
/// Only the table directory and two bytes of `head` are read, through the memory map of the database: a system has hundreds of faces, and a
/// collection of East Asian fonts is over 100 MB with many faces in one file.
pub fn clean_font_database() -> Vec<String> {
    let mut system = iced_graphics::text::font_system().write().unwrap_or_else(|e| e.into_inner());
    let names = remove_unusable_faces(system.raw().db_mut());
    if !names.is_empty() {
        eprintln!("[fllm] fonts without a usable size (unitsPerEm) are not used: {}", names.join(", "));
    }
    names
}

/// [`clean_font_database`] for one database.
pub fn remove_unusable_faces(db: &mut fontdb::Database) -> Vec<String> {
    let broken: Vec<(fontdb::ID, String)> = db
        .faces()
        .filter(|face| db.with_face_data(face.id, units_per_em).flatten().unwrap_or(0) == 0)
        .map(|face| (face.id, face.families.first().map_or_else(|| face.post_script_name.clone(), |(name, _)| name.clone())))
        .collect();
    for (id, _) in &broken {
        db.remove_face(*id);
    }
    broken.into_iter().map(|(_, name)| name).collect()
}

/// `head.unitsPerEm` of face `index` in the font file `data`.
fn units_per_em(data: &[u8], index: u32) -> Option<u16> {
    let head = ttf_parser::RawFace::parse(data, index).ok()?.table(ttf_parser::Tag::from_bytes(b"head"))?;
    Some(u16::from_be_bytes([*head.get(18)?, *head.get(19)?]))
}

/// The picker of the first start and of Settings: every language in its own name, so a person who reads
/// none of the others can still find theirs. Choosing applies the language at once (no restart) and
/// closes the first-start layer; the caller is `App::first_start_window`.
pub fn picker<'a>(t: crate::theme::Tokens, current_lang: &str) -> iced::Element<'a, crate::app::Message> {
    use iced::widget::{button, column, container, row, text};
    let mut list = column![].spacing(2);
    for code in LANGUAGES {
        let chosen = code == current_lang;
        list = list.push(
            button(
                row![
                    text(if chosen { "✓" } else { " " }).size(13).color(t.muted),
                    text(native_name(code)).size(13).color(if chosen { t.primary } else { t.fg_soft }).width(iced::Length::Fill),
                ]
                .spacing(8)
                .align_y(iced::Alignment::Center),
            )
            .on_press(crate::app::Message::LookLang(code.to_string()))
            .padding([6, 10])
            .width(iced::Length::Fill)
            .style(move |_, status| {
                let hovered = matches!(status, button::Status::Hovered | button::Status::Pressed);
                button::Style {
                    background: Some(iced::Background::Color(if chosen { t.primary_soft } else if hovered { t.fill_hover } else { iced::Color::TRANSPARENT })),
                    text_color: if chosen { t.primary } else { t.fg_soft },
                    border: iced::border::rounded(8),
                    ..Default::default()
                }
            }),
        );
    }
    column![text(tr("Language", &[])).size(13).color(t.fg), list, container(text(tr("Language of the interface. The model still answers as it did; this only changes what the app shows.", &[])).size(12).color(t.muted)).width(iced::Length::Fill)]
        .spacing(6)
        .into()
}

/// The note under the picker on a system without CJK fonts: it names what is missing, in the chosen language.
pub fn font_note(lang: &str) -> Option<String> {
    match lang {
        "zh" | "ja" | "ko" => {
            let present = std::env::var_os("FLLM_ASSUME_CJK_FONT").is_some();
            if present {
                None
            } else {
                Some(text_in(lang, "font.missing"))
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_tag_is_english() {
        assert_eq!(from_tag("xx-YY"), None);
        assert_eq!(from_tag("de-DE"), Some("de"));
        assert_eq!(from_tag("zh_TW"), Some("zh"));
        assert_eq!(from_tag("pt-BR"), Some("pt"));
    }

    #[test]
    fn a_language_set_on_one_thread_leaves_the_others_alone() {
        let before = std::thread::spawn(current).join().unwrap();
        set_language_here("ja");
        assert_eq!(current(), "ja");
        assert_eq!(std::thread::spawn(current).join().unwrap(), before);
        assert_eq!(set_language_here("xx"), None);
        assert_eq!(current(), "ja", "an unknown code changes nothing");
    }

    #[test]
    fn a_missing_key_falls_back_to_the_key() {
        set_language_here("de");
        assert_eq!(tr("No such key anywhere", &[]), "No such key anywhere");
        set_language_here("en");
    }

    #[test]
    fn placeholders_are_filled_by_number() {
        assert_eq!(fill("Hello {0} of {1}", &["a".into(), "b".into()]), "Hello a of b");
        assert_eq!(fill("no slots", &[]), "no slots");
        assert_eq!(fill("{2}", &["a".into()]), "{2}");
    }

    #[test]
    fn russian_plurals_follow_the_cldr_rule() {
        assert_eq!(plural_category("ru", 1), "one");
        assert_eq!(plural_category("ru", 2), "few");
        assert_eq!(plural_category("ru", 5), "many");
        assert_eq!(plural_category("ru", 21), "one");
        assert_eq!(plural_category("ru", 25), "many");
        assert_eq!(plural_category("ru", 111), "many");
    }

    #[test]
    fn hebrew_plurals_have_two_and_many() {
        assert_eq!(plural_category("he", 1), "one");
        assert_eq!(plural_category("he", 2), "two");
        assert_eq!(plural_category("he", 20), "many");
        assert_eq!(plural_category("he", 3), "other");
    }

    #[test]
    fn numbers_are_grouped_by_language() {
        assert_eq!(format_number("en", 1234567), "1,234,567");
        assert_eq!(format_number("de", 1234567), "1.234.567");
        assert_eq!(format_number("ru", 1234567), "1 234 567");
        assert_eq!(format_number("de", -1234), "-1.234");
    }

    #[test]
    fn every_language_has_a_catalogue() {
        for code in LANGUAGES {
            assert!(catalogue(code).is_some(), "catalogue for {code}");
        }
    }
}
