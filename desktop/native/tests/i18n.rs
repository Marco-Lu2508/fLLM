//! The catalogue of the native app: every language carries every English key, no entry is empty, the
//! placeholders match, and the plurals of Russian and Hebrew carry their special forms. The same files
//! the Studio embeds (`rust/engine/src/webui/i18n/*.json`) are parsed here, so both interfaces share one text.
//! Every catalogue key is used by the code or the page, and every used key exists.

use fllm_app::i18n::{catalogue, english, is_rtl, plural_category, Entry, LANGUAGES};
use std::collections::BTreeSet;

fn placeholders(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '{' {
            let mut num = String::new();
            while let Some(&n) = chars.peek() {
                if n.is_ascii_digit() {
                    num.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
            if chars.peek() == Some(&'}') && !num.is_empty() {
                chars.next();
                out.insert(num);
            }
        }
    }
    out
}

fn entry_placeholders(entry: &Entry) -> BTreeSet<String> {
    match entry {
        Entry::Text(s) => placeholders(s),
        Entry::Plural(forms) => {
            let mut first: Option<BTreeSet<String>> = None;
            for (form, text) in forms {
                if form == "two" {
                    continue;
                }
                let set = placeholders(text);
                match &first {
                    None => first = Some(set),
                    Some(f) => assert_eq!(&set, f, "plural forms disagree on placeholders"),
                }
            }
            first.unwrap_or_default()
        }
    }
}

fn is_empty(entry: &Entry) -> bool {
    match entry {
        Entry::Text(s) => s.trim().is_empty(),
        Entry::Plural(forms) => forms.values().any(|s| s.trim().is_empty()),
    }
}

#[test]
fn every_language_has_exactly_the_english_keys() {
    let want: Vec<&String> = english().keys().collect();
    for code in LANGUAGES {
        let cat = catalogue(code).unwrap_or_else(|| panic!("catalogue for {code}"));
        let got: Vec<&String> = cat.keys().collect();
        assert_eq!(got, want, "keys of {code}.json differ from en.json");
    }
}

#[test]
fn no_entry_is_empty_or_mismatched() {
    for code in LANGUAGES {
        let cat = catalogue(code).unwrap();
        for (key, entry) in cat {
            assert!(!is_empty(entry), "{code}: empty text for {key:?}");
            assert_eq!(
                entry_placeholders(entry),
                entry_placeholders(&english()[key]),
                "{code}: placeholders of {key:?} differ from English"
            );
        }
    }
}

#[test]
fn plurals_carry_the_special_forms() {
    for (key, entry) in english() {
        if let Entry::Plural(_) = entry {
            for code in ["ru", "he"] {
                if let Entry::Plural(forms) = &catalogue(code).unwrap()[key] {
                    assert!(forms.contains_key("one") && forms.contains_key("other"), "{code}: {key:?} lacks one/other");
                } else {
                    panic!("{code}: {key:?} is not a plural object");
                }
            }
            if let Entry::Plural(ru) = &catalogue("ru").unwrap()[key] {
                assert!(ru.contains_key("few") && ru.contains_key("many"), "ru: {key:?} lacks few/many");
            }
            if let Entry::Plural(he) = &catalogue("he").unwrap()[key] {
                assert!(he.contains_key("two") && he.contains_key("many"), "he: {key:?} lacks two/many");
            }
        }
    }
}

#[test]
fn hebrew_is_the_only_right_to_left_language() {
    assert!(is_rtl("he"));
    for code in LANGUAGES {
        if code != "he" {
            assert!(!is_rtl(code), "{code} is not right to left");
        }
    }
}

#[test]
fn the_lookup_falls_back_and_fills() {
    use fllm_app::i18n::{set_language_here, tr, tr_plural};
    // the tests run side by side in one process, so the language is set and read in one test
    set_language_here("de");
    let got = tr("Rewound: {0} message(s) after this one are hidden.", &["3".into()]);
    assert_eq!(got, "Zurückgespult: 3 Nachricht(en) danach sind ausgeblendet.");
    assert_eq!(tr("Cancel", &[]), "Abbrechen");
    assert_eq!(tr("No such key anywhere", &[]), "No such key anywhere");
    set_language_here("ru");
    assert_eq!(tr_plural("sessions.count", 5, &[]), "5 сессий скопировано");
    assert_eq!(tr_plural("sessions.count", 2, &[]), "2 сессии скопированы");
    set_language_here("en");
    assert_eq!(plural_category("ru", 21), "one");
}

#[test]
fn numbers_and_sizes_follow_the_language() {
    use fllm_app::i18n::{format_bytes, format_number};
    assert_eq!(format_number("en", 1234567), "1,234,567");
    assert_eq!(format_number("de", 1234567), "1.234.567");
    assert_eq!(format_number("ru", 1234567), "1 234 567");
    assert_eq!(format_bytes("en", 0), "0 B");
    assert_eq!(format_bytes("de", 1536), "1,5 KB");
    assert_eq!(format_bytes("en", 1536), "1.5 KB");
}

/// The strings the window tests look for are English: the language is set explicitly so a machine whose
/// system language is German (or whose saved choice is) does not turn them red. (`FLLM_UI_LANG=en` on
/// the command line does the same for a whole run.)
#[test]
fn the_tests_run_in_english() {
    use fllm_app::i18n::{current, set_language_here, system_language};
    set_language_here("en");
    assert_eq!(current(), "en");
    let _ = system_language();
}

#[test]
fn every_key_is_used_and_every_used_key_exists() {
    // The used set is computed the same way as in the web test (i18n-scan.js usedKeys()):
    // shell data-i18n attributes, Studio tr()/trPlural() calls, native tr()/tr_plural()/text_in() calls.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut used: BTreeSet<String> = BTreeSet::new();
    fn walk_files(dir: &std::path::Path, ext: &str, sink: &mut Vec<std::path::PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() { walk_files(&p, ext, sink); }
                else if p.extension().map(|x| x == ext).unwrap_or(false) { sink.push(p); }
            }
        }
    }
    let decode = |s: &str| s.replace("&amp;", "&").replace("&gt;", ">").replace("&lt;", "<").replace("&quot;", "\"").replace("&#39;", "'");
    let shell_raw = std::fs::read_to_string(root.join("rust/engine/src/webui/shell.html")).unwrap();
    // the removed coding surface is out of scope, exactly as in i18n-scan.js
    let shell = match (shell_raw.find("surface-code"), shell_raw.find("</section>")) {
        (Some(a), Some(b)) if b > a => format!("{}{}", &shell_raw[..a], &shell_raw[b..]),
        _ => shell_raw,
    };
    for cap in shell.split("data-i18n").skip(1) {
        // both quote forms: a placeholder whose text carries double quotes is single-quoted
        let first_dq = cap.find('"');
        let first_sq = cap.find('\'');
        let (start, q) = match (first_dq, first_sq) {
            (Some(d), Some(s)) if s < d => (s, '\''),
            (Some(d), _) => (d, '"'),
            (None, Some(s)) => (s, '\''),
            (None, None) => continue,
        };
        if let Some(end) = cap[start + 1..].find(q) {
            let k = decode(&cap[start + 1..start + 1 + end]);
            if !k.is_empty() { used.insert(k); }
        }
    }
    let mut files = Vec::new();
    walk_files(&root.join("rust/engine/src/webui"), "js", &mut files);
    walk_files(&root.join("desktop/native/src"), "rs", &mut files);
    // the scan's own files hold no interface text; everything else is in scope
    let skip_web = ["i18n.js", "i18n-scan.js", "voice.test.js"];
    let skip_rs = ["i18n.rs"];
    for f in &files {
        let name = f.file_name().unwrap().to_string_lossy().into_owned();
        if skip_web.contains(&name.as_str()) || skip_rs.contains(&name.as_str()) { continue; }
        let src = std::fs::read_to_string(f).unwrap_or_default();
        for pat in ["tr(\"", "trPlural(\"", "tr_plural(\"", "tr('", "trPlural('"] {
            let mut rest = src.as_str();
            while let Some(i) = rest.find(pat) {
                let tail = &rest[i + pat.len()..];
                // keys are short English UI texts: skip escapes that start a non-key literal
                // (newline joins, separators) — the catalogue is the authority, garbage here
                // would only be "missing" noise.
                if tail.starts_with("\\n") || tail.starts_with(" |") || tail.starts_with(" It") {
                    rest = &rest[i + pat.len()..];
                    continue;
                }
                let mut key = String::new();
                let mut chars = tail.chars();
                let endq = if pat.ends_with('\'') { '\'' } else { '"' };
                while let Some(c) = chars.next() {
                    if c == '\\' {
                        match chars.next() {
                            Some('n') => key.push('\n'),
                            Some('"') => key.push('"'),
                            Some('\'') => key.push('\''),
                            Some(other) => { key.push(other); }
                            None => {}
                        }
                    } else if c == endq {
                        break;
                    } else {
                        key.push(c);
                    }
                }
                if key.len() >= 2 && key.chars().any(|c| c.is_alphabetic()) { used.insert(key); }
                rest = &rest[i + pat.len()..];
            }
        }
        // markdown.js wraps the lookup in a local L() so the file also runs alone in its test
        if name == "markdown.js" {
            let mut rest = src.as_str();
            while let Some(i) = rest.find("L('") {
                let tail = &rest[i + 3..];
                if let Some(j) = tail.find('\'') {
                    let key = &tail[..j];
                    if key.len() >= 2 && key.chars().any(|c| c.is_alphabetic()) { used.insert(key.to_string()); }
                }
                rest = &rest[i + 3..];
            }
        }
        let mut rest = src.as_str();
        while let Some(i) = rest.find("text_in(") {
            // a word boundary before the name, as in the JS scan: `driver_text_in(` is not a lookup
            let before_ok = i == 0 || !rest.as_bytes()[i - 1].is_ascii_alphanumeric() && rest.as_bytes()[i - 1] != b'_';
            let tail = &rest[i..];
            if before_ok {
                if let Some(q) = tail.find('"') {
                    if let Some(j) = tail[q + 1..].find('"') { used.insert(tail[q + 1..q + 1 + j].to_string()); }
                }
            }
            rest = &rest[i + 8..];
        }
    }
    // Keys fed as literals to helpers that tr() their label/title argument (card, small_button,
    // segmented, danger_card, item, setting...): found from the code, mirroring i18n-scan.js.
    {
        let helper_keys: BTreeSet<String> = english().keys().cloned().collect();
        let mut tr_helpers: BTreeSet<String> = BTreeSet::new();
        for f in &files {
            let name = f.file_name().unwrap().to_string_lossy().into_owned();
            if skip_web.contains(&name.as_str()) || skip_rs.contains(&name.as_str()) { continue; }
            let src = std::fs::read_to_string(f).unwrap_or_default();
            let mut rest = src.as_str();
            while let Some(i) = rest.find("fn ") {
                let tail = &rest[i + 3..];
                let name_end = tail.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(0);
                let fname = &tail[..name_end];
                if let Some(pb) = tail[name_end..].find('(') {
                    let after = &tail[name_end + pb + 1..];
                    if let Some(pe) = after.find(')') {
                        let params = &after[..pe];
                        if let Some(body_start) = after[pe..].find('{') {
                            let body = &after[pe + body_start..];
                            let body_end = body.find("\n}").unwrap_or(body.len());
                            let body = &body[..body_end];
                            for param in params.split(',') {
                                let pname = param.trim().split(|c: char| c == ':' || c.is_whitespace()).next().unwrap_or("").trim();
                                if pname.is_empty() { continue; }
                                let needle = format!("i18n::tr({pname}");
                                let needle2 = format!("i18n::tr(&{pname}");
                                if body.contains(&needle) || body.contains(&needle2) {
                                    tr_helpers.insert(fname.to_string());
                                }
                            }
                            rest = &after[pe + body_start + body_end..];
                            continue;
                        }
                    }
                }
                rest = &rest[i + 3..];
            }
        }
        for f in &files {
            let name = f.file_name().unwrap().to_string_lossy().into_owned();
            if skip_web.contains(&name.as_str()) || skip_rs.contains(&name.as_str()) { continue; }
            let src = std::fs::read_to_string(f).unwrap_or_default();
            for h in &tr_helpers {
                let pat = format!("{h}(");
                let mut rest = src.as_str();
                while let Some(i) = rest.find(&pat) {
                    let tail = &rest[i + pat.len()..];
                    if let Some(q) = tail.find('"') {
                        // only literals inside this call's parentheses (before its close at depth 0 is approximated by first quote well inside)
                        let lit = &tail[q + 1..];
                        if let Some(e) = lit.find('"') {
                            let k = lit[..e].replace("\\\"", "\"").replace("\\n", "\n");
                            if helper_keys.contains(&k) { used.insert(k); }
                        }
                    }
                    rest = &rest[i + pat.len()..];
                }
            }
        }
    }
    // Bare catalogue literals in the Studio scripts (builder arms a display site tr()s,
    // template texts with holes as {0},{1},...): catalogue-gated, mirroring i18n-scan.js.
    {
        let keys: BTreeSet<String> = english().keys().cloned().collect();
        for f in &files {
            let name = f.file_name().unwrap().to_string_lossy().into_owned();
            if skip_web.contains(&name.as_str()) || !name.ends_with(".js") { continue; }
            let src = std::fs::read_to_string(f).unwrap_or_default();
            let bytes: Vec<char> = src.chars().collect();
            let mut i = 0usize;
            while i < bytes.len() {
                let c = bytes[i];
                if c == '/' && i + 1 < bytes.len() && bytes[i + 1] == '/' {
                    while i < bytes.len() && bytes[i] != '\n' { i += 1; }
                    continue;
                }
                if c == '/' && i + 1 < bytes.len() && bytes[i + 1] == '*' {
                    while i + 1 < bytes.len() && !(bytes[i] == '*' && bytes[i + 1] == '/') { i += 1; }
                    i += 2;
                    continue;
                }
                if c == '`' {
                    let mut tmpl = String::new();
                    let mut hole = 0usize;
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == '\\' && i + 1 < bytes.len() && bytes[i + 1] == '$' { tmpl.push('$'); i += 2; continue; }
                        if bytes[i] == '\\' { if i + 1 < bytes.len() { tmpl.push(bytes[i + 1]); } i += 2; continue; }
                        if bytes[i] == '`' { i += 1; break; }
                        if bytes[i] == '$' && i + 1 < bytes.len() && bytes[i + 1] == '{' {
                            tmpl.push_str(&format!("{{{hole}}}"));
                            hole += 1;
                            let mut depth = 1i32;
                            i += 2;
                            while i < bytes.len() && depth > 0 {
                                if bytes[i] == '{' { depth += 1; } else if bytes[i] == '}' { depth -= 1; }
                                i += 1;
                            }
                            continue;
                        }
                        tmpl.push(bytes[i]);
                        i += 1;
                    }
                    if keys.contains(&tmpl) { used.insert(tmpl); }
                    continue;
                }
                if c == '"' || c == '\'' {
                    let q = c;
                    let mut raw = String::new();
                    let mut closed = false;
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == '\\' {
                            if i + 1 < bytes.len() { raw.push(bytes[i]); raw.push(bytes[i + 1]); }
                            i += 2;
                            continue;
                        }
                        if bytes[i] == q { closed = true; i += 1; break; }
                        if bytes[i] == '\n' { break; }
                        raw.push(bytes[i]);
                        i += 1;
                    }
                    if closed {
                        let key = raw.replace("\\\"", "\"").replace("\\'", "'");
                        if keys.contains(&key) { used.insert(key); }
                    }
                    continue;
                }
                i += 1;
            }
        }
    }
    // Bare catalogue literals anywhere in an in-scope file (ternary arms fed to tr(),
    // label_key fields, const titles): catalogue-gated, mirroring i18n-scan.js.
    {
        let keys: BTreeSet<String> = english().keys().cloned().collect();
        for f in &files {
            let name = f.file_name().unwrap().to_string_lossy().into_owned();
            if skip_web.contains(&name.as_str()) || skip_rs.contains(&name.as_str()) { continue; }
            let src = std::fs::read_to_string(f).unwrap_or_default();
            let mut rest = src.as_str();
            while let Some(i) = rest.find('"') {
                let tail = &rest[i + 1..];
                let mut key = String::new();
                let mut chars = tail.chars();
                let mut closed = false;
                while let Some(c) = chars.next() {
                    if c == '\\' {
                        match chars.next() {
                            Some('n') => key.push('\n'),
                            Some('"') => key.push('"'),
                            Some('u') => {
                                // Rust \u{XXXX} escapes spell the catalogue key's literal char
                                let hex: String = chars.by_ref().skip_while(|c| *c == '{').take_while(|c| *c != '}').collect();
                                if let Ok(n) = u32::from_str_radix(&hex, 16) {
                                    if let Some(c) = char::from_u32(n) { key.push(c); }
                                }
                            }
                            Some(other) => { key.push(other); }
                            None => {}
                        }
                    } else if c == '"' {
                        closed = true;
                        break;
                    } else {
                        key.push(c);
                    }
                }
                if closed && keys.contains(&key) { used.insert(key); }
                rest = if let Some(j) = tail.find('"') { &tail[j + 1..] } else { "" };
            }
        }
    }
    used.insert("catalogue.help".to_string());
    // Server-written sentences the page translates at its display site (tr(note) in connect.js,
    // tr(data.note) in skills.js, tr(d.notes) in panels.js) and the preset names the server
    // sends (tr(t.name) in providers.js): their literals live in Rust, not in a web script.
    // The same list as SERVER_SENTENCES in rust/engine/src/webui/tests/i18n-scan.js.
    for k in [
        "Claude Code (Anthropic Messages API): environment variables or .claude/settings.local.json",
        "Codex CLI (OpenAI Responses API): a profile file with the provider",
        "OpenCode (OpenAI-compatible): opencode.json",
        "Aider (OpenAI-compatible): .aider.conf.yml and a model metadata file",
        "Continue (VS Code, JetBrains): config.yaml with a chat and an autocomplete model",
        "Cline, Roo Code, Kilo Code (VS Code extensions): the three fields to fill in",
        "pi coding agent (OpenAI-compatible): models.json in ~/.pi/agent, our fllm provider",
        "Hermes Agent (OpenAI-compatible): a named fllm provider in ~/.hermes/config.yaml",
        "OpenClaw (OpenAI-compatible): models.providers.fllm in ~/.openclaw/openclaw.json",
        "oh-my-pi (omp, OpenAI-compatible): an fllm provider in ~/.omp/agent/models.yml",
        "OpenAI Python/JS SDK and anything that reads OPENAI_BASE_URL",
        "Anthropic Python/JS SDK and anything that reads ANTHROPIC_BASE_URL",
        "Tasks run only while the app is running; a run missed while it was closed is not made up.",
        "Claude Code sends the tool list and instructions of a full coding session (about 12,000 tokens, more with MCP servers or long CLAUDE.md files), so start the server with --ctx 32768 or more.",
        "Requests for any claude-* model name that the server does not serve are answered by the loaded model.",
        "A key in the file is stored in clear text; the environment lines keep it out of the file.",
        "Other OpenAI-compatible service",
        "Ollama server",
        "LM Studio server",
        "vLLM server",
        "llama.cpp server",
        "Ollama Cloud",
        "Google Gemini",
        "x86: FP16 means F16C conversion; BF16 and AMX are not probed",
    ] {
        used.insert(k.to_string());
    }
    // code-ish literals and sentence fragments that only continue a template (leading space/dot)
    // are not catalogue keys; the JS scan applies the same CODEISH list.
    // A fragment that comes from a page test file's own source text
    // (it quotes the page's template literal) is dropped the same way:
    // it contains no catalogue key, it names the page's syntax.
    used.retain(|k| {
        let codeish = ["${NAME}", ".gguf", ".jsonl", ".safetensors", "/metrics", ".fllm/memory.md", "0 selected", "0/8 busy", "A", "CPU", "Down", "Enter", "F32", "audio/wav", "no concatenation left inside the template: ", "${tr("];
        !codeish.contains(&k.as_str())
    });
    let have: BTreeSet<&String> = english().keys().collect();
    let unused: Vec<&String> = have.iter().copied().filter(|k| !used.contains(*k)).collect();
    let missing: Vec<&String> = used.iter().filter(|k| !have.iter().any(|h| *h == *k)).collect();
    assert!(unused.is_empty(), "unused catalogue keys: {:?}", unused.iter().take(5).collect::<Vec<_>>());
    assert!(missing.is_empty(), "used keys missing from catalogue: {:?}", missing.iter().take(5).collect::<Vec<_>>());
}

#[test]
fn system_language_order_env_before_system_list() {
    use fllm_app::i18n::system_language_from;
    let sys = |tags: &[&str]| tags.iter().map(|t| t.to_string()).collect::<Vec<String>>();
    // FLLM_UI_LANG wins over everything, even an unknown system list.
    assert_eq!(system_language_from(Some("de"), &sys(&["fr"])), "de");
    // The POSIX category chain next (in order), each value split on ':'.
    assert_eq!(system_language_from(None, &sys(&["fr"])), "fr");
    // A system list is walked in preference order; unknown tags are skipped.
    assert_eq!(system_language_from(Some("xx"), &sys(&["it", "ja-JP"])), "ja");
    assert_eq!(system_language_from(None, &sys(&["zh-TW"])), "zh");
    assert_eq!(system_language_from(None, &[]), "en");
    assert_eq!(system_language_from(None, &sys(&["pt-PT"])), "pt");
}

#[test]
fn model_prompt_is_byte_identical_in_every_interface_language() {
    // prompts::build is the native mirror of the Studio's spBuild: the model prompt, family
    // notes and tool texts must not change with the interface language.
    let now = chrono::DateTime::from_timestamp(1_792_512_300, 0).unwrap().fixed_offset();
    let facts = |size| fllm_app::prompts::Facts {
        size,
        family: fllm_app::prompts::Family::Qwen,
        now,
        locale: "en-US".to_string(),
        local: true,
        model_name: "Qwen3.5 9B".to_string(),
        thinking: true,
        tools: fllm_app::prompts::Tools { web: true, memory: true, chats: true },
    };
    let _ = fllm_app::prompts::build(&facts(fllm_app::prompts::Size::Full));
    fllm_app::i18n::set_language_here("en");
    let en: Vec<String> = [fllm_app::prompts::Size::Full, fllm_app::prompts::Size::Compact, fllm_app::prompts::Size::Tiny]
        .iter().map(|s| fllm_app::prompts::build(&facts(*s))).collect();
    for lang in ["de", "fr", "es", "pt", "ru", "zh", "ja", "ko", "he"] {
        fllm_app::i18n::set_language_here(lang);
        let got: Vec<String> = [fllm_app::prompts::Size::Full, fllm_app::prompts::Size::Compact, fllm_app::prompts::Size::Tiny]
            .iter().map(|s| fllm_app::prompts::build(&facts(*s))).collect();
        assert_eq!(got, en, "native prompt differs in {lang}");
    }
    fllm_app::i18n::set_language_here("en");
    // The prompt builders reach for no catalogue: the source gate mirrors the web one.
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/prompts.rs")).unwrap();
    assert!(!src.contains("i18n::tr"), "prompts.rs must not call the lookup");
    // Tool definitions (names, descriptions, schemas) are model text too.
    let flags = fllm_app::tools::Flags { web: true, memory: true, chats: true, skills: true, schedule: true };
    fllm_app::i18n::set_language_here("en");
    let en_defs = fllm_app::tools::defs(flags, false).to_string();
    let en_defs_small = fllm_app::tools::defs(flags, true).to_string();
    for lang in ["de", "fr", "es", "pt", "ru", "zh", "ja", "ko", "he"] {
        fllm_app::i18n::set_language_here(lang);
        assert_eq!(fllm_app::tools::defs(flags, false).to_string(), en_defs, "tool schemas differ in {lang}");
        assert_eq!(fllm_app::tools::defs(flags, true).to_string(), en_defs_small, "compact tool schemas differ in {lang}");
    }
    fllm_app::i18n::set_language_here("en");
    // The model-text builders of tools.rs (defs, skill/schedule definitions and the answers
    // the model gets) reach for no catalogue; the card labels and details are interface
    // text and go through english()/the drawn card, so they are not part of this gate.
    let tsrc = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/tools.rs")).unwrap();
    for gate in ["pub fn defs(", "pub fn skill_def(", "pub fn schedule_def(", "pub fn skill_check(", "pub fn schedule_check(", "async fn run_skill"] {
        let at = tsrc.find(gate).unwrap_or_else(|| panic!("{gate} not found in tools.rs"));
        let body = &tsrc[at..];
        let end = body.find("\n///").unwrap_or(body.len().min(6000));
        assert!(!body[..end].contains("i18n::tr"), "tools.rs {gate} must not call the lookup");
    }
}
