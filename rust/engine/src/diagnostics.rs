//! Diagnostics bundle for bug reports: one text file with versions, devices, configuration,
//! `doctor` output and the last log lines, with every secret removed.
//!
//! Configuration is collected as named allow-listed fields (a value that is a secret is
//! never read into the bundle at all, only the fact that it is set), instead of dumping
//! everything and cleaning it afterwards. Text redaction is used only for log lines and
//! doctor output, where a secret can stand in free text: known secrets, home folders, URL
//! passwords, `--api-key`/`--telemetry-key` arguments, `Authorization`/`Cookie` headers,
//! assignments under secret names (including quoted values), `?key=` URL parameters and
//! prompt-shaped JSON fields (including a value cut off at the end of a line). A field name
//! is judged by exact name and suffix, never by "contains", so `max_tokens`,
//! `prompt_tokens` and `tokenizer` survive while `api_token` and `hf_token` do not.
//! The bundle is shown to the user before it is saved (the desktop app previews it, the CLI
//! prints the file it wrote).
use std::path::PathBuf;
use std::time::Duration;

/// The bundle file name: `fllm-diagnostics-YYYYMMDD-HHMMSS.txt` (UTC).
pub fn bundle_filename(now_unix_s: i64) -> String {
    let (y, mo, d, h, mi, s) = civil_from_unix(now_unix_s.max(0) as u64);
    format!("fllm-diagnostics-{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}.txt")
}

fn civil_from_unix(t: u64) -> (u64, u64, u64, u64, u64, u64) {
    let days = t / 86_400;
    let secs = t % 86_400;
    let (h, mi, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    // Civil-from-days (Howard Hinnant's algorithm), proleptic Gregorian.
    let z = days as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as u64, m, d, h, mi, s)
}

/// Home folder names to strip: `$HOME`, the Studio/profile folders derived from it, and the
/// username path forms (`/home/<name>`, `/Users/<name>`, `C:\Users\<name>`).
pub fn home_prefixes() -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(home) = std::env::var_os("HOME").map(std::path::PathBuf::from).or_else(|| std::env::var_os("USERPROFILE").map(std::path::PathBuf::from)) {
        let text = home.to_string_lossy().replace('\\', "/");
        if !text.is_empty() && text != "/" {
            out.push(text);
        }
    }
    // The Studio folder (which sits under the home folder on every platform) covers the
    // `~/.local/share/fllm`-shaped paths even when HOME is unset in a container.
    let studio = crate::agent_cli::studio_folder().to_string_lossy().replace('\\', "/");
    if !studio.is_empty() {
        out.push(studio);
    }
    out.sort_by_key(|s| std::cmp::Reverse(s.len()));
    out.dedup();
    out
}

/// Replace every occurrence of each known secret (and the home prefixes) in `text`.
fn scrub_known(text: &str, secrets: &[String], homes: &[String]) -> String {
    let mut out = text.to_owned();
    for secret in secrets {
        if secret.len() >= 4 {
            out = out.replace(secret.as_str(), "[redacted]");
        }
    }
    for home in homes {
        if home.len() >= 3 {
            out = out.replace(home.as_str(), "~");
            let bs = home.replace('/', "\\");
            out = out.replace(&bs, "~");
        }
    }
    out = scrub_user_paths(&out);
    out
}

fn scrub_user_paths(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes: Vec<char> = text.chars().collect();
    let mut i = 0;
    // A user name counts to the next path separator or whitespace, but a space inside the
    // name (`C:\Users\Anna Schmidt\...`) must not end it early: when the word after the
    // space is followed by a separator, the name continues.
    let name_end = |bytes: &[char], mut end: usize| -> usize {
        loop {
            while end < bytes.len() && bytes[end] != '/' && bytes[end] != '\\' && !bytes[end].is_whitespace() {
                end += 1;
            }
            if end < bytes.len() && bytes[end] == ' ' {
                let mut j = end + 1;
                while j < bytes.len() && bytes[j] != '/' && bytes[j] != '\\' && !bytes[j].is_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && (bytes[j] == '/' || bytes[j] == '\\') && j > end + 1 {
                    end = j;
                    continue;
                }
            }
            return end;
        }
    };
    while i < bytes.len() {
        let rest: String = bytes[i..].iter().take(16).collect();
        let hit = ["/home/", "/Users/"].iter().find(|p| rest.starts_with(**p)).map(|p| p.len());
        let win = rest.len() >= 10 && rest.as_bytes()[1] == b':' && (rest.starts_with("C:\\Users\\") || rest[2..].starts_with("\\Users\\"));
        if let Some(plen) = hit {
            let start = i + plen;
            let end = name_end(&bytes, start);
            if end > start {
                while i < start {
                    out.push(bytes[i]);
                    i += 1;
                }
                out.push('~');
                i = end;
                continue;
            }
        }
        if win {
            let seg: String = bytes[i..].iter().take(32).collect();
            if let Some(pos) = seg.to_lowercase().find("users\\") {
                let start = i + pos + 6;
                let end = name_end(&bytes, start);
                if end > start {
                    while i < start {
                        out.push(bytes[i]);
                        i += 1;
                    }
                    out.push('~');
                    i = end;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

/// Redact `https://user:password@host` and `user:password@host` URL userinfo.
fn scrub_url_passwords(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let chars: Vec<char> = text.chars().collect();
    while i < chars.len() {
        // find "://"
        if i + 2 < chars.len() && chars[i] == ':' && chars[i + 1] == '/' && chars[i + 2] == '/' {
            let auth_start = i + 3;
            let mut auth_end = auth_start;
            while auth_end < chars.len() && !matches!(chars[auth_end], '/' | '?' | '#' | ' ' | '"' | '\'' | '\\' | ')' | ']' | '>') {
                auth_end += 1;
            }
            let authority: String = chars[auth_start..auth_end].iter().collect();
            // The last '@' separates userinfo from host: a password may itself contain '@'.
            if let Some(at) = authority.rfind('@') {
                let userinfo = &authority[..at];
                let replacement = if userinfo.contains(':') { "***:***".to_owned() } else { "***".to_owned() };
                // `out` already holds everything before ':'; add the "://" then the replacement.
                out.push_str("://");
                out.push_str(&replacement);
                out.push_str(&authority[at..]);
                i = auth_end;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}


/// A word that names a secret value itself. Decided by exact names and suffixes, never by
/// "contains": `max_tokens`, `prompt_tokens`, `tokens_per_s` and `tokenizer` name counts and
/// tools, not secrets, and survive; `token`, `api_token`, `hf_token`, `access_token`,
/// `refresh_token`, `auth_token` and anything ending in `_token`/`-token` name a credential.
fn is_secret_word(word: &str) -> bool {
    let w = word.trim_matches(|c: char| matches!(c, '"' | '\'' | '`')).to_ascii_lowercase();
    const EXACT: &[&str] = &[
        "token", "api_key", "apikey", "api-key", "secret", "password", "passwd", "pwd", "authorization", "credential", "credentials", "key",
        "cookie", "set-cookie", "x-api-key", "private_key", "client_secret", "access_key", "auth", "bearer",
    ];
    if EXACT.contains(&w.as_str()) {
        return true;
    }
    // Suffixes that name the secret itself (`..._token`, `...-key`, `telemetry_key`, ...).
    // `*_tokens` (plural count) and `tokenizer` are not credentials.
    w.ends_with("_token") || w.ends_with("-token") || w.ends_with("_key") || w.ends_with("-key") || w.ends_with("_secret") || w.ends_with("-secret") || w.ends_with("_password") || w.ends_with("_passwd")
}

/// Does a word look like a free-standing secret value (`sk-...`, a long high-entropy blob)?
/// A bare hex digest of a model file is not a credential: it is 64 hex chars and is kept,
/// `looks_like_secret` only fires on the `sk-` shapes and on mixed blobs of 24+ characters
/// that are not plain lowercase hex.
fn looks_like_secret(value: &str) -> bool {
    let v = value.trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ';' | ')' | ']' | '}'));
    if v.len() < 12 {
        return false;
    }
    if v.starts_with("sk-") || v.starts_with("sk_") || v.starts_with("fllm-sk-") {
        return true;
    }
    if v.contains("://") || v.starts_with('/') || v.starts_with('~') || v.starts_with('.') {
        return false;
    }
    // A plain hex string (a model digest) is not a secret.
    if v.len() >= 32 && v.chars().all(|c| c.is_ascii_hexdigit()) {
        return false;
    }
    let alnum = v.chars().filter(|c| c.is_ascii_alphanumeric()).count();
    !v.contains(char::is_whitespace) && alnum * 100 / v.len().max(1) >= 85 && v.len() >= 24
}

/// Redact one text blob (a log line, doctor output, a path). Order: known secrets and home
/// folders, URL passwords (the last `@` of the authority decides, so a password containing
/// `@` is still covered), then `--flag VALUE` and `--flag=VALUE` for secret flags, then
/// `name=value` / `name: value` assignments (the value may be quoted, with spaces inside the
/// quotes), then prompt-shaped JSON fields (a value cut off at the end of the line is removed
/// to the end, never kept), then free-standing secret-looking tokens.
pub fn redact(text: &str, secrets: &[String]) -> String {
    let homes = home_prefixes();
    let mut out = scrub_known(text, secrets, &homes);
    out = scrub_url_passwords(&out);
    out = redact_flags(&out);
    out = redact_assignments(&out);
    out = redact_json_secret_fields(&out);
    out = redact_prompt_fields(&out);
    out = redact_bare_secrets(&out);
    out
}

/// JSON fields whose name is a secret word: `"api_key": "value"`, `"hf_token": "value"`,
/// also in the escaped spelling (`\"password\": \"value\"`). The value (string, array,
/// object or bare token) is replaced; a value cut off at the end of the line is removed to
/// the end, never kept. Count fields (`max_tokens`, `prompt_tokens`, ...) are not secret
/// names and keep their numbers.
fn redact_json_secret_fields(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        // Opening quote of a possible field name (plain or escaped).
        let open_len = if chars[i] == '"' {
            1
        } else if chars[i] == '\\' && i + 1 < chars.len() && chars[i + 1] == '"' {
            2
        } else {
            0
        };
        if open_len > 0 {
            // Read the name up to its closing quote.
            let name_start = i + open_len;
            let mut j = name_start;
            let mut name = String::new();
            let mut closed = false;
            while j < chars.len() {
                let c = chars[j];
                if c == '\\' && j + 1 < chars.len() {
                    // Escaped char inside the name: keep the escaped char itself.
                    name.push(chars[j + 1]);
                    j += 2;
                    continue;
                }
                if c == '"' {
                    closed = true;
                    break;
                }
                if c == '\n' || name.len() > 64 {
                    break;
                }
                name.push(c);
                j += 1;
            }
            if closed && is_secret_word(&name) {
                // After the closing quote: optional escape, spaces, ':', spaces.
                let mut k = j + 1;
                if k + 1 < chars.len() && chars[k] == '\\' && chars[k + 1] == '"' {
                    k += 2;
                }
                while k < chars.len() && chars[k] == ' ' {
                    k += 1;
                }
                if k < chars.len() && chars[k] == ':' {
                    k += 1;
                    while k < chars.len() && chars[k] == ' ' {
                        k += 1;
                    }
                    // Emit through the colon, then the redacted value. A string value keeps
                    // its quotes so the line stays readable JSON-shaped text.
                    for c in &chars[i..k] {
                        out.push(*c);
                    }
                    if k < chars.len() {
                        let (end, quoted) = scan_json_value(&chars, k);
                        if quoted {
                            out.push_str("\"[redacted]\"");
                        } else {
                            out.push_str("[redacted]");
                        }
                        i = end;
                        continue;
                    }
                    i = k;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// The end of a JSON value starting at `start`: a string to its closing quote (or the end
/// of the text when cut off), an array/object to its matching close (strings skipped), a
/// bare token to the next separator.
fn scan_json_value(chars: &[char], start: usize) -> (usize, bool) {
    if start < chars.len() && (chars[start] == '"' || (chars[start] == '\\' && start + 1 < chars.len() && chars[start + 1] == '"')) {
        let open_q = if chars[start] == '"' { start + 1 } else { start + 2 };
        let mut k = open_q;
        let mut esc = false;
        while k < chars.len() {
            if esc {
                esc = false;
            } else if chars[k] == '\\' {
                esc = true;
            } else if chars[k] == '"' {
                return (k + 1, true);
            }
            k += 1;
        }
        (chars.len(), true)
    } else if start < chars.len() && (chars[start] == '[' || chars[start] == '{') {
        let mut depth = 0i32;
        let mut in_str = false;
        let mut esc = false;
        let mut k = start;
        while k < chars.len() {
            let c = chars[k];
            if in_str {
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == '"' {
                    in_str = false;
                }
            } else {
                match c {
                    '"' => in_str = true,
                    '[' | '{' => depth += 1,
                    ']' | '}' => {
                        depth -= 1;
                        if depth == 0 {
                            return (k + 1, false);
                        }
                    }
                    _ => {}
                }
            }
            k += 1;
        }
        (chars.len(), false)
    } else {
        let mut k = start;
        while k < chars.len() && !chars[k].is_whitespace() && chars[k] != ',' && chars[k] != '}' && chars[k] != ']' {
            k += 1;
        }
        (k, false)
    }
}

/// Redact a single log line (home folders and secrets; used by the monitor's Log view).
pub fn redact_line(line: &str) -> String {
    redact(line, &[])
}

/// `--api-key VALUE`, `--api-key=VALUE`, `--telemetry-key ...`: the value of a secret flag is
/// the next word (or everything after `=`), whatever it looks like. A short hand-typed key
/// has no shape a heuristic could catch, so the flag decides.
fn redact_flags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '-' && i + 1 < chars.len() && chars[i + 1] == '-' {
            let flag_start = i;
            let mut j = i + 2;
            while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_' || chars[j] == '-') {
                j += 1;
            }
            let flag: String = chars[flag_start..j].iter().collect();
            let name = &flag[2..];
            if is_secret_word(name) || matches!(name, "api-key" | "telemetry-key" | "token") {
                if j < chars.len() && chars[j] == '=' {
                    // --flag=VALUE to the end of the word
                    let mut k = j + 1;
                    while k < chars.len() && !chars[k].is_whitespace() && chars[k] != ',' && chars[k] != ';' {
                        k += 1;
                    }
                    for c in &chars[flag_start..=j] {
                        out.push(*c);
                    }
                    if k > j + 1 {
                        out.push_str("[redacted]");
                    }
                    i = k;
                    continue;
                }
                // --flag VALUE: skip spaces, then the next word (quoted values keep their spaces)
                let mut k = j;
                while k < chars.len() && (chars[k] == ' ' || chars[k] == '\t') {
                    k += 1;
                }
                if k < chars.len() {
                    let (val_end, quoted) = scan_value(&chars, k);
                    for c in &chars[flag_start..k] {
                        out.push(*c);
                    }
                    if quoted {
                        out.push_str("\"[redacted]\"");
                    } else {
                        out.push_str("[redacted]");
                    }
                    i = val_end;
                    continue;
                }
            }
            for c in &chars[flag_start..j] {
                out.push(*c);
            }
            i = j;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// The end of the value starting at `start`: a quoted string runs to its closing quote (or to
/// the end of the text when the line was cut off), an unquoted one to the next whitespace or
/// separator. Returns (end index, was quoted).
fn scan_value(chars: &[char], start: usize) -> (usize, bool) {
    if start < chars.len() && (chars[start] == '"' || chars[start] == '\'') {
        let quote = chars[start];
        let mut k = start + 1;
        let mut esc = false;
        while k < chars.len() {
            if esc {
                esc = false;
            } else if chars[k] == '\\' && quote == '"' {
                esc = true;
            } else if chars[k] == quote {
                return (k + 1, true);
            }
            k += 1;
        }
        (chars.len(), true)
    } else {
        let mut k = start;
        while k < chars.len() && !chars[k].is_whitespace() && chars[k] != ',' && chars[k] != ';' && chars[k] != '"' {
            k += 1;
        }
        (k, false)
    }
}

fn redact_assignments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let word_start = i;
        while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '-') {
            i += 1;
        }
        if i == word_start {
            if i < chars.len() {
                out.push(chars[i]);
                i += 1;
            }
            continue;
        }
        let word: String = chars[word_start..i].iter().collect();
        let mut j = i;
        while j < chars.len() && chars[j] == ' ' {
            j += 1;
        }
        let is_bearer = word.eq_ignore_ascii_case("bearer") || word.eq_ignore_ascii_case("authorization") || word.eq_ignore_ascii_case("basic") || word.eq_ignore_ascii_case("cookie") || word.eq_ignore_ascii_case("set-cookie");
        // `features:` names the build's cargo features, never a credential (the word itself
        // ends in `_secret`-like letters only by accident of spelling); keep its value.
        if word.eq_ignore_ascii_case("features") {
            for c in &chars[word_start..i] {
                out.push(*c);
            }
            continue;
        }
        if j < chars.len() && (chars[j] == '=' || chars[j] == ':') && !(chars[j] == ':' && j + 2 < chars.len() && chars[j + 1] == '/' && chars[j + 2] == '/') {
            let mut k = j + 1;
            while k < chars.len() && chars[k] == ' ' {
                k += 1;
            }
            // A value of `(set)`/`(unset)` is the bundle's own allow-list marker, shown by
            // the config section for secret fields: never a secret, keep it exactly.
            if chars[k..].iter().take(9).collect::<String>() == "(unset)"
                || chars[k..].iter().take(5).collect::<String>() == "(set)"
            {
                for c in &chars[word_start..i] {
                    out.push(*c);
                }
                i = j;
                continue;
            }
            let val_start = k;
            let (mut val_end, quoted) = scan_value(&chars, k);
            if !quoted {
                // `Authorization: Bearer <token>` and `Authorization: Basic <token>` are two words.
                let peek: String = chars[val_start..val_end].iter().collect();
                if peek.eq_ignore_ascii_case("bearer") || peek.eq_ignore_ascii_case("basic") {
                    let mut e = val_end;
                    while e < chars.len() && chars[e] == ' ' {
                        e += 1;
                    }
                    let (e2, _) = scan_value(&chars, e);
                    if e2 > e {
                        val_end = e2;
                    }
                }
            }
            let value: String = chars[val_start..val_end].iter().collect();
            if (is_secret_word(&word) || is_bearer) && !value.is_empty() {
                for c in &chars[word_start..j] {
                    out.push(*c);
                }
                out.push(chars[j]);
                out.push_str("[redacted]");
                i = val_end;
                continue;
            }
        }
        if is_bearer {
            // `Bearer <token>` / `Basic <token>` standing alone.
            let mut k = i;
            while k < chars.len() && chars[k] == ' ' {
                k += 1;
            }
            if k < chars.len() {
                let (e, _) = scan_value(&chars, k);
                let value: String = chars[k..e].iter().collect();
                if !value.is_empty() && value.len() >= 4 {
                    for c in &chars[word_start..k] {
                        out.push(*c);
                    }
                    out.push_str("[redacted]");
                    i = e;
                    continue;
                }
            }
        }
        for c in &chars[word_start..i] {
            out.push(*c);
        }
    }
    out
}

/// JSON prompt fields: `"prompt": "..."`, `"content": "..."`, `"messages": [...]`,
/// `"instructions": "..."`. The value is replaced by its length so a log of a request body
/// never carries the text. Field names may be escaped (`\"prompt\"`) and a value whose line
/// was cut off before the closing quote is removed to the end of the text.
fn redact_prompt_fields(text: &str) -> String {
    let mut out = text.to_owned();
    for field in ["messages", "prompt", "content", "input", "text", "instructions", "system"] {
        out = redact_json_string_field(&out, field);
    }
    out
}

fn redact_json_string_field(text: &str, field: &str) -> String {
    // Both the plain and the escaped spelling of the field name: `"prompt"` and `\"prompt\"`.
    let needles = [format!("\"{field}\""), format!("\\\"{field}\\\"")];
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    loop {
        let mut best: Option<(usize, usize)> = None;
        for needle in &needles {
            if let Some(pos) = rest.find(needle.as_str()) {
                if best.is_none_or(|(p, _)| pos < p) {
                    best = Some((pos, needle.len()));
                }
            }
        }
        let Some((pos, needle_len)) = best else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..pos + needle_len]);
        rest = &rest[pos + needle_len..];
        let trimmed = rest.trim_start();
        let skipped_ws = rest.len() - trimmed.len();
        // Escaped form: the colon may itself be escaped (`\"prompt\": \"...\"` inside a string).
        let after_colon = trimmed.strip_prefix("\\\":").or_else(|| trimmed.strip_prefix(':'));
        let Some(after_colon) = after_colon else {
            out.push_str(&rest[..skipped_ws.min(rest.len())]);
            continue;
        };
        out.push_str(&rest[..skipped_ws]);
        out.push(':');
        rest = after_colon;
        let trimmed2 = rest.trim_start();
        let skipped2 = rest.len() - trimmed2.len();
        out.push_str(&rest[..skipped2]);
        rest = trimmed2;
        // A value may open with an escaped quote too.
        let value_start = if rest.starts_with("\\\"") { Some(2) } else if rest.starts_with('"') { Some(1) } else { None };
        if let Some(open_len) = value_start {
            let body = &rest[open_len..];
            let mut esc = false;
            let mut end: Option<usize> = None;
            for (idx, c) in body.char_indices() {
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == '"' {
                    end = Some(idx);
                    break;
                }
            }
            match end {
                Some(idx) => {
                    let value = &body[..idx];
                    out.push_str(&format!("\"[{} chars]\"", value.chars().count()));
                    rest = &body[idx + 1..];
                    continue;
                }
                None => {
                    // Cut off before the closing quote: the rest of the line is the prompt.
                    out.push_str("\"[redacted: truncated]\"");
                    break;
                }
            }
        } else if rest.starts_with('[') {
            let mut depth = 0i32;
            let mut in_str = false;
            let mut esc = false;
            let mut end = None;
            for (idx, c) in rest.char_indices() {
                if in_str {
                    if esc {
                        esc = false;
                    } else if c == '\\' {
                        esc = true;
                    } else if c == '"' {
                        in_str = false;
                    }
                    continue;
                }
                match c {
                    '"' => in_str = true,
                    '[' => depth += 1,
                    ']' => {
                        depth -= 1;
                        if depth == 0 {
                            end = Some(idx + c.len_utf8());
                            break;
                        }
                    }
                    _ => {}
                }
            }
            match end {
                Some(idx) => {
                    out.push_str(&format!("[{} chars]", rest[..idx].chars().count()));
                    rest = &rest[idx..];
                    continue;
                }
                None => {
                    out.push_str("[redacted: truncated]");
                    break;
                }
            }
        } else {
            continue;
        }
    }
    out
}

fn redact_bare_secrets(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for piece in text.split_inclusive(char::is_whitespace) {
        let ws_len = piece.len() - piece.trim_end().len();
        let (word, ws) = piece.split_at(piece.len() - ws_len);
        if looks_like_secret(word) {
            out.push_str("[redacted]");
        } else {
            out.push_str(word);
        }
        out.push_str(ws);
    }
    out
}

// --------------------------------------------------------------------------------------------------
// The bundle itself
// --------------------------------------------------------------------------------------------------

/// One allow-listed configuration field: a name and a value that is safe to show, or
/// `None` when the setting is a secret (only "set"/"unset" is shown, never the value).
#[derive(Debug, Clone)]
pub struct ConfigField {
    pub name: String,
    pub value: Option<String>,
    /// True when the value is a credential: shown as `(set)`/`(unset)` only.
    pub secret: bool,
}
impl ConfigField {
    pub fn plain(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self { name: name.into(), value: Some(value.into()), secret: false }
    }
    /// A secret field whose value is never carried: `set` records only whether it was set.
    pub fn secret(name: impl Into<String>, set: bool) -> Self {
        Self { name: name.into(), value: Some(if set { "(set)".into() } else { "(unset)".into() }), secret: true }
    }
}

/// Inputs the caller collects (so the pure builder stays testable).
#[derive(Debug, Default)]
pub struct BundleInput {
    /// Lines of `fllm-rs doctor` (already rendered checks, one per line).
    pub doctor_lines: Vec<String>,
    /// Last log lines.
    pub log_lines: Vec<String>,
    /// Allow-listed configuration fields, in display order.
    pub config_fields: Vec<ConfigField>,
    /// Extra sections (title, body) appended after the standard ones.
    pub extra: Vec<(String, String)>,
    /// Known secrets never to emit (the server's keys, tokens from the environment).
    pub secrets: Vec<String>,
}

/// The environment variables the bundle names, and whether each is a secret. Only these
/// names are read; a variable not listed here never enters the bundle.
pub const ENV_FIELDS: &[(&str, bool)] = &[
    ("FLLM_API_KEY", true),
    ("FLLM_TELEMETRY_KEY", true),
    ("FLLM_CONFIG", false),
    ("FLLM_NVML_PATH", false),
    ("FLLM_SYSFS_ROOT", false),
    ("FLLM_OTEL_ENDPOINT", false),
    ("HF_TOKEN", true),
    ("RUST_LOG", false),
];

/// The allow-listed environment fields of this process: names, and values only for the
/// non-secret ones (a secret's value is never read into the bundle).
pub fn env_config_fields() -> Vec<ConfigField> {
    ENV_FIELDS
        .iter()
        .map(|(name, secret)| {
            if *secret {
                ConfigField::secret(*name, std::env::var_os(name).is_some_and(|v| !v.is_empty()))
            } else {
                match std::env::var(name) {
                    Ok(v) if !v.trim().is_empty() => ConfigField::plain(*name, v),
                    _ => ConfigField::plain(*name, "(unset)"),
                }
            }
        })
        .collect()
}

/// Allow-listed fields picked out of a server `/admin/config` answer: only the named,
/// non-secret fields are copied (model, context, sequences); everything else, secrets
/// included, is dropped rather than cleaned.
pub fn admin_config_fields(admin: &serde_json::Value) -> Vec<ConfigField> {
    let mut out = Vec::new();
    for (key, label) in [("model", "model"), ("max_context", "max_context"), ("max_sequences", "max_sequences"), ("ready", "ready")] {
        if let Some(v) = admin.get(key) {
            let text = match v {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Bool(b) => b.to_string(),
                serde_json::Value::Number(n) => n.to_string(),
                _ => continue,
            };
            out.push(ConfigField::plain(format!("server {label}"), text));
        }
    }
    out
}

/// Build the bundle text. Every section passes through [`redact`]; the result is what the user
/// previews before saving.
pub fn build_bundle(input: &BundleInput) -> String {
    let mut out = String::new();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
    out.push_str(&format!("fLLM diagnostics bundle\nschema 1\ncreated (unix): {now}\n\n"));
    // The versions line is built here, not swept: its `features:` list is the build's own
    // feature names, never a credential, so it is not redacted as text.
    out.push_str(&format!("== versions ==\n{}\n\n", crate::version::long_version()));
    out.push_str(&format!("os: {}  arch: {}\n", std::env::consts::OS, std::env::consts::ARCH));
    out.push_str(&format!("backends compiled in: {}\n\n", crate::devices::compiled_backends().join(", ")));
    out.push_str("== devices ==\n");
    for entry in crate::devices::inventory() {
        out.push_str(&format!(
            "{} {} ({}) free {} of {}\n",
            entry.spec,
            entry.info.name,
            entry.backend,
            entry.info.free_memory_bytes,
            entry.info.total_memory_bytes
        ));
    }
    out.push_str(&format!("host free memory: {} bytes\n", crate::devices::host_free_memory_bytes()));
    out.push_str(&format!("host total memory: {} bytes\n\n", crate::devices::host_total_memory_bytes()));
    out.push_str("== configuration ==\n");
    out.push_str("environment variables (allow-listed; secret values are never read in):\n");
    for field in &input.config_fields {
        // A plain value can still hold a home folder or a URL password (`FLLM_OTEL_ENDPOINT`).
        let shown = field.value.as_deref().map_or_else(|| "(unset)".to_owned(), |v| if field.secret { v.to_owned() } else { redact(v, &input.secrets) });
        out.push_str(&format!("{}={}\n", field.name, shown));
    }
    out.push('\n');
    out.push_str("== doctor ==\n");
    push_redacted(&mut out, &input.doctor_lines, &input.secrets);
    out.push('\n');
    out.push_str("== last log lines ==\n");
    push_redacted(&mut out, &input.log_lines, &input.secrets);
    for (title, body) in &input.extra {
        out.push_str(&format!("\n== {} ==\n", redact(title, &input.secrets)));
        push_redacted(&mut out, body.lines(), &input.secrets);
    }
    out
}

/// Every line is redacted on its own: a prompt or a quote that was cut off in one line removes the rest of that line, not the lines after it.
fn push_redacted<S: AsRef<str>>(out: &mut String, lines: impl IntoIterator<Item = S>, secrets: &[String]) {
    for line in lines {
        out.push_str(&redact(line.as_ref(), secrets));
        out.push('\n');
    }
}

/// The default `doctor` lines (local checks only; no server needed), as `doctor` prints them.
pub fn doctor_lines(folder: &std::path::Path) -> Vec<String> {
    let studio = crate::agent_cli::studio_folder();
    crate::agent_ops::local_checks(&studio, folder).iter().map(|c| format!("[{:<4}] {}", c.level, c.text)).collect()
}

/// The file a bundle goes to: `--out PATH` or the downloads folder (falling back to the home
/// folder, then the current folder).
pub fn default_bundle_path() -> PathBuf {
    let dir = download_dir().unwrap_or_else(|| std::path::PathBuf::from("."));
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
    dir.join(bundle_filename(now))
}

fn download_dir() -> Option<PathBuf> {
    if let Ok(x) = std::env::var("XDG_DOWNLOAD_DIR") {
        if !x.trim().is_empty() {
            return Some(PathBuf::from(x));
        }
    }
    // Same rule the desktop app uses for its exports (dirs::download_dir, with home fallback).
    #[cfg(unix)]
    {
        if let Ok(home) = std::env::var("HOME") {
            let candidate = PathBuf::from(&home).join("Downloads");
            if candidate.is_dir() {
                return Some(candidate);
            }
            return Some(candidate);
        }
    }
    #[cfg(windows)]
    {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            return Some(PathBuf::from(profile).join("Downloads"));
        }
    }
    None
}

/// `fllm-rs doctor --bundle [--out PATH] [--url URL] [--api-key KEY] [--folder DIR] [--lines N]`
/// (also `fllm-rs doctor --bundle --print` to show instead of writing).
pub fn run_bundle(args: &[String]) -> Result<i32, String> {
    let folder = arg_value(args, "--folder").map(PathBuf::from).map_or_else(std::env::current_dir, Ok).map_err(|e| e.to_string())?;
    let lines: usize = arg_value(args, "--lines").and_then(|v| v.parse().ok()).unwrap_or(200).clamp(1, 2000);
    let url = arg_value(args, "--url").unwrap_or_else(|| "http://127.0.0.1:8000".into());
    let api_key = arg_value(args, "--api-key").or_else(|| std::env::var("FLLM_API_KEY").ok());
    let mut secrets: Vec<String> = Vec::new();
    if let Some(k) = &api_key {
        secrets.push(k.clone());
    }
    secrets.extend(known_env_secrets());

    // Doctor lines: local checks plus, when a server answers, the remote ones (same text the
    // command prints); a dead server is noted, never fatal for the bundle.
    let mut doctor = doctor_lines(&folder);
    if let Ok(http) = crate::agent_cli::HttpBackend::new(&url, api_key.clone().filter(|k| !k.trim().is_empty())) {
        match http.model_info() {
            Ok((id, ctx)) => doctor.push(format!("[ok  ] server reachable, model {id}{}", ctx.map_or(String::new(), |c| format!(", context {c}")))),
            Err(e) => doctor.push(format!("[info] server not reachable ({e}); the bundle still helps")),
        }
    }
    // Logs: from the server when it answers, else the local launch log tail.
    let log_lines = fetch_server_logs(&url, api_key.as_deref(), lines).unwrap_or_else(|| tail_file(&crate::launch::launch_log_path(), lines));
    // Configuration: allow-listed named fields only. Secret values are never read into the
    // bundle: an environment field shows only set/unset, and the server's admin config
    // contributes only its named fields (model, context, sequences, ready).
    let mut config_fields = env_config_fields();
    if let Some(admin) = fetch_admin_config(&url, api_key.as_deref()) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&admin) {
            config_fields.extend(admin_config_fields(&v));
        }
    }

    let input = BundleInput { doctor_lines: doctor, log_lines, config_fields, extra: Vec::new(), secrets };
    let bundle = build_bundle(&input);

    if args.iter().any(|a| a == "--print") {
        // The user sees the content before deciding; --print is the preview.
        print!("{bundle}");
        return Ok(0);
    }
    let path = arg_value(args, "--out").map(PathBuf::from).unwrap_or_else(default_bundle_path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    std::fs::write(&path, &bundle).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    println!("diagnostics bundle written to {} ({} bytes, secrets removed; look at it before attaching it)", path.display(), bundle.len());
    Ok(0)
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn fetch_server_logs(url: &str, api_key: Option<&str>, lines: usize) -> Option<Vec<String>> {
    let client = telemetry_http_client()?;
    let mut req = client.get(format!("{}/api/studio/logs?lines={lines}", url.trim_end_matches('/')));
    if let Some(k) = api_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body: serde_json::Value = resp.json().ok()?;
    body["lines"].as_array().map(|a| a.iter().filter_map(serde_json::Value::as_str).map(str::to_owned).collect())
}

fn fetch_admin_config(url: &str, api_key: Option<&str>) -> Option<String> {
    let client = telemetry_http_client()?;
    let mut req = client.get(format!("{}/admin/config", url.trim_end_matches('/')));
    if let Some(k) = api_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let text = resp.text().ok()?;
    // Pretty-print when it parses, raw otherwise (redaction happens in the builder either way).
    match serde_json::from_str::<serde_json::Value>(&text) {
        Ok(v) => serde_json::to_string_pretty(&v).ok(),
        Err(_) => Some(text),
    }
}

/// The bundle the server itself builds for `GET /admin/diagnostics`: versions and devices
/// from this process, the allow-listed configuration of this process (secret values never
/// read in), doctor lines, and the server's own log ring. The desktop app shows and saves
/// exactly this text; there is one builder.
pub fn bundle_from_server(log_lines: Vec<String>, admin: &serde_json::Value) -> String {
    let mut config_fields = env_config_fields();
    config_fields.push(ConfigField::plain("server model", admin.get("model").and_then(serde_json::Value::as_str).unwrap_or("(none)")));
    if let Some(n) = admin.get("max_context").and_then(serde_json::Value::as_u64) {
        config_fields.push(ConfigField::plain("server max_context", n.to_string()));
    }
    if let Some(n) = admin.get("max_sequences").and_then(serde_json::Value::as_u64) {
        config_fields.push(ConfigField::plain("server max_sequences", n.to_string()));
    }
    let folder = std::env::current_dir().unwrap_or_default();
    let input = BundleInput {
        doctor_lines: doctor_lines(&folder),
        log_lines,
        config_fields,
        extra: Vec::new(),
        secrets: known_env_secrets(),
    };
    build_bundle(&input)
}

/// The values of the secret environment fields, for the known-secret pass over log text.
/// Only these names are read; their values never enter the bundle as fields.
pub fn known_env_secrets() -> Vec<String> {
    ENV_FIELDS
        .iter()
        .filter(|(_, secret)| *secret)
        .filter_map(|(name, _)| std::env::var(name).ok())
        .filter(|v| !v.trim().is_empty())
        .collect()
}

fn telemetry_http_client() -> Option<reqwest::blocking::Client> {
    reqwest::blocking::Client::builder().timeout(Duration::from_secs(5)).connect_timeout(Duration::from_secs(3)).build().ok()
}

fn tail_file(path: &std::path::Path, lines: usize) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    let all: Vec<String> = text.lines().map(str::to_owned).collect();
    let skip = all.len().saturating_sub(lines);
    all.into_iter().skip(skip).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET_A: &str = "fllm-sk-SECRETAAAA1111222233334444";
    const SECRET_B: &str = "monitor-secret-BBBB555566667777";
    const PROMPT: &str = "the user prompt body must never appear";

    #[test]
    fn civil_from_unix_is_the_gregorian_calendar() {
        assert_eq!(civil_from_unix(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(civil_from_unix(1_700_000_000), (2023, 11, 14, 22, 13, 20));
        assert_eq!(bundle_filename(1_700_000_000), "fllm-diagnostics-20231114-221320.txt");
    }

    fn json_prompt_line() -> String {
        format!("{{\"prompt\": \"{}\"}}", PROMPT)
    }

    fn poison_input() -> BundleInput {
        BundleInput {
            doctor_lines: vec![format!("[ok  ] server reachable, model tiny (key {SECRET_A})")],
            log_lines: vec![
                format!("request completed api_key={SECRET_A} token={SECRET_A}"),
                format!("Authorization: Bearer {SECRET_A}"),
                format!("x-api-key: {SECRET_A}"),
                format!("--api-key {SECRET_A} --telemetry-key {SECRET_B}"),
                format!("--api-key={SECRET_A}"),
                "connecting to https://user:hunter2pass@127.0.0.1:8000/v1".to_string(),
                "listening on http://127.0.0.1:8000".to_string(),
                "opened /home/alice/models/tiny.gguf and /Users/bob/file.txt".to_string(),
                format!("studio folder {}", crate::agent_cli::studio_folder().display()),
                "C:\\Users\\carol\\models\\tiny.gguf".to_string(),
                format!("{{\"prompt\": \"{PROMPT}\", \"content\": \"{PROMPT}\"}}"),
                format!("answer: {{\"messages\": [{{\"role\": \"user\", \"content\": \"{PROMPT}\"}}]}}"),
                format!("password=hunter2 authorization=Bearer {SECRET_B}"),
                format!("bare secret {SECRET_A} end"),
            ],
            config_fields: vec![
                ConfigField::secret("FLLM_API_KEY", true),
                ConfigField::secret("FLLM_TELEMETRY_KEY", true),
                ConfigField::plain("model", "tiny"),
                ConfigField::plain("server model", "tiny"),
            ],
            extra: vec![("note".into(), format!("extra secret {} and {}", SECRET_B, json_prompt_line()))],
            secrets: vec![SECRET_A.to_owned(), SECRET_B.to_owned()],
        }
    }

    #[test]
    fn the_bundle_contains_no_secret_in_any_place() {
        let bundle = build_bundle(&poison_input());
        for secret in [SECRET_A, SECRET_B, "hunter2pass", "hunter2", PROMPT, "/home/alice", "/Users/bob", "carol"] {
            assert!(!bundle.contains(secret), "bundle leaks {secret:?}:\n{bundle}");
        }
        // home folder paths collapse to ~ and the file still says where things pointed
        assert!(bundle.contains("~/models/tiny.gguf") || bundle.contains("~\\models\\tiny.gguf") || bundle.contains("~/file.txt"), "{bundle}");
        // the url userinfo is gone but the host stays
        assert!(bundle.contains("127.0.0.1:8000"), "{bundle}");
        // structure is intact
        for section in ["== versions ==", "== devices ==", "== configuration ==", "== doctor ==", "== last log lines =="] {
            assert!(bundle.contains(section), "missing {section}:\n{bundle}");
        }
        assert!(bundle.contains("model=tiny"), "{bundle}");
        // secret fields show only set/unset, never a value
        assert!(bundle.contains("FLLM_API_KEY=(set)") || bundle.contains("FLLM_API_KEY=***"), "{bundle}");
    }

    #[test]
    fn redaction_keeps_plain_text_untouched() {
        let clean = "server listening on 127.0.0.1:8000, model tiny.gguf loaded in 1.2 s";
        assert_eq!(redact(clean, &[]), clean);
        assert_eq!(redact_line("temperature 71 C, power 231 W"), "temperature 71 C, power 231 W");
    }

    #[test]
    fn known_secrets_are_removed_even_when_shaped_like_paths() {
        let out = redact(&format!("the key is {SECRET_A} ok"), &[SECRET_A.to_owned()]);
        assert!(!out.contains(SECRET_A));
    }

    /// Every probe form, without any known secret passed in: short hand-typed keys, flags,
    /// headers, cookies, quoted assignments, URL passwords with `@`, query keys, prompts cut
    /// off mid-line, escaped JSON, `instructions`, and a Windows user name with a space.
    #[test]
    fn redaction_without_known_secrets_covers_every_form() {
        let short = "Tr0ub4dor";
        let prompt = "my diagnosis is confidential";
        for (name, line, secret) in [
            ("json api_key", format!("{{\"api_key\": \"{short}\"}}"), short),
            ("json password", format!("{{\"password\":\"{short}\"}}"), short),
            ("json token pretty", format!("  \"hf_token\": \"{short}\" ,"), short),
            ("flag with space", format!("started: fllm-rs serve --api-key {short} --port 1"), short),
            ("flag telemetry", format!("fllm-rs serve --telemetry-key {short}"), short),
            ("flag equals", format!("fllm-rs serve --api-key={short}"), short),
            ("basic auth", format!("Authorization: {} {short}", "Basic"), short),
            ("cookie", format!("cookie{} session={short}; theme=dark", ':'), short),
            ("set-cookie", format!("set-cookie{} {short}", ':'), short),
            ("quoted assignment", format!("password=\"{short}\""), short),
            ("quoted assignment with space", format!("password: '{short} second'"), "second"),
            ("url password with @", format!("http://bob{}{short}@ss@host/v1", ':'), short),
            ("end of a url password with @", format!("http://bob{}{short}@ss@host/v1", ':'), "ss@host"),
            ("url query", format!("GET /v1/models?key={short}&x=1"), short),
            ("prompt cut off", format!("body {{\"prompt\": \"{prompt} and the line was cut he"), prompt),
            ("messages cut off", format!("body {{\"messages\": [{{\"role\": \"user\", \"content\": \"{prompt}"), prompt),
            ("escaped json", format!("body \"{{\\\"prompt\\\": \\\"{prompt}\\\"}}\""), prompt),
            ("content parts", format!("{{\"instructions\": \"{prompt}\"}}"), prompt),
            ("user name with space", "C:\\Users\\Anna Schmidt\\models\\a.gguf".to_owned(), "Schmidt"),
        ] {
            let out = redact(&line, &[]);
            assert!(!out.contains(secret), "LEAK {name}: {line:?} -> {out:?}");
        }
        // Counts and names that merely contain "token" are kept, character for character.
        for line in [
            "max_tokens: 4096",
            "prompt_tokens=512 tokens_per_s=31.5",
            "\"max_context_tokens\": 8192",
            "tokenizer: qwen2",
            "sha256 of the model 1f3a5c7e9b1d3f5a7c9e1b3d5f7a9c1e1f3a5c7e9b1d3f5a7c9e",
            "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M",
            "FLLM_CUDA_NO_SKINNY_SPLIT_VALUE_ON",
        ] {
            let out = redact(line, &[]);
            assert_eq!(out, line, "LOST {line:?} -> {out:?}");
        }
    }

    #[test]
    fn a_line_that_was_cut_off_does_not_remove_the_lines_after_it() {
        let input = BundleInput {
            log_lines: vec!["body {\"prompt\": \"my diagnosis is conf".into(), "GPU 0 out of memory".into(), "password: 'open".into(), "last line".into()],
            ..Default::default()
        };
        let bundle = build_bundle(&input);
        assert!(!bundle.contains("diagnosis") && !bundle.contains("'open"), "{bundle}");
        assert!(bundle.contains("\nGPU 0 out of memory\n") && bundle.contains("\nlast line\n"), "{bundle}");
    }

    #[test]
    fn plain_configuration_values_lose_home_folders_and_url_passwords() {
        let endpoint = format!("https://bob{}Tr0ub4dor@collector.example/v1", ':');
        let input = BundleInput {
            config_fields: vec![ConfigField::plain("FLLM_CONFIG", "/home/alice/fllm.toml"), ConfigField::plain("FLLM_OTEL_ENDPOINT", endpoint), ConfigField::secret("HF_TOKEN", true)],
            ..Default::default()
        };
        let bundle = build_bundle(&input);
        assert!(!bundle.contains("alice") && !bundle.contains("Tr0ub4dor"), "{bundle}");
        assert!(bundle.contains("collector.example") && bundle.contains("HF_TOKEN=(set)"), "{bundle}");
    }

    #[test]
    fn secret_names_are_decided_by_exact_name_and_suffix() {
        for word in ["token", "api_token", "hf_token", "access_token", "refresh_token", "auth_token", "api_key", "telemetry_key", "password", "x-api-key"] {
            assert!(is_secret_word(word), "{word} names a secret");
        }
        for word in ["max_tokens", "prompt_tokens", "tokens_per_s", "tokenizer", "tokens", "max_context_tokens"] {
            assert!(!is_secret_word(word), "{word} names a count or a tool, not a secret");
        }
    }
}
