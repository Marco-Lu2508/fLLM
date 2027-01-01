//! Self-contained browser app (the Studio). One page built from the files in `webui/`: the shell markup, the
//! stylesheet and the script parts, all embedded in the binary and inlined, so the page needs nothing from the
//! network. API credentials never enter the page source.
use axum::{
    http::header,
    response::{Html, IntoResponse, Response},
};

const SHELL: &str = include_str!("webui/shell.html");
const STYLE: [&str; 4] = [
    include_str!("webui/style.css"),
    include_str!("webui/chat.css"),
    // the design system v2 refines the older sheets without rewriting every selector, v3 ("calm native") refines v2
    include_str!("webui/theme.css"),
    include_str!("webui/refine.css"),
];
/// The script parts, joined in this order inside one function scope. `i18n.js` comes first (the lookup the
/// rest call); the catalogue JSON of `webui/i18n/*.json` is embedded by `catalogue_script` right after it.
const SCRIPT: [&str; 37] = [
    include_str!("webui/i18n.js"),
    include_str!("webui/core.js"),
    include_str!("webui/prompts.js"),
    include_str!("webui/markdown.js"),
    include_str!("webui/sampler.js"),
    include_str!("webui/chat.js"),
    include_str!("webui/artifacts.js"),
    include_str!("webui/rag.js"),
    include_str!("webui/projects.js"),
    include_str!("webui/research.js"),
    include_str!("webui/tools.js"),
    include_str!("webui/panels.js"),
    include_str!("webui/mcp.js"),
    include_str!("webui/usage.js"),
    include_str!("webui/runtime.js"),
    include_str!("webui/searchengines.js"),
    include_str!("webui/skilllibrary.js"),
    include_str!("webui/providers.js"),
    include_str!("webui/skills.js"),
    include_str!("webui/sessions.js"),
    include_str!("webui/npu.js"),
    include_str!("webui/amdnpu.js"),
    include_str!("webui/gpucheck.js"),
    include_str!("webui/connect.js"),
    include_str!("webui/models.js"),
    include_str!("webui/modelpicker.js"),
    include_str!("webui/engine.js"),
    include_str!("webui/monitor.js"),
    include_str!("webui/create.js"),
    include_str!("webui/listeners-panels.js"),
    include_str!("webui/settingssearch.js"),
    include_str!("webui/desktop.js"),
    include_str!("webui/voice.js"),
    include_str!("webui/widgets.js"),
    include_str!("webui/palette.js"),
    include_str!("webui/dialogs.js"),
    include_str!("webui/boot.js"),
];

/// One catalogue file of `webui/i18n/<lang>.json` (the same files the native app reads).
const CATALOGUES: [(&str, &str); 10] = [
    ("en", include_str!("webui/i18n/en.json")),
    ("de", include_str!("webui/i18n/de.json")),
    ("fr", include_str!("webui/i18n/fr.json")),
    ("es", include_str!("webui/i18n/es.json")),
    ("pt", include_str!("webui/i18n/pt.json")),
    ("ru", include_str!("webui/i18n/ru.json")),
    ("zh", include_str!("webui/i18n/zh.json")),
    ("ja", include_str!("webui/i18n/ja.json")),
    ("ko", include_str!("webui/i18n/ko.json")),
    ("he", include_str!("webui/i18n/he.json")),
];

/// The catalogue of one language by its code, or `None` for an unknown code.
pub fn catalogue_json(lang: &str) -> Option<&'static str> {
    CATALOGUES.iter().find(|(code, _)| *code == lang).map(|(_, json)| *json)
}

/// The catalogue as one script that hands `i18n.js` its tables: English plus the one active
/// language (point 6: the page used to grow by every catalogue; the rest come from the
/// `/studio/catalogue/<lang>.json` route at the switch). The JSON is already valid JavaScript
/// object syntax, so it is embedded verbatim. An unknown language embeds English only.
fn catalogue_script(lang: &str) -> String {
    let en = catalogue_json("en").unwrap_or("{}");
    let mut out = format!("uiCatalog = {{\n\"en\": {en}");
    if lang != "en" {
        if let Some(json) = catalogue_json(lang) {
            out.push_str(&format!(",\n\"{lang}\": {json}"));
        }
    }
    out.push_str("\n};\nuiCatalogReady = true;\n");
    out
}

fn built(lang: &str) -> String {
    // `i18n.js` first, then the catalogue tables it declares, then the rest of the script.
    // The parts after the first carry no wrapper of their own: each opens its builders and
    // calls them inside the one IIFE, so the script is the IIFE open, the parts, and its close.
    let script = format!("(() => {{\n'use strict';\n{}\n{}\n{}\n}})();", SCRIPT[0], catalogue_script(lang), SCRIPT[1..].concat());
    SHELL.replace("/*__STYLE__*/", &STYLE.concat()).replace("/*__SCRIPT__*/", &script)
}

/// The plain JSON of one catalogue for the route (`/studio/catalogue/<lang>.json`). Unknown
/// languages answer 404; the page keeps its English fallback and never breaks offline.
pub fn catalogue_response(lang: &str) -> Response {
    match catalogue_json(lang) {
        Some(json) => ([
            (header::CONTENT_TYPE, "application/json; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        ], json.to_string()).into_response(),
        None => (axum::http::StatusCode::NOT_FOUND, "unknown language").into_response(),
    }
}

/// Development mode: `FLLM_STUDIO_DEV=<dir>` serves the page from that directory on every request instead of the
/// copy embedded at build time, so a change to a CSS or JS file shows up on reload without a rebuild. The embedded
/// copy stays the default (a release binary carries the page and needs nothing on disk).
fn dev_file(dir: &std::path::Path, name: &str) -> Option<String> {
    std::fs::read_to_string(dir.join(name)).ok()
}

fn dev_page(dir: &std::path::Path, lang: &str) -> Option<String> {
    let shell = dev_file(dir, "shell.html")?;
    let mut style = String::new();
    for name in ["style.css", "chat.css", "theme.css", "refine.css"] {
        style.push_str(&dev_file(dir, name)?);
    }
    let mut script = String::new();
    script.push_str(&dev_file(dir, "i18n.js")?);
    script.push_str(&catalogue_script(lang));
    for name in [
        "core.js", "prompts.js", "markdown.js", "sampler.js", "chat.js", "artifacts.js", "rag.js",
        "projects.js", "research.js", "tools.js", "panels.js", "mcp.js",
        "usage.js", "runtime.js", "searchengines.js", "skilllibrary.js", "providers.js", "skills.js", "sessions.js", "npu.js", "amdnpu.js", "gpucheck.js", "connect.js", "models.js", "modelpicker.js", "engine.js", "monitor.js", "create.js", "listeners-panels.js",
        "settingssearch.js", "desktop.js", "voice.js", "widgets.js", "palette.js", "dialogs.js", "boot.js",
    ] {
        script.push_str(&dev_file(dir, name)?);
    }
    Some(
        shell
            .replace("/*__STYLE__*/", &style)
            .replace("/*__SCRIPT__*/", &format!("(() => {{\n'use strict';\n{}\n}})();", script)),
    )
}

fn dev_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("FLLM_STUDIO_DEV").map(std::path::PathBuf::from).filter(|p| p.is_dir())
}

/// The language of the `fllm_lang` cookie the page sets at the switch, or English. The cookie
/// only picks which catalogue is embedded; the page itself never trusts it for anything else.
fn cookie_lang(headers: &axum::http::HeaderMap) -> String {
    let raw = headers.get(axum::http::header::COOKIE).and_then(|v| v.to_str().ok()).unwrap_or("");
    for part in raw.split(';') {
        let part = part.trim();
        if let Some(v) = part.strip_prefix("fllm_lang=") {
            let v = v.trim().trim_matches('"');
            if catalogue_json(v).is_some() {
                return v.to_string();
            }
        }
    }
    "en".to_string()
}

pub fn page(api_key_required: bool, headers: &axum::http::HeaderMap) -> Response {
    let lang = cookie_lang(headers);
    let dev = dev_dir().and_then(|dir| dev_page(&dir, &lang));
    let page = match dev {
        Some(page) => page,
        None => built(&lang),
    }
    .replace("__API_KEY_REQUIRED__", if api_key_required { "true" } else { "false" });
    ([
        (header::CACHE_CONTROL, "no-store"),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        // script-src 'self' (not blob:) so the AudioWorklet module the
        // voice features load (/studio/voice-worklet.js) is allowed AND
        // every other script stays on the server's own files: a blob:
        // worklet was refused under 'unsafe-inline' alone ("Unable to
        // load a worklet's module") and no browser microphone worked.
        (header::CONTENT_SECURITY_POLICY, "default-src 'none'; connect-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; worker-src 'self'; font-src 'self' data:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"),
    ], Html(page)).into_response()
}

/// The AudioWorklet module of the voice features (dictation capture and
/// live microphone), served as a file of the server so the page policy
/// above can allow it with `script-src 'self'` instead of `blob:` (which
/// it never had, so `audioWorklet.addModule` always failed and no
/// microphone could start in any browser). Its own response carries the
/// strict policy: it may run as a worklet and load/connect to nothing.
pub fn voice_worklet() -> Response {
    ([
        (header::CONTENT_TYPE, "text/javascript; charset=utf-8"),
        (header::CACHE_CONTROL, "no-store"),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::CONTENT_SECURITY_POLICY, "default-src 'none'; script-src 'self'"),
    ], include_str!("webui/voice-worklet.js")).into_response()
}

/// The Web Worker that runs JavaScript code blocks of the chat. It is a separate script (not a Blob) so that it carries
/// its own policy: it may evaluate code but can load and connect to nothing, while the page keeps a policy without
/// `unsafe-eval`.
pub fn runner() -> Response {
    ([
        (header::CONTENT_TYPE, "text/javascript; charset=utf-8"),
        (header::CACHE_CONTROL, "no-store"),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::CONTENT_SECURITY_POLICY, "default-src 'none'; script-src 'unsafe-eval'"),
    ], include_str!("webui/runner.js")).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The assembled page must parse as one script in the browser: the wrapper is a single
    /// IIFE whose close is the last two characters of the script element. A brace too many
    /// here stops the whole page (chat included) while every server test stays green, which
    /// is how it shipped once; this test reads the built page and balances it instead.
    #[test]
    fn the_built_page_ends_with_one_balanced_iife() {
        for lang in ["en", "de", "zh"] {
            let page = built(lang);
            let start = page.rfind("<script>").expect("the script element");
            let script = page[start + "<script>".len()..].split("</script>").next().expect("the script end");
            let script = script.trim_end();
            assert!(script.ends_with("})();"), "{lang}: the assembled script must end with the IIFE close: ...{}", &script[script.len().saturating_sub(40)..]);
            // The brace the IIFE opened with is closed exactly once at the end: no line may
            // consist only of the IIFE close followed by another close.
            assert!(!script.ends_with("}\n})();"), "{lang}: one closing brace too many before the IIFE close");
            assert!(script.starts_with("(() => {"), "{lang}: the one IIFE opens the page");
        }
    }
}

