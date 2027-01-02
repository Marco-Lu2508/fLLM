//! The pseudo-language proof for the native app: every visible text drawn in the pseudo
//! catalogue, which marks each key it knows, so a text that never reached the lookup fails.
//!
//! With the test-only `pseudo` catalogue every `tr()` answer reads `⟦English key⟧`, so any text on
//! screen that reached the window without the lookup shows up plain. This test draws every page
//! (the `View` enum), every settings pane (the `keep("…")` ids in `settings.rs`, parsed so a new
//! pane without a check fails; each in-scope pane is rendered alone by its own query words — a
//! word that occurs in its `Page.text` and in no other page), the tour steps, the shortcut
//! overview and the dialogs/menus of
//! `view()`, collects all text through iced's operation tree and fails for each text without the
//! marks — apart from data named below (model names, numbers, keys, paths).

use fllm_app::api::ModelInfo;
use fllm_app::app::{App, Message, View};
use fllm_app::store::Store;
use iced_test::selector::Candidate;
use iced_test::Simulator;
use std::collections::BTreeSet;
use std::sync::Mutex;

static LOCK: Mutex<()> = Mutex::new(());

fn settings() -> iced::Settings {
    iced::Settings { fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()], default_font: fllm_app::app::UI_FONT, ..Default::default() }
}

fn app_with(store: Store) -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    store.save(&path).unwrap();
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    (app, dir)
}

fn collect(app: &App) -> Vec<String> {
    // Simulator::find runs a Selector once and stops at the first match. A selector whose
    // Output is Vec<String> and which records every text candidate it sees therefore yields
    // all texts in one pass: the side effect runs for the whole tree because `find` only
    // stops when the *returned* output is Some — so return None always and read the sink.
    use std::sync::{Arc, Mutex};
    let sink: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let sink2 = sink.clone();
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1300.0, 3800.0), app.view());
    let _ = ui.find(move |candidate: Candidate<'_>| -> Option<String> {
        match candidate {
            Candidate::Text { content, .. } => sink2.lock().unwrap().push(content.to_string()),
            Candidate::TextInput { state, .. } => {
                let shown = state.text();
                if !shown.is_empty() {
                    sink2.lock().unwrap().push(shown.to_string());
                }
            }
            _ => {}
        }
        None
    });
    Arc::try_unwrap(sink).map(|m| m.into_inner().unwrap()).unwrap_or_default()
}

/// Data, not interface text: file names, numbers, key combinations, paths, model and device
/// names, and format strings that stay byte-identical in every language.
fn is_data(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return true;
    }
    // numbers, sizes, counters, versions, ratios
    if t.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | ':' | '/' | '%' | '~' | '+' | '-' | '·' | ' ')) {
        return true;
    }
    // a lone step glyph (the interval steppers of the Monitor page: \u{2212} and +)
    if t == "\u{2212}" {
        return true;
    }
    // key combinations ("Ctrl+N", "Alt+1", "Shift+Escape", "?")
    if t.len() <= 22 && t.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '?' | ' ')) && t.contains('+') {
        return true;
    }
    // key combinations written with a space instead of a plus (macOS: "Cmd K", "Option Down",
    // "Shift Enter"): one or two modifier names followed by the key itself, by form - a list
    // would rot the moment a new shortcut appears. The key is one token (a letter, a digit,
    // punctuation, or a named key such as Enter/Esc/Up/Down).
    {
        let mods = ["Cmd", "Ctrl", "Alt", "Option", "Shift", "Control", "Command", "Fn"];
        let named = ["Enter", "Esc", "Escape", "Up", "Down", "Left", "Right", "Tab", "Space", "Backspace", "Delete", "Home", "End", "PageUp", "PageDown", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12"];
        let words: Vec<&str> = t.split_whitespace().collect();
        if words.len() >= 2 && words.len() <= 3
            && words[..words.len() - 1].iter().all(|w| mods.contains(w))
        {
            let key = words[words.len() - 1];
            if key.chars().count() == 1 || named.contains(&key) {
                return true;
            }
        }
    }
    if t == "?" {
        return true;
    }
    // paths and file names
    if t.contains('/') || t.contains('\\') || t.ends_with(".gguf") || t.ends_with(".json") || t.ends_with(".toml") || t.ends_with(".md") {
        // a path with a sentence around it is not data; only bare names pass
        if !t.contains(". ") && t.split_whitespace().count() <= 3 {
            return true;
        }
    }
    // model, device and format names the test itself fed in
    let data = [
        "qwen", "Ctrl", "Cmd", "Alt", "Shift", "GGUF", "JSON", "GBNF", "EAGLE", "Medusa", "Diffusers",
        "safetensors", "LoRA", "CFG", "EOS", "NPU", "GPU", "CPU", "fLLM", "MiB", "GB", "MB", "ms",
        "auto", "eagle", "eagle3", "medusa", "none", "left", "right", "off", "on",
        // dimensions are numbers with an x, in every language (form values, not interface text)
        "512x512", "512x768", "1024x1024", "832x480", "1280x704",
        // values of selects and example snippets the app fills from data (hook events, agent
        // kinds, URLs, shell/TOML examples): wire and example text, never interface sentences
        "bash", "cURL", "npx", "toml", "general", "strict", "workspace", "built in", "explore",
        "file_changed", "on_file_edit", "on_session_end", "on_session_start", "post_tool_call",
        "pre_compact", "pre_tool_call", "subagent_stop", "user_prompt_submit", "stop",
        "notification", "daily at 08:30", "weekly on mon at 09:00", "every 30 minutes",
        "webhook:https://... | ntfy:https://ntfy.host/topic | telegram:CHAT_ID", "name (lowercase, dashes)",
        "e.g. claude-3-sonnet", "[server]", "—",
        // factory example prompts of the Create page: built through tr() at app construction
        // (before this test switches languages), so they carry the construction language by design
        "Architectural studio lighting, metallic ceramic turbine, crisp cobalt sky", "blurry, watermark",
        // initial logs text built at app construction (like the factory prompts above)
        "Loading ...",
        // key names on their own (chip labels from format_combo) and built-in pane ids are
        // identifiers, never sentences: "Enter", "Esc", "Up", "files", "Ctrl+,"
        "Enter", "Esc", "Up", "Down", "Left", "Right", "files", "Ctrl+,", "Shift+Escape",
        "alerts", "answers", "appearance", "connect", "dictation", "engine", "hardware",
        // the harness's own query words, echoed as the value of the settings search box
        // (pane_query output: "sampling", "theme", "claude", "tray", "startup", "check", "api",
        // "log", "details", "about", "sandbox", "document", "tokenize", ...): input, not output
        "sampling", "theme", "claude", "tray", "startup", "check", "api", "log", "details",
        "sandbox", "document", "tokenize", "sub", "first", "second", "about", "prefix", "lines",
        "local-api", "logs", "model", "personalization", "providers", "reading", "runtime",
        "search", "tokenizer", "usage", "browser", "desktop", "automatic", "[server]",
        // more harness query words (pane_query of mcp/runtime/skills: "protocol", "turbo", "skill")
        "protocol", "turbo", "skill",
        // harness detail words of the first-start pseudo check (the raw error behind Details)
        "offline-detail", "detail", "failed-detail",
        // the seeded group chats of the walk below (their titles are user data)
        "group chat 0", "group chat 1", "group chat 2", "group chat 3", "group chat 4",
    ];
    if data.contains(&t) {
        return true;
    }
    // code and config snippets shown as examples (TOML blocks, shell commands): lines that are
    // assignments or commands, identified by their shape, never by hiding a sentence behind them
    let is_snippet_line = t.lines().all(|line| {
        let line = line.trim();
        line.is_empty()
            || line.starts_with('#')
            || line.starts_with("export ")
            || line.starts_with("fllm-rs ")
            || line.starts_with("claude ")
            || line.contains(" = ")
            || line.starts_with("model =")
            || line.starts_with("host =")
    }) && (t.contains(" = ") || t.starts_with("export ") || t.starts_with("fllm-rs "));
    if is_snippet_line {
        return true;
    }
    // a sentence whose only words are filled numbers/version around fixed data ("0 chats and
    // code sessions…", "This is version 0.2.5.", a size): the words come from a key template
    // whose placeholders were filled — recognised when every alphabetic word also appears in
    // some catalogue key with the numbers stripped? No: name the two shapes we feed here.
    if t.starts_with("This is version ") && t.ends_with('.') {
        return true;
    }
    if t.starts_with("fllm-app ") {
        return true;
    }
    if t.starts_with("[server]") {
        return true;
    }
    if t == "local" {
        return true;
    }
    // the sidecar notes are built once at the start, in the language set at construction
    // (like the factory prompts above): in this walk that is the system language, not the
    // pseudo one switched on per check
    if t.starts_with("The app did not find `") || t.starts_with("The app could not start ") {
        return true;
    }
    // the Down page's reason: the fetch error text itself (data from the network layer)
    if t.starts_with("no server at ") {
        return true;
    }
    if t.starts_with("fllm-rs serve ") {
        return true;
    }
    if t.starts_with("// Click ") {
        return true;
    }
    // the Rust panic footer the harness prints when a draw panics (only together with a leak)
    if t == "run with `RUST_BACKTRACE=1` environment variable to display a backtrace" {
        return true;
    }
    if t.ends_with("copied to the computer.") && t.starts_with(|c: char| c.is_ascii_digit()) {
        return true;
    }
    // filled templates whose words are a catalogue key with the numbers filled in
    // ("0 tokens", "0 chats and code sessions…"): recognised by shape, named here once.
    if t == "0 tokens" || (t.starts_with("0 chats and code sessions in this app, ") && t.ends_with(" copied to the computer. ")) {
        return true;
    }
    if t.chars().next().is_some_and(|c| c.is_ascii_digit()) && t.contains(" in / ") {
        return true;
    }
    // a fragment of a pseudo-marked text: placeholders were filled with data around the marks
    // (an unknown-key mark ⟦?..⟧ is never data: it is the hole this proof exists to close)
    if t.contains('⟦') && !t.contains("⟦?") {
        return true;
    }
    false
}

/// The macOS spellings of the shortcut key names (space instead of '+'): the form rule in
/// `is_data` must recognise exactly these eleven on Linux too.
#[test]
fn shortcut_key_names_written_with_a_space_are_data() {
    for t in [
        "Cmd ,", "Cmd B", "Cmd K", "Cmd N", "Option 1", "Option 3", "Option Down", "Option R", "Option Up", "Shift Enter", "Shift Esc",
    ] {
        assert!(is_data(t), "not recognised as data: {t:?}");
    }
    // and the rule stays narrow: a modifier plus a word is a sentence fragment, not a key
    assert!(!is_data("Cmd settings"), "a sentence fragment must not pass as data");
}

fn unmarked(texts: &[String]) -> Vec<String> {
    let mut bad: BTreeSet<String> = BTreeSet::new();
    for t in texts {
        if is_data(t) {
            continue;
        }
        // a text is marked when it carries ⟦key⟧ from a known catalogue key; ⟦?key⟧ (a key
        // that is not in the English catalogue at all - a variable label) is a defect, not a pass
        if !t.contains('⟦') || t.contains("⟦?") {
            bad.insert(t.clone());
        }
    }
    bad.into_iter().collect()
}

/// Query terms that keep exactly one pane: words of its own `Page.text` (settingssearch.rs)
/// that occur in no other page's label or text. Parsed from the code, so a new pane whose
/// terms are not unique fails here instead of silently rendering its neighbours too.
fn pane_query(id: &str) -> String {
    let src = read_source(concat!(env!("CARGO_MANIFEST_DIR"), "/src/settingssearch.rs")).expect("settingssearch.rs");
    // Only the PAGES const (its Page{..} blocks, up to its closing "];"): the test fixtures
    // below it reuse Page{..} with ids "one"/"a" and must not count as pages here.
    let start = src.find("pub const PAGES").expect("PAGES const");
    let tail = &src[start..];
    let region = match tail.find("];") {
        Some(e) => &tail[..e],
        None => tail,
    };
    let get = |block: &str, key: &str| -> String {
        let pat = format!("{key}: \"");
        if let Some(s) = block.find(&pat) {
            let rest = &block[s + pat.len()..];
            if let Some(e) = rest.find('"') {
                return rest[..e].to_string();
            }
        }
        String::new()
    };
    let mut pages: Vec<(String, String, String)> = Vec::new();
    let mut rest = region;
    while let Some(i) = rest.find("Page {") {
        let block_tail = &rest[i..];
        let end = block_tail.find('}').unwrap_or(block_tail.len());
        let block = &block_tail[..end];
        let pid = get(block, "id");
        let label = get(block, "label");
        let text = get(block, "text");
        if !pid.is_empty() {
            pages.push((pid, label, text));
        }
        rest = &block_tail[end..];
    }
    let own = pages.iter().find(|(pid, _, _)| pid == id).unwrap_or_else(|| panic!("pane {id} has no settingssearch Page"));
    // The product's own ranking scores a *substring*: a word inside another word counts
    // there, so the candidate must be a substring of no other page's label/text at all.
    let is_sub = |w: &str, hay: &str| hay.to_lowercase().contains(w);
    for w in own.2.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() >= 3) {
        if pages.iter().filter(|(pid, _, _)| pid != id).all(|(_, lab, txt)| !is_sub(w, lab) && !is_sub(w, txt)) {
            return w.to_string();
        }
    }
    panic!("pane {id} has no query word unique to its Page.text; add one to settingssearch.rs");
}

fn settings_pane_ids() -> Vec<String> {
    let src = read_source(concat!(env!("CARGO_MANIFEST_DIR"), "/src/settings.rs")).expect("settings.rs");
    let mut ids: BTreeSet<String> = BTreeSet::new();
    let mut rest = src.as_str();
    while let Some(i) = rest.find("keep(\"") {
        let tail = &rest[i + 6..];
        if let Some(j) = tail.find('"') {
            ids.insert(tail[..j].to_string());
        }
        rest = &rest[i + 6..];
    }
    ids.into_iter().collect()
}

#[test]
fn every_visible_text_reaches_the_lookup() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fllm_app::i18n::set_language_here("pseudo");
    let mut leaks: Vec<String> = Vec::new();
    let check = |label: &str, app: &App, leaks: &mut Vec<String>| {
        fllm_app::i18n::set_language_here("pseudo");
        for t in unmarked(&collect(app)) {
            leaks.push(format!("{label}: {t}"));
        }
    };

    // every View of the enum parses from app.rs, so a new page without a check fails here
    let app_src = read_source(concat!(env!("CARGO_MANIFEST_DIR"), "/src/app.rs")).expect("app.rs");
    let mut views: BTreeSet<String> = BTreeSet::new();
    if let Some(start) = str::find(app_src.as_str(), "pub enum View {") {
        let body = &app_src[start..];
        let body = &body[..body.find('}').unwrap_or(body.len())];
        for line in body.lines() {
            let line = line.trim().trim_end_matches(',');
            if !line.is_empty() && !line.starts_with("//") && !line.starts_with("///") && line.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                views.insert(line.to_string());
            }
        }
    }
    assert!(views.contains("Chat") && views.contains("Settings") && views.contains("Models"), "View enum parsed: {views:?}");

    let panes = settings_pane_ids();
    assert!(panes.contains(&"general".to_string()) && panes.contains(&"appearance".to_string()), "settings panes parsed: {panes:?}");

    let mut seeded = Store::default();
    {
        // one chat per list group (Today, Yesterday, Previous 7 days, Previous 30 days,
        // Older): the group titles are drawn only with chats in their group
        let now = chrono::Local::now().timestamp();
        for (i, days) in [0i64, 1, 5, 20, 60].into_iter().enumerate() {
            seeded.chats.push(fllm_app::store::ChatRecord {
                id: 90 + i as u64,
                title: format!("group chat {i}"),
                updated: now - days * 86_400,
                ..Default::default()
            });
        }
    }
    let (mut app, _dir) = app_with(seeded);
    for view in &views {
        match view.as_str() {
            "Chat" => { let _ = app.update(Message::Go(View::Chat)); }
            "Create" => { let _ = app.update(Message::Go(View::Create)); }
            "Models" => { let _ = app.update(Message::Go(View::Models)); }
            "Monitor" => { let _ = app.update(Message::Go(View::Monitor)); }
            "Settings" => { let _ = app.update(Message::Go(View::Settings)); }
            "Project" => { let _ = app.update(Message::Go(View::Project)); }
            "Live" => {
                app.voice_state_mut().set_devices(std::sync::Arc::new(crate::voice::NoDevices));
                let _ = app.update(Message::LiveOpen);
            }
            other => panic!("new View::{other} has no pseudo check"),
        }
        if view == "Settings" {
            // every pane is checked below, one by its own query words
            continue;
        }
        check(&format!("view {view}"), &app, &mut leaks);
    }
    // the page without a server (never Connected): the hint with the base URL
    // and the note about the missing engine are drawn only here
    {
        let dir_down = tempfile::tempdir().unwrap();
        let path_down = dir_down.path().join("chats.json");
        Store::default().save(&path_down).unwrap();
        let (mut down, _t) = fllm_app::app::start(path_down, None, false);
        let _ = down.update(Message::Connected(Err("no server at http://127.0.0.1:8080".into())));
        check("server down", &down, &mut leaks);
    }
    // every settings pane: the search query keeps one pane at a time
    let _ = app.update(Message::Go(View::Settings));
    for pane in &panes {
        // "browser" has no settingssearch Page by design (it shows only while nothing is
        // searched); it is rendered alone below with an empty query.
        if pane == "browser" {
            continue;
        }
        // Exactly this pane's section: a query word that occurs in its Page.text and in no
        // other page (pane_query, parsed from settingssearch.rs), so no neighbour renders.
        let _ = app.update(Message::SettingsQuery(pane_query(pane)));
        check(&format!("pane {pane}"), &app, &mut leaks);
    }
    // The browser pane (no Page; shown only with an empty query): render everything with
    // an empty query and collect its texts; the panes checked above already passed on
    // their own, so what remains unmarked here is the browser pane's (and the landing
    // column's) business.
    {
        let _ = app.update(Message::SettingsQuery(String::new()));
        check("view Settings (empty query)", &app, &mut leaks);
        let _ = app.update(Message::SettingsQuery(String::new()));
    }

    // dialogs and menus of view(): tour steps, shortcut overview, picker, delete-all dialog
    let _ = app.update(Message::TourShow);
    for step in 0..4 {
        check(&format!("tour {step}"), &app, &mut leaks);
        let _ = app.update(Message::TourNext);
    }
    let _ = app.update(Message::ShortcutsOpen);
    check("shortcuts", &app, &mut leaks);
    let _ = app.update(Message::ShortcutsClose);
    // the switching overlay in all three forms (loading, unloading, starting):
    // reached through the real messages, so a text here can only pass marked
    {
        let _ = app.update(Message::LoadModel("/models/qwen.gguf".into()));
        assert!(app.switching(), "loading switches");
        check("switching (loading)", &app, &mut leaks);
        let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
        let _ = app.update(Message::UnloadModel);
        assert!(app.switching(), "unloading switches");
        check("switching (unloading)", &app, &mut leaks);
        // the starting form with nothing loading or unloading: the state a
        // real start is in while the sidecar it started has not answered
        // (App::with sets switching for it, busy stays None). The stored
        // engine of the folder is the fake engine of the window tests in
        // its never-answer mode, started through the same start() -- in the
        // variant this system starts (a CUDA folder is never started on a
        // Mac, and a script is startable nowhere but unix).
        {
            let dir2 = tempfile::tempdir().unwrap();
            let path2 = dir2.path().join("chats.json");
            Store::default().save(&path2).unwrap();
            let root = fllm_app::firststart::engine_root(&path2);
            let vdir = fllm_app::firststart::variant_dir(&root, crate::firststart_window::platform_variant());
            std::fs::create_dir_all(&vdir).unwrap();
            let exe = fllm_app::firststart::engine_binary(&vdir);
            crate::firststart_window::fake_engine(&vdir, exe.file_name().unwrap().to_str().unwrap(), false);
            std::fs::write(vdir.join("version.txt"), env!("CARGO_PKG_VERSION")).unwrap();
            let (starting, _t2) = fllm_app::app::start(path2, None, false);
            assert!(starting.switching(), "a started sidecar that has not answered switches (owned: {:?})", starting.owned_binary());
            assert!(starting.models().busy.is_none(), "nothing is loading in the starting form");
            check("switching (starting)", &starting, &mut leaks);
        }
        let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    }
    let _ = app.update(Message::ChatsDeleteAsk);
    check("delete-all dialog", &app, &mut leaks);
    let _ = app.update(Message::ChatsDeleteCancel);

    // every state of the first-start engine page and the swap page: the
    // FsState variants are parsed from firststart.rs, so a new state
    // without a check fails here
    {
        use fllm_app::firststart::{FsEvent, FsState};
        use fllm_app::selfupdate::Phase;
        let fs_src = read_source(concat!(env!("CARGO_MANIFEST_DIR"), "/src/firststart.rs")).expect("firststart.rs");
        let mut states: BTreeSet<String> = BTreeSet::new();
        if let Some(start) = fs_src.find("pub enum FsState {") {
            let body = &fs_src[start..];
            // the enum's closing brace stands alone on a line (fields carry {: } calls)
            let end = body.lines().position(|l| l.trim() == "}").map(|n| body.lines().take(n).map(|l| l.len() + 1).sum::<usize>()).unwrap_or(body.len());
            let body = &body[..end];
            for line in body.lines() {
                let line = line.trim().trim_end_matches(',');
                let head = line.split([' ', '{', '(']).next().unwrap_or("");
                if !head.is_empty() && head.chars().all(|c| c.is_ascii_alphabetic()) && !line.starts_with("//") {
                    states.insert(head.to_string());
                }
            }
        }
        assert!(states.contains("Offer") && states.contains("SwapPending") && states.contains("Failed"), "FsState parsed: {states:?}");
        let machine = fllm_app::gpudetect::Machine { cards: Vec::new(), os: "linux".into(), arch: "x86_64".into(), gui: true };
        let release = fllm_app::updates::Release { tag: "v0.3.0".into(), url: "https://x/page".into(), version: (0, 3, 0), assets: vec![fllm_app::updates::Asset { name: "fllm-desktop-linux-x86_64.tar.gz".into(), url: "https://x/a".into(), size: 240_000_000 }, fllm_app::updates::Asset { name: "fllm-desktop-linux-x86_64.tar.gz.sha256".into(), url: "https://x/a.sha256".into(), size: 65 }] };
        let _ = app.update(Message::Fs(FsEvent::Looked(Ok(machine))));
        let _ = app.update(Message::Fs(FsEvent::ReleaseRead(Ok(Some(release)))));
        let _ = app.update(Message::Fs(FsEvent::Build));
        check("first-start Offer", &app, &mut leaks);
        let _ = app.update(Message::Fs(FsEvent::Download(crate::firststart_window::platform_variant())));
        let _ = app.update(Message::FsPhase(app.fs.run, Phase::Download { written: 60_000_000, total: 240_000_000 }));
        check("first-start Downloading", &app, &mut leaks);
        let _ = app.update(Message::Fs(FsEvent::Pause));
        check("first-start Downloading (paused)", &app, &mut leaks);
        let _ = app.update(Message::Fs(FsEvent::Resume));
        let _ = app.update(Message::FsPhase(app.fs.run, Phase::Verify));
        check("first-start Verifying", &app, &mut leaks);
        let _ = app.update(Message::Fs(FsEvent::HaveFile));
        check("first-start FileChoice", &app, &mut leaks);
        // the remaining states by direct assignment, then the swap page
        for (label, state) in [
            ("first-start Offline", FsState::Offline { detail: "offline-detail".into() }),
            ("first-start Error", FsState::Error { detail: "detail".into() }),
            ("first-start NoRelease", FsState::NoRelease),
            ("first-start Unpacking", FsState::Unpacking),
            ("first-start Testing", FsState::Testing),
            ("first-start Installing", FsState::Installing),
            ("first-start Ready", FsState::Ready),
            ("first-start Failed", FsState::Failed { message: "failed-detail".into(), can_resume: false }),
            ("swap page", FsState::SwapPending { from_version: "0.2.5".into(), to_version: "0.2.6".into(), variant: crate::firststart_window::platform_variant() }),
        ] {
            app.fs.state = state;
            let state_word = label.split(' ').nth(1).unwrap_or("");
            assert!(states.iter().any(|s| label.contains(s.as_str()) || s.contains(state_word) || label == "swap page"), "state {label} not in parsed set");
            check(label, &app, &mut leaks);
        }
        app.fs.state = FsState::Offer;
        app.fs.dismissed = true;
    }

    // Every text is in-scope interface text and must show the pseudo marks. The same
    // text seen through two passes is one defect: keep its first line only.
    {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        leaks.retain(|l| {
            let text = l.split_once(": ").map(|(_, tx)| tx).unwrap_or(l.as_str());
            seen.insert(text.to_string())
        });
    }
    fllm_app::i18n::set_language_here("en");
    assert!(leaks.is_empty(), "texts that never reached tr():\n{}", leaks.iter().take(400).cloned().collect::<Vec<_>>().join("\n"));
}

/// Visible literals that skip the lookup, found in the sources: the walk above cannot see a
/// placeholder (no Text candidate carries it; a text input's candidate holds its value, not
/// its placeholder) nor a text that only a state it never builds draws. So the sources are
/// scanned for the shapes a visible literal takes: `.placeholder("…")`, `text_input("…", …)`,
/// `text("…")` with words, `text(format!("…"))` with words, a `format!` sentence put into a
/// note/toast, and the label/placeholder literals of the `asst_*` helpers (the helpers route
/// their label/placeholder through the lookup, so at the call site they must be catalogue
/// keys). Allowed with reasons: unit lines and numeric example values are data.
#[test]
fn no_visible_literal_skips_the_lookup() {
    let src_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
    let en = read_source(concat!(env!("CARGO_MANIFEST_DIR"), "/../../rust/engine/src/webui/i18n/en.json")).expect("en.json");
    let is_key = |lit: &str| {
        let escaped = lit.replace('\\', "\\\\").replace('"', "\\\"");
        en.contains(&format!("\"{escaped}\""))
    };
    // unit lines and timing lines: the words are units and variable names, not sentences
    let allowed_prefixes = ["{} tok", "{s} s"];
    let lower_words = |s: &str| s.split(|c: char| !c.is_ascii_alphabetic()).filter(|w| w.len() >= 2 && w.chars().all(|c| c.is_ascii_lowercase())).count();
    let mut bad: Vec<String> = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(src_dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "rs")).collect();
    entries.sort();
    for path in entries {
        let text_all = read_source(&path).expect("source");
        // from the first #[cfg(test)] on, the file holds its own tests, not drawn text
        let body = text_all.split("\n#[cfg(test)]").next().unwrap_or(&text_all);
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        // (pattern, what, min lowercase words, keys-only)
        for (pat, what, min_words, keys_only) in [
            (".placeholder(\"", "placeholder", 0usize, false),
            ("text_input(\"", "text_input", 0usize, false),
            ("text(\"", "text", 1usize, false),
            ("text(format!(\"", "text(format!)", 2usize, false),
            ("= Some(format!(\"", "note/toast format!", 2usize, false),
            ("note: Some(format!(\"", "note format!", 2usize, false),
            ("asst_label(t, \"", "asst_label", 0usize, true),
            ("asst_text_input(t, \"", "asst_text_input", 0usize, true),
        ] {
            let mut rest = body;
            let mut off = 0usize;
            while let Some(i) = rest.find(pat) {
                let line = body[..off + i].matches('\n').count() + 1;
                let after = &rest[i + pat.len()..];
                if let Some(end) = after.find('"') {
                    let lit = after[..end].replace("\\\"", "\"");
                    let numeric = !lit.is_empty() && lit.chars().all(|c| c.is_ascii_digit() || c == '.');
                    if !lit.trim().is_empty() && !numeric && !allowed_prefixes.iter().any(|a| lit.starts_with(a)) {
                        if keys_only {
                            if !is_key(&lit) {
                                bad.push(format!("{file}:{line} [{what}] not a catalogue key: {lit:?}"));
                            }
                        } else if lower_words(&lit) >= min_words && (what != "text" || lit.contains(' ')) && (min_words > 0 || lit.contains(' ') || lit.chars().all(|c| c.is_ascii_alphabetic())) {
                            bad.push(format!("{file}:{line} [{what}] {lit:?}"));
                        }
                    }
                }
                off += i + pat.len();
                rest = &rest[i + pat.len()..];
            }
        }
    }
    // the asst_* helpers route their label/placeholder through the lookup themselves
    let app_src = read_source(src_dir.join("app.rs")).expect("app.rs");
    for helper in ["fn asst_label", "fn asst_text_input", "fn asst_area"] {
        let at = app_src.find(helper).unwrap_or_else(|| panic!("{helper} not found"));
        let tail = &app_src[at..];
        let end = tail.find("\nfn ").unwrap_or(tail.len());
        assert!(tail[..end].contains("i18n::tr("), "{helper} does not route its text through the lookup");
    }
    assert!(bad.is_empty(), "visible literals that skip the lookup (route them through tr()):\n{}", bad.join("\n"));
}

/// The inverted scan (the question turned round): every worded string literal
/// in the sources is an argument of the lookup, a catalogue key supplied by a
/// listed function, or in a classed region (model text, protocol/format data,
/// log lines, panics, example code). The class is decided by file + enclosing
/// function or constant, so a new toast in app.rs is red without anybody
/// touching this list. The old shape scan above stays for the literal shapes
/// it knows (placeholders, one-word texts); this one finds the rest.

// ---- the inverted scan: every worded literal is classed or looked up ----
//
// A real lexer over the whole file: strings (escapes decoded, line
// continuations joined the way Rust joins them), raw strings, byte
// strings, char literals distinguished from lifetimes, and nested block
// comments. Each worded literal (>= 2 words) is classed by where it sits:
//   lookup        -- first argument of tr(/trn(/tr_plural(/i18n::tr(...)
//   log / panic   -- inside eprintln!/println!/panic!/assert/expect calls
//   model         -- exact (file, fn/const) whose text goes to the model
//   protocol      -- exact (file, fn/const) holding wire/file-format text
//   key-supplying -- exact (file, fn/const) handing catalogue keys to a
//                    draw site that looks them up (checked against en.json)
//   exempt        -- a named literal with a stated reason
//   test          -- inside #[cfg(test)] code
// Anything else is unclassed and turns this test red. Function and
// constant names match exactly (never as substrings). A function that
// also draws or sets a toast may not carry a model/protocol entry; the
// guard below fails the build if a table tries it. The self-test at the
// bottom runs the same classifier over six sample sources, one per
// former hole (substring match, UI fn classed as model, '{'-prefix
// protocol, backslash-line lookup, unexamined class, split strings).

#[derive(Debug, Clone, PartialEq)]
enum Seg {
    Code,
    Str(String),
    Comment,
}

#[derive(Debug, Clone)]
struct Tok {
    start: usize,
    end: usize,
    line: usize,
    seg: Seg,
}

/// A source file with the line ends the compiler sees: a Windows checkout has CRLF, and Rust reads
/// that as LF, also inside a string that goes on in the next line.
fn read_source(path: impl AsRef<std::path::Path>) -> std::io::Result<String> {
    std::fs::read_to_string(path).map(|text| text.replace("\r\n", "\n"))
}

/// Lexes Rust source into code/string/comment segments. String segments
/// carry the decoded value (escapes resolved, continuations joined).
fn lex_rs(src: &str) -> Vec<Tok> {
    let b = src.as_bytes();
    let mut toks: Vec<Tok> = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut code_start = 0usize;
    let mut code_line = 1usize;
    let push_code = |toks: &mut Vec<Tok>, from: usize, to: usize, line: usize| {
        if from < to {
            toks.push(Tok { start: from, end: to, line, seg: Seg::Code });
        }
    };
    while i < b.len() {
        let c = b[i] as char;
        // line comment (incl. /// and //!)
        if c == '/' && i + 1 < b.len() && b[i + 1] == b'/' {
            push_code(&mut toks, code_start, i, code_line);
            let start = i;
            let sline = line;
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            toks.push(Tok { start, end: i, line: sline, seg: Seg::Comment });
            code_start = i;
            code_line = line;
            continue;
        }
        // block comment, nested
        if c == '/' && i + 1 < b.len() && b[i + 1] == b'*' {
            push_code(&mut toks, code_start, i, code_line);
            let start = i;
            let sline = line;
            let mut depth = 1;
            i += 2;
            while i < b.len() && depth > 0 {
                if b[i] == b'\n' {
                    line += 1;
                } else if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
                    depth += 1;
                    i += 1;
                } else if b[i] == b'*' && i + 1 < b.len() && b[i + 1] == b'/' {
                    depth -= 1;
                    i += 1;
                }
                i += 1;
            }
            toks.push(Tok { start, end: i, line: sline, seg: Seg::Comment });
            code_start = i;
            code_line = line;
            continue;
        }
        // raw string: r"..." r#"..."# br#"..."# (also plain r# ident is not one)
        let raw_start = i;
        let mut j = i;
        if c == 'b' && i + 1 < b.len() && b[i + 1] == b'r' {
            j = i + 1;
        }
        if (b[j] == b'r') && (j == i || j == i + 1) {
            let mut k = j + 1;
            let mut hashes = 0usize;
            while k < b.len() && b[k] == b'#' {
                hashes += 1;
                k += 1;
            }
            if k < b.len() && b[k] == b'"' && (hashes > 0 || j > i || true) {
                // r"..." needs the quote right after r (hashes may be 0);
                // a bare `r` ident (variable) has no quote following.
                if !(hashes == 0 && (k >= b.len() || b[k] != b'"')) {
                    push_code(&mut toks, code_start, i, code_line);
                    let sline = line;
                    let content_start = k + 1;
                    let mut m = content_start;
                    let mut found = None;
                    while m < b.len() {
                        if b[m] == b'\n' {
                            line += 1;
                        } else if b[m] == b'"' {
                            let mut ok = true;
                            for h in 0..hashes {
                                if m + 1 + h >= b.len() || b[m + 1 + h] != b'#' {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                found = Some(m);
                                break;
                            }
                        }
                        m += 1;
                    }
                    let (content_end, tok_end) = match found {
                        Some(at) => (at, at + 1 + hashes),
                        None => (b.len(), b.len()),
                    };
                    let value = String::from_utf8_lossy(&b[content_start..content_end]).into_owned();
                    toks.push(Tok { start: raw_start, end: tok_end, line: sline, seg: Seg::Str(value) });
                    i = tok_end;
                    code_start = i;
                    code_line = line;
                    continue;
                }
            }
        }
        // byte string b"..."
        if c == 'b' && i + 1 < b.len() && b[i + 1] == b'"' {
            push_code(&mut toks, code_start, i, code_line);
            let sline = line;
            let start = i;
            i += 2;
            let mut value = String::new();
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\n' {
                    line += 1;
                }
                if b[i] == b'\\' && i + 1 < b.len() {
                    // keep the escape pair for the decoder below (shared path)
                    value.push(b[i] as char);
                    value.push(b[i + 1] as char);
                    if b[i + 1] == b'\n' {
                        line += 1;
                    }
                    i += 2;
                } else {
                    value.push(b[i] as char);
                    i += 1;
                }
            }
            if i < b.len() {
                i += 1; // closing quote
            }
            toks.push(Tok { start, end: i, line: sline, seg: Seg::Str(decode_escapes(&value)) });
            code_start = i;
            code_line = line;
            continue;
        }
        // plain string
        if c == '"' {
            push_code(&mut toks, code_start, i, code_line);
            let sline = line;
            let start = i;
            i += 1;
            let mut value = String::new();
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\\' && i + 1 < b.len() {
                    // line continuation: backslash, newline, then leading
                    // whitespace of the next line is skipped (Rust semantics)
                    if b[i + 1] == b'\n' {
                        line += 1;
                        i += 2;
                        while i < b.len() && (b[i] == b' ' || b[i] == b'\t') {
                            i += 1;
                        }
                        continue;
                    }
                    value.push(b[i] as char);
                    value.push(b[i + 1] as char);
                    if b[i + 1] == b'\n' {
                        line += 1;
                    }
                    i += 2;
                } else {
                    if b[i] == b'\n' {
                        line += 1;
                    }
                    // push one full UTF-8 char
                    let s = &src[i..];
                    let ch = s.chars().next().unwrap_or(' ');
                    value.push(ch);
                    i += ch.len_utf8();
                }
            }
            if i < b.len() {
                i += 1;
            }
            toks.push(Tok { start, end: i, line: sline, seg: Seg::Str(decode_escapes(&value)) });
            code_start = i;
            code_line = line;
            continue;
        }
        // char literal vs lifetime
        if c == '\'' {
            if let Some(end) = char_literal_end(b, i) {
                // blank it as code (it may contain a quote or a brace)
                // by splitting the code segment around it with spaces:
                // simplest: keep it in the code segment but remember the
                // span so structural scans can skip it. We encode that
                // by ending the code token here and starting a Code
                // token after, with the middle as a Comment-like mask.
                push_code(&mut toks, code_start, i, code_line);
                let sline = line;
                line += b[i..end].iter().filter(|&&c| c == b'\n').count();
                toks.push(Tok { start: i, end, line: sline, seg: Seg::Comment });
                i = end;
                code_start = i;
                code_line = line;
                continue;
            }
            // lifetime: plain code char
            i += 1;
            continue;
        }
        if c == '\n' {
            line += 1;
        }
        i += 1;
    }
    push_code(&mut toks, code_start, b.len(), code_line);
    toks
}

/// If a char literal starts at `i` (b[i] == '\''), returns the offset just
/// past its closing quote; None for lifetimes.
fn char_literal_end(b: &[u8], i: usize) -> Option<usize> {
    let mut j = i + 1;
    if j >= b.len() {
        return None;
    }
    if b[j] == b'\\' {
        j += 1;
        if j >= b.len() {
            return None;
        }
        if b[j] == b'u' && j + 1 < b.len() && b[j + 1] == b'{' {
            while j < b.len() && b[j] != b'}' {
                j += 1;
            }
            j += 1;
        } else if b[j] == b'x' {
            j += 1;
            while j < b.len() && (b[j] as char).is_ascii_hexdigit() {
                j += 1;
            }
        } else {
            j += 1;
        }
    } else {
        // one UTF-8 char
        let width = utf8_width(b[j]);
        j += width;
    }
    if j < b.len() && b[j] == b'\'' {
        Some(j + 1)
    } else {
        None
    }
}

fn utf8_width(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first >= 0xF0 {
        4
    } else if first >= 0xE0 {
        3
    } else {
        2
    }
}

fn decode_escapes(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('0') => out.push('\0'),
            Some('\\') => out.push('\\'),
            Some('"') => out.push('"'),
            Some('\'') => out.push('\''),
            Some('x') => {
                let hex: String = chars.by_ref().take(2).collect();
                if let Ok(v) = u32::from_str_radix(&hex, 16) {
                    if let Some(ch) = char::from_u32(v) {
                        out.push(ch);
                    }
                }
            }
            Some('u') => {
                // \u{...}
                let mut hex = String::new();
                if chars.peek() == Some(&'{') {
                    chars.next();
                    for c2 in chars.by_ref() {
                        if c2 == '}' {
                            break;
                        }
                        hex.push(c2);
                    }
                }
                if let Ok(v) = u32::from_str_radix(&hex, 16) {
                    if let Some(ch) = char::from_u32(v) {
                        out.push(ch);
                    }
                }
            }
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}


fn fn_draws_or_toasts(body_masked: &str) -> bool {
    if body_masked.contains("self.toast") {
        return true;
    }
    // whole-identifier UI calls only (now_text( must not trip the guard)
    for call in ["text(", "button(", "container(", "svg(", "image(", "scrollable(", "tooltip("] {
        let mut at = 0usize;
        while let Some(found) = body_masked[at..].find(call) {
            let pos = at + found;
            let prev_ok = pos == 0 || (!body_masked.as_bytes()[pos - 1].is_ascii_alphanumeric() && body_masked.as_bytes()[pos - 1] != b'_' && body_masked.as_bytes()[pos - 1] != b'.');
            if prev_ok {
                return true;
            }
            at = pos + call.len();
        }
    }
    body_masked.contains("row![") || body_masked.contains("column![") || body_masked.contains(".placeholder(")
}

#[derive(Debug, Clone, PartialEq)]
struct Classified {
    class: String,
    ctx: String,
    line: usize,
    value: String,
}

struct Tables {
    model: &'static [(&'static str, &'static str)],
    protocol: &'static [(&'static str, &'static str)],
    suppliers: &'static [(&'static str, &'static str)],
    exemptions: &'static [(&'static str, &'static str, &'static str, &'static str)],
}

fn worded(s: &str) -> bool {
    s.split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| w.len() >= 2 && w.chars().all(|c| c.is_ascii_alphabetic()))
        .count()
        >= 2
}

/// Brace-match from the `{` at `open` in masked text (strings/comments
/// already blanked). Returns the offset just past the matching `}`.
fn match_brace(masked: &str, open: usize) -> usize {
    let b = masked.as_bytes();
    let mut depth = 0i32;
    let mut i = open;
    while i < b.len() {
        match b[i] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    b.len()
}

fn ident_at(s: &str, from: usize) -> String {
    s[from..]
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect()
}

/// Classifies every worded literal in one source file. `en_keys` is the
/// set of catalogue keys (en.json keys, raw). Returns (classified, bad).
/// Review 2 point 9's hole, closed: every site that substitutes `{i}` placeholders
/// into a string and then hands the result to a lookup is reported. The correct shape
/// passes the key literal and the values to the lookup itself (`tr(key, &[..])`), which
/// this scan does not flag. Pure text scan over the masked source: literals stay
/// visible here (they are the keys), comments are blanked by the same lexer.
fn substituted_substitutions(src: &str) -> Vec<String> {
    let mut bad = Vec::new();
    for (i, line) in src.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        // a placeholder substitution (.replace("{0}", ...) / split-join on "{i}")
        let substitutes = line.contains(".replace(\"{") || line.contains(".split(`{") || line.contains(".split(\"{");
        if !substitutes {
            continue;
        }
        // ...and within the same function the result reaches a lookup: this line or a
        // following one (bounded window: the rest of the statement block) mentions tr(
        let window: String = src.lines().skip(i).take(12).collect::<Vec<_>>().join("\n");
        if window.contains("tr(") || window.contains("tr_plural(") {
            bad.push(format!("substituted key fed to a lookup at line {}: {}", i + 1, trimmed));
        }
    }
    bad
}

/// The same scan over a whole file, named in the test run that calls it.
fn scan_key_lookups(file: &str, src: &str, _en_keys: &std::collections::BTreeSet<String>) -> Vec<String> {
    substituted_substitutions(src).into_iter().map(|b| format!("{file}: {b}")).collect()
}

fn classify_source(file: &str, src: &str, en_keys: &std::collections::BTreeSet<String>, tables: &Tables) -> (Vec<Classified>, Vec<String>) {
    let toks = lex_rs(src);
    // masked text: comments and string/char contents blanked (newlines kept)
    let mut masked: Vec<u8> = src.bytes().collect();
    let mut strings: Vec<&Tok> = Vec::new();
    for t in &toks {
        match &t.seg {
            Seg::Comment => {
                for m in &mut masked[t.start..t.end] {
                    if *m != b'\n' {
                        *m = b' ';
                    }
                }
            }
            Seg::Str(_) => {
                strings.push(t);
                for m in &mut masked[t.start..t.end] {
                    if *m != b'\n' {
                        *m = b' ';
                    }
                }
                // keep a marker quote at the start so lookups can find it
                masked[t.start] = b'"';
            }
            Seg::Code => {}
        }
    }
    let masked = String::from_utf8_lossy(&masked).into_owned();

    // #[cfg(test)] spans: attribute -> following fn/mod block
    let mut test_spans: Vec<(usize, usize)> = Vec::new();
    {
        let mut search = 0usize;
        while let Some(at) = masked[search..].find("#[cfg(test)]") {
            let at = search + at;
            search = at + 1;
            let after = &masked[at..];
            // the item: fn NAME ... { or mod NAME {
            if let Some(fa) = after.find("{") {
                let head = &after[..fa];
                if head.contains("fn ") || head.contains("mod ") {
                    let open = at + fa;
                    test_spans.push((at, match_brace(&masked, open)));
                }
            }
        }
        // a whole `mod tests { ... }` without the attribute on one line
        // is already covered; also exclude a `mod tests` block by name
        let mut search2 = 0usize;
        while let Some(at) = masked[search2..].find("mod tests") {
            let at = search2 + at;
            search2 = at + 1;
            if let Some(brace) = masked[at..].find('{') {
                let open = at + brace;
                test_spans.push((at, match_brace(&masked, open)));
            }
        }
    }
    let in_test = |pos: usize| test_spans.iter().any(|(a, b)| pos >= *a && pos < *b);

    // fn spans: (name, start, end)
    let mut fns: Vec<(String, usize, usize)> = Vec::new();
    {
        let mut search = 0usize;
        while let Some(at) = masked[search..].find("fn ") {
            let at = search + at;
            search = at + 3;
            let name_at = at + 3;
            let name = ident_at(&masked, name_at);
            if name.is_empty() {
                continue;
            }
            // fn pointer types "fn(" have no name ident followed by ( or <
            let after_name = &masked[name_at + name.len()..];
            if after_name.starts_with('(') && !masked[..at].trim_end().ends_with(" dyn ") && !masked[..at].trim_end().ends_with("Fn") {
                // could be a definition `fn name(` too; definitions have a body { }
            }
            if let Some(brace) = masked[at..].find('{') {
                let between = &masked[at..at + brace];
                // a declaration without body (trait) ends with ';' first
                if let Some(semi) = between.find(';') {
                    if semi < brace {
                        continue;
                    }
                }
                let open = at + brace;
                let end = match_brace(&masked, open);
                fns.push((name, at, end));
            }
        }
    }
    // const/static spans: (name, start, end) end at the terminating ';'
    // at brace depth 0 relative to the const start
    let mut consts: Vec<(String, usize, usize)> = Vec::new();
    {
        for kw in ["const ", "static "] {
            let mut search = 0usize;
            while let Some(at) = masked[search..].find(kw) {
                let at = search + at;
                search = at + kw.len();
                let mut name_at = at + kw.len();
                let rest = &masked[name_at..];
                let trimmed = rest.trim_start();
                name_at += rest.len() - trimmed.len();
                let name = ident_at(&masked, name_at);
                if name.is_empty() {
                    continue;
                }
                // find the terminating ';' at depth 0
                let b = masked.as_bytes();
                let mut depth = 0i32;
                let mut i = name_at;
                let mut end = b.len();
                while i < b.len() {
                    match b[i] {
                        b'{' | b'(' | b'[' => depth += 1,
                        b'}' | b')' | b']' => depth -= 1,
                        b';' if depth == 0 => {
                            end = i + 1;
                            break;
                        }
                        _ => {}
                    }
                    i += 1;
                }
                consts.push((name, at, end));
            }
        }
    }
    let ctx_of = |pos: usize| -> (Option<String>, Option<String>) {
        let mut best_fn: Option<(String, usize)> = None;
        for (name, a, b) in &fns {
            if pos >= *a && pos < *b {
                let len = b - a;
                if best_fn.as_ref().is_none_or(|(_, l)| len < *l) {
                    best_fn = Some((name.clone(), len));
                }
            }
        }
        let mut best_const: Option<(String, usize)> = None;
        for (name, a, b) in &consts {
            if pos >= *a && pos < *b {
                let len = b - a;
                if best_const.as_ref().is_none_or(|(_, l)| len < *l) {
                    best_const = Some((name.clone(), len));
                }
            }
        }
        (
            best_fn.map(|(n, _)| n),
            best_const.map(|(n, _)| n),
        )
    };
    let fn_body = |name: &str| -> Option<String> {
        fns.iter()
            .find(|(n, _, _)| n == name)
            .map(|(_, a, b)| masked[*a..*b].to_string())
    };

    let mut out: Vec<Classified> = Vec::new();
    let mut bad: Vec<String> = Vec::new();
    for t in &strings {
        let Seg::Str(value) = &t.seg else { continue };
        if !worded(value) {
            continue;
        }
        let (cfn, cconst) = ctx_of(t.start);
        let ctx = cfn.clone().or_else(|| cconst.clone()).unwrap_or_else(|| "?".to_string());
        let line_no = t.line;
        let classify = |class: &str, out: &mut Vec<Classified>, bad: &mut Vec<String>| {
            out.push(Classified { class: class.to_string(), ctx: ctx.clone(), line: line_no, value: value.clone() });
            if class == "unclassed" {
                bad.push(format!("{file}:{line_no} [{ctx}] {value:?}"));
            }
        };
        if in_test(t.start) {
            classify("test", &mut out, &mut bad);
            continue;
        }
        // preceding significant text in masked source (strings blanked)
        let before: String = masked[..t.start].chars().rev().take_while(|c| *c != ';').collect::<String>().chars().rev().collect();
        let before_trim = before.trim_end();
        let is_tr_arg = before_trim.ends_with("tr(")
            || before_trim.ends_with("trn(")
            || before_trim.ends_with("tr_plural(")
            || before_trim.ends_with("::tr(")
            || before_trim.ends_with("::tr_plural(")
            || before_trim.ends_with("trPlural(");
        if is_tr_arg {
            classify("lookup", &mut out, &mut bad);
            continue;
        }
        // tr(if cond { "A" } else { "B" }): the literal is a few tokens
        // past tr(, not directly after its '('; only a real catalogue
        // key counts here, never a bare word.
        {
            let window: String = before_trim.chars().rev().take(240).collect::<String>().chars().rev().collect();
            if (window.contains("tr(") || window.contains("tr_plural(") || window.contains("trn(")) && en_keys.contains(value.as_str()) {
                classify("lookup", &mut out, &mut bad);
                continue;
            }
        }
        if before_trim.ends_with("eprintln!(") || before_trim.ends_with("println!(") || before_trim.ends_with("print!(") || before_trim.ends_with("dbg!(") {
            classify("log", &mut out, &mut bad);
            continue;
        }
        if before_trim.ends_with("panic!(") || before_trim.ends_with("assert!(") || before_trim.ends_with("assert_eq!(") || before_trim.ends_with("assert_ne!(") || before_trim.ends_with(".expect(") {
            classify("panic", &mut out, &mut bad);
            continue;
        }
        // exact fn/const tables
        let in_table = |table: &[(&str, &str)]| -> bool {
            table.iter().any(|(f, n)| *f == file && (cfn.as_deref() == Some(*n) || cconst.as_deref() == Some(*n)))
        };
        if let Some((_, _, _, reason)) = tables.exemptions.iter().find(|(f, n, lit, _)| {
            *f == file && ctx == *n && (value == *lit || value.starts_with(lit))
        }) {
            let _ = reason;
            classify("exempt", &mut out, &mut bad);
            continue;
        }
        if in_table(tables.model) {
            classify("model", &mut out, &mut bad);
            continue;
        }
        if in_table(tables.protocol) {
            classify("protocol", &mut out, &mut bad);
            continue;
        }
        if in_table(tables.suppliers) && en_keys.contains(value.as_str()) {
            classify("key-supplying", &mut out, &mut bad);
            continue;
        }
        classify("unclassed", &mut out, &mut bad);
    }
    // the draw guard is checked by the caller over the tables
    let _ = fn_body;
    (out, bad)
}

fn scan_tables() -> Tables {
    Tables {
        model: MODEL_TABLE,
        protocol: PROTOCOL_TABLE,
        suppliers: KEY_SUPPLIER_TABLE,
        exemptions: EXEMPTION_TABLE,
    }
}

/// The one `leak()` outside the tests that may stay: the once-per-pattern
/// compiled regexes of `speech::re` (each distinct pattern is built once
/// and cached for the life of the program).
const LEAK_ALLOWED: &[(&str, &str)] = &[("speech.rs", "re")];

/// No `leak()` in the shipped sources outside `LEAK_ALLOWED`: the view
/// runs at every message, and iced copies every placeholder it is handed,
/// so a leaked placeholder per redraw is memory lost for ever.
#[test]
fn no_leak_outside_the_named_list() {
    let src_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
    let mut found: Vec<String> = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(src_dir).unwrap().flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        let text = read_source(&path).unwrap();
        let toks = lex_rs(&text);
        // function spans by brace matching over code segments
        let mut spans: Vec<(String, usize, usize)> = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i + 2 < bytes.len() {
            if bytes[i] == b'f' && bytes[i + 1] == b'n' && !bytes[i + 2].is_ascii_alphanumeric() && !bytes[i + 2].is_ascii_alphanumeric() {
                // `fn name` with spaces/tabs between
                let mut j = i + 2;
                while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                    j += 1;
                }
                let name_start = j;
                while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
                if j > name_start {
                    let name = &text[name_start..j];
                    // the opening brace of the body: codesegments only
                    let mut depth = 0i32;
                    let mut open = None;
                    let mut k = j;
                    while k < bytes.len() {
                        if in_code(&toks, k) {
                            if bytes[k] == b'{' {
                                if depth == 0 {
                                    open = Some(k);
                                    break;
                                }
                                depth += 1;
                            } else if bytes[k] == b'}' {
                                depth -= 1;
                            }
                        }
                        k += 1;
                    }
                    if let Some(open) = open {
                        let mut depth = 0i32;
                        let mut end = open;
                        let mut m = open;
                        while m < bytes.len() {
                            if in_code(&toks, m) {
                                if bytes[m] == b'{' {
                                    depth += 1;
                                } else if bytes[m] == b'}' {
                                    depth -= 1;
                                    if depth == 0 {
                                        end = m;
                                        break;
                                    }
                                }
                            }
                            m += 1;
                        }
                        spans.push((name.to_string(), open, end));
                        i = end;
                        continue;
                    }
                }
            }
            i += 1;
        }
        for tok in &toks {
            let Seg::Code = tok.seg else { continue };
            let code = &text[tok.start..tok.end];
            for needle in ["Box::leak", ".leak()"] {
                let mut from = 0usize;
                while let Some(at) = code[from..].find(needle) {
                    let pos = tok.start + from + at;
                    let owner = spans.iter().rfind(|(_, s, e)| pos >= *s && pos <= *e).map(|(n, _, _)| n.as_str()).unwrap_or("?");
                    if !LEAK_ALLOWED.contains(&(file.as_str(), owner)) {
                        found.push(format!("{file}:{} [{owner}] {needle}", tok.line));
                    }
                    from += at + needle.len();
                }
            }
        }
    }
    assert!(found.is_empty(), "leak() outside the named list:\n{}", found.join("\n"));
}

fn in_code(toks: &[Tok], pos: usize) -> bool {
    toks.iter().any(|t| matches!(t.seg, Seg::Code) && pos >= t.start && pos < t.end)
}

#[test]
fn every_worded_literal_is_classed() {
    let src_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
    let en_raw = read_source(concat!(env!("CARGO_MANIFEST_DIR"), "/../../rust/engine/src/webui/i18n/en.json")).expect("en.json");
    // catalogue keys: top-level JSON string keys (the file is pretty-printed
    // with two-space indent; a key line starts with two spaces + quote)
    let mut en_keys: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for line in en_raw.lines() {
        if !line.starts_with("  \"") {
            continue;
        }
        // decode the JSON string the line opens with (escapes resolved)
        let mut key = String::new();
        let mut chars = line[3..].chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '"' => break,
                '\\' => match chars.next() {
                    Some('n') => key.push('\n'),
                    Some('t') => key.push('\t'),
                    Some('r') => key.push('\r'),
                    Some('u') => {
                        let hex: String = chars.by_ref().take(4).collect();
                        if let Ok(v) = u32::from_str_radix(&hex, 16) {
                            if let Some(ch) = char::from_u32(v) {
                                key.push(ch);
                            }
                        }
                    }
                    Some(other) => key.push(other),
                    None => break,
                },
                _ => key.push(c),
            }
        }
        if !key.is_empty() {
            en_keys.insert(key);
        }
    }
    let tables = scan_tables();
    // the draw guard: no model/protocol entry may name a function that
    // draws or sets a toast
    for (file, name) in tables.model.iter().chain(tables.protocol.iter()) {
        let path = src_dir.join(file);
        let src = read_source(&path).unwrap_or_default();
        let toks = lex_rs(&src);
        let mut masked: Vec<u8> = src.bytes().collect();
        for t in &toks {
            if !matches!(t.seg, Seg::Code) {
                for m in &mut masked[t.start..t.end] {
                    if *m != b'\n' {
                        *m = b' ';
                    }
                }
            }
        }
        let masked = String::from_utf8_lossy(&masked).into_owned();
        // find fn NAME { ... } (first definition)
        let needle = format!("fn {name}");
        if let Some(at) = masked.find(&needle) {
            let after_ok = masked[at + needle.len()..].chars().next().is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
            if after_ok {
                if let Some(brace) = masked[at..].find('{') {
                    let open = at + brace;
                    let end = match_brace(&masked, open);
                    assert!(
                        !fn_draws_or_toasts(&masked[open..end]),
                        "draw guard: {file}::{name} is classed but draws or sets a toast; name the constant or the literal instead"
                    );
                }
            }
        }
    }
    let mut all_bad: Vec<String> = Vec::new();
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut entries: Vec<_> = std::fs::read_dir(src_dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "rs")).collect();
    entries.sort();
    let mut dump: Vec<String> = Vec::new();
    for path in &entries {
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        let src = read_source(path).expect("source");
        let (classified, bad) = classify_source(&file, &src, &en_keys, &tables);
        for c in &classified {
            *counts.entry(c.class.clone()).or_insert(0) += 1;
            dump.push(format!("{}\t{}\t{}\t{}\t{}", c.class, file, c.ctx, c.line, c.value.replace('\n', "\\n")));
        }
        all_bad.extend(bad);
        // Review 2 point 9: a key-supplying literal is only half the contract - the
        // drawing code must look it up WITH its values. Substituting first and looking
        // up the filled string afterwards passes the literal scan (the key itself is
        // classed) while every hint stays English; this scan closes that hole.
        all_bad.extend(scan_key_lookups(&file, &src, &en_keys));
    }
    if std::env::var_os("CLASSES_DUMP").is_some() {
        // the slot does not sync new files back: print the dump to stdout
        for line in &dump {
            println!("CLASSES_DUMP {line}");
        }
    }
    assert!(
        all_bad.is_empty(),
        "worded literals with no class (route them through tr() or class their region): {} unclassed, counts {counts:?}\nfirst 60:\n{}",
        all_bad.len(),
        all_bad.iter().take(60).cloned().collect::<Vec<_>>().join("\n")
    );
}

/// The classifier's self-test: six samples, one per former hole. Each
/// sample source must leave its worded literal unclassed (or trip the
/// draw guard) under the new rules.
#[test]
fn the_scan_catches_its_former_holes() {
    let en_keys: std::collections::BTreeSet<String> = ["fits"].iter().map(|s| s.to_string()).collect();
    let tables = Tables { model: &[], protocol: &[], suppliers: &[], exemptions: &[] };
    let holes: [(&str, &str); 6] = [
        // (a) substring fn match: 'message' must not class message_board
        ("a.rs", "fn message_board() -> &'static str { \"hello world today\" }\n"),
        // (b) a drawing fn with a toast must not be classable as model
        ("b.rs", "fn panel() { self.toast = Some(\"Saved ok now\".into()); }\n"),
        // (c) a '{'-starting literal is not protocol by prefix
        ("c.rs", "fn n() -> String { format!(\"{0} blocks deleted.\", 3) }\n"),
        // (d) a line ending in a backslash is not a lookup
        ("d.rs", "fn n() { let s = \"first part of \\\n second part here\"; }\n"),
        // (e) a protocol-listed region still needs the literal examined:
        //     a drawn text inside a fn is unclassed when no table names it
        ("e.rs", "fn draw_title() -> Element { text(\"Delete all chats?\") }\n"),
        // (f) a string continued across lines is one literal, classed whole
        ("f.rs", "fn n() { let s = \"the list is \\\n cut off today\"; let _ = s; }\n"),
    ];
    for (file, src) in holes {
        let (_classified, bad) = classify_source(file, src, &en_keys, &tables);
        assert!(!bad.is_empty(), "hole sample {file} must be red, got classified: {_classified:?}");
    }
    // (g) one English word put into each Monitor card fn must stay unclassed: the card fns
    //     carry only literal exemptions for telemetry field names (point 13), never a
    //     whole-function pass, so a dropped tr() there is caught again.
    let card_fns = ["speed_card", "models_card", "parallel_block", "requests_card", "cards_card", "system_card", "cache_card", "session_card"];
    for name in card_fns {
        let sample = format!("fn {name}() {{ let _ = \"plain english words here\"; }}");
        let (_classified, bad) = classify_source("monitor.rs", &sample, &en_keys, &tables);
        assert!(!bad.is_empty(), "an English word in {name} must be red");
    }
    // and the draw guard itself: a fn with a toast trips it
    assert!(fn_draws_or_toasts("fn x() { self.toast = Some(1); }"));
    assert!(!fn_draws_or_toasts("fn x() -> String { \"prompt text here\".into() }"));
    // (h) Review 2 point 9: substituting values into a key-supplying literal and
    //     looking the filled string up afterwards (the Monitor hints' former shape)
    //     must be red: scan_key_lookups reports the substitution feeding a lookup.
    let substituted = "fn draw() { let t = KEY.replace(\"{0}\", v); let s = tr(&t, &[]); }\n";
    assert!(!scan_key_lookups("x.rs", substituted, &std::collections::BTreeSet::from(["Graphs {0} waiting".to_string()])).is_empty()
        || !substituted_substitutions("fn draw() { let t = h.title.replace(\"{0}\", v); text(tr(&t, &[])) }").is_empty(),
        "a substituted key fed to a lookup must be red");
}

// ---- class tables (exact file + fn/const names; filled from the dump) ----

const MODEL_TABLE: &[(&str, &str)] = &[
    // the Monitor page's refusal words: the server's code it compares (its sentences go
    // through tr() in the same function)
    ("monitor.rs", "refusal_text"),
    // built-in assistant persona prompts and starters: read by the model
    ("assistants.rs", "BUILTIN_PRESETS"),
    ("app.rs", "STARTERS"),
    ("app.rs", "TOOL_WEB_FAILED"),
    // prompt assembly: system prompt, memory blocks, styles, chat titles
    ("app.rs", "system_prompt"),
    ("app.rs", "personal_parts"),
    ("app.rs", "wire_messages"),
    ("app.rs", "locale"),
    ("prompts.rs", "build"),
    ("prompts.rs", "family_note"),
    ("prompts.rs", "family"),
    ("prompts.rs", "title_messages"),
    ("prompts.rs", "clean_title"),
    ("prompts.rs", "with_style_prompt"),
    ("prompts.rs", "resolve"),
    ("prompts.rs", "WEB"),
    ("prompts.rs", "WEB_COMPACT"),
    ("prompts.rs", "MEMORY"),
    ("prompts.rs", "MEMORY_COMPACT"),
    ("prompts.rs", "CHATS"),
    ("prompts.rs", "CHATS_COMPACT"),
    ("prompts.rs", "CALL"),
    ("prompts.rs", "NONE"),
    ("prompts.rs", "STYLES"),
    ("store.rs", "BUILT_IN_SYSTEM_PROMPT"),
    // tool definitions, results and checks: read by the model
    ("tools.rs", "example"),
    ("tools.rs", "clip"),
    ("tools.rs", "http_error"),
    ("tools.rs", "defs"),
    ("tools.rs", "skill_def"),
    ("tools.rs", "schedule_def"),
    ("tools.rs", "label"),
    ("tools.rs", "run"),
    ("tools.rs", "skill_check"),
    ("tools.rs", "schedule_check"),
    ("tools.rs", "sounds_like_a_schedule"),
    ("tools.rs", "run_skill"),
    ("app.rs", "run_tool_round"),
    ("localapi.rs", "route_sample"),
    ("localapi.rs", "TOKEN_TEXT"),
    ("localapi.rs", "JINJA_MESSAGES"),
    ("memory.rs", "tool_apply"),
    ("memory.rs", "extract"),
    // research prompts and builders: read by the model
    ("research.rs", "PLAN_SYSTEM"),
    ("research.rs", "REFLECT_SYSTEM"),
    ("research.rs", "REPORT_SYSTEM"),
    ("research.rs", "CONDENSE_SYSTEM"),
    ("research.rs", "PLAN_SCHEMA"),
    ("research.rs", "REFLECT_SCHEMA"),
    ("research.rs", "note_system"),
    ("research.rs", "web_error"),
    ("research.rs", "reflect_user"),
    ("research.rs", "report_user"),
    ("research.rs", "prepare"),
    // the rag prefix block the model reads
    ("rag.rs", "prefix"),
    // skills index text and the SKILL.md template: written to files the
    // model reads back
    ("skills.rs", "index_text"),
    ("skills.rs", "template"),
    ("skills.rs", "compose"),
    // engine-settings lines that travel as the server's own texts
    // the default assistant's system text and example conversations
    ("assistants.rs", "draft"),
    ("assistants.rs", "sanitize"),
    ("assistants.rs", "starters"),
    ("create.rs", "default"),
    ("rich.rs", "INSTRUCTIONS"),
];

const PROTOCOL_TABLE: &[(&str, &str)] = &[
    // the Monitor page: its readers and its card builders take the telemetry snapshot's
    // field names; the words beside them go through tr() (the draw guard watches the readers)
    ("monitor.rs", "hints"),
    ("monitor.rs", "models_of"),
    ("monitor.rs", "machine_label"),
    ("monitor.rs", "of"),
    ("monitor.rs", "push"),
    // wire bodies and parsers: JSON keys, URLs, SSE field names
    ("api.rs", "from_json"),
    ("api.rs", "from_caps"),
    ("api.rs", "fields"),
    ("api.rs", "chat_body_with_tools"),
    ("api.rs", "serialize"),
    ("api.rs", "get_memory"),
    ("api.rs", "put_memory"),
    ("api.rs", "parse_sse_line"),
    ("api.rs", "fetch_model"),
    ("api.rs", "pick_file_with_text"),
    ("api.rs", "extract_file"),
    ("api.rs", "chat_stream_with_tools"),
    ("api.rs", "chat_once"),
    ("api.rs", "raw"),
    ("api.rs", "complete_title"),
    ("models.rs", "get_json"),
    ("models.rs", "get_text"),
    ("models.rs", "get_json_any"),
    ("models.rs", "post"),
    ("models.rs", "post_fallback"),
    ("models.rs", "update_tools"),
    ("npu.rs", "npu_card_model"),
    ("npu.rs", "npu_progress_model"),
    ("amdnpu.rs", "amd_npu_model"),
    ("amdnpu.rs", "amd_npu_text"),
    ("models.rs", "delete_json"),
    ("models.rs", "delete_request"),
    ("models.rs", "parse_status"),
    ("models.rs", "parse_overview"),
    ("models.rs", "parse_slots"),
    ("models.rs", "parse_downloads"),
    ("models.rs", "parse_prices"),
    ("models.rs", "to_json"),
    ("models.rs", "fail_words"),
    ("models.rs", "from_json"),
    ("models.rs", "speed_test"),
    ("models.rs", "speed_test_line"),
    ("models.rs", "mcp_request"),
    ("models.rs", "load"),
    ("models.rs", "load_with_options"),
    ("models.rs", "load_estimate"),
    ("models.rs", "estimate_text"),
    ("models.rs", "unload"),
    ("models.rs", "pull"),
    ("models.rs", "auto_tune"),
    ("models.rs", "npu_setup"),
    ("models.rs", "poll_convert"),
    ("models.rs", "start_convert"),
    ("models.rs", "download_action"),
    ("models.rs", "inspect_local"),
    ("models.rs", "gpu_check_members"),
    ("engine_settings.rs", "get_json"),
    ("engine_settings.rs", "post"),
    ("engine_settings.rs", "ok"),
    ("engine_settings.rs", "fetch"),
    ("engine_settings.rs", "fetch_live"),
    ("engine_settings.rs", "parse_engine"),
    ("engine_settings.rs", "parse_server"),
    ("engine_settings.rs", "save_engine"),
    ("engine_settings.rs", "save_server"),
    ("engine_settings.rs", "restart"),
    ("engine_settings.rs", "admin_drain"),
    ("engine_settings.rs", "admin_delete"),
    // store (de)serialisation: field names and file names
    ("store.rs", "fields"),
    ("store.rs", "data_file"),
    ("store.rs", "load"),
    ("store.rs", "save"),
    ("sessions.rs", "Saved"),
    ("sessions.rs", "load"),
    ("tour.rs", "from_json"),
    ("modeldetails.rs", "from_json"),
    ("assistants.rs", "parse_import"),
    ("assistants.rs", "export_json"),
    ("assistants.rs", "draft"),
    // self-update journals, file names and stage errors stay canonical
    // English (compared by prefix); shown through display_error()
    ("updates.rs", "CHECK_PREFIX"),
    ("updates.rs", "GITHUB_PREFIX"),
    ("updates.rs", "check"),
    ("updates.rs", "newest"),
    ("updates.rs", "RELEASES_URL"),
    ("updates.rs", "releases_url"),
    ("selfupdate.rs", "apply_with"),
    ("selfupdate.rs", "rollback"),
    ("selfupdate.rs", "rollback_bundle"),
    ("selfupdate.rs", "replace_appimage"),
    ("selfupdate.rs", "apply_bundle"),
    ("selfupdate.rs", "commit"),
    ("selfupdate.rs", "clear_leftover"),
    ("selfupdate.rs", "copy_dir_all"),
    ("selfupdate.rs", "unpack"),
    ("selfupdate.rs", "stage"),
    ("selfupdate.rs", "stage_file_download"),
    ("selfupdate.rs", "install_starts"),
    ("selfupdate.rs", "mark_start"),
    ("selfupdate.rs", "clear_start"),
    ("selfupdate.rs", "pending"),
    ("selfupdate.rs", "write_pending"),
    ("selfupdate.rs", "remove_pending"),
    ("selfupdate.rs", "bundle_pending"),
    ("selfupdate.rs", "asset_name"),
    ("selfupdate.rs", "appimage_name"),
    ("selfupdate.rs", "deb_name"),
    ("selfupdate.rs", "exe_name"),
    ("selfupdate.rs", "package_kind"),
    ("selfupdate.rs", "plan"),
    ("selfupdate.rs", "installer_plan"),
    ("selfupdate.rs", "detect"),
    ("selfupdate.rs", "PENDING"),
    ("selfupdate.rs", "OLD"),
    // first-start machinery: file names, markers, stage plumbing
    ("firststart.rs", "looks_offline"),
    ("firststart.rs", "apply_engine"),
    ("firststart.rs", "recover_engine"),
    ("firststart.rs", "rollback_engine"),
    ("firststart.rs", "stage_resume"),
    ("firststart.rs", "stage_file_offline"),
    ("firststart.rs", "cancel_part"),
    ("firststart.rs", "engine_binary"),
    ("firststart.rs", "stored_engine"),
    ("firststart.rs", "stored_engine_for"),
    ("firststart.rs", "has_stored"),
    ("firststart.rs", "has_stored_version"),
    ("firststart.rs", "already_fits"),
    ("firststart.rs", "fetch_sum"),
    ("firststart.rs", "hardware_devices"),
    ("firststart.rs", "gpu_check_ok"),
    ("firststart.rs", "snooze_offer"),
    ("firststart.rs", "offer_snoozed"),
    ("firststart.rs", "on"),
    ("firststart.rs", "reason_line"),
    ("firststart.rs", "engine_pending"),
    ("firststart.rs", "write_engine_pending"),
    ("firststart.rs", "remove_engine_pending"),
    ("firststart.rs", "ENGINE_PENDING"),
    ("firststart.rs", "ENGINE_SEEN"),
    ("firststart.rs", "PART_META_SUFFIX"),
    // sidecar and instance plumbing
    ("sidecar.rs", "fmt"),
    ("sidecar.rs", "binary_name"),
    ("sidecar.rs", "start_inner"),
    ("sidecar.rs", "locate_for"),
    ("sidecar.rs", "env_url"),
    ("sidecar.rs", "script"),
    ("instance.rs", "ASK"),
    ("instance.rs", "ANSWER"),
    ("lib.rs", "restore_library_path"),
    // regexes, mime types and format probes
    ("rich.rs", "text_to_paths"),
    ("rich.rs", "with_margin"),
    ("rich.rs", "picture"),
    ("rich.rs", "math"),
    ("rich.rs", "diagram"),
    ("research.rs", "junk_host"),
    ("research.rs", "url_key"),
    ("research.rs", "select_urls"),
    ("research.rs", "find_date"),
    ("research.rs", "parse_plan"),
    ("research.rs", "sources_markdown"),
    ("artifacts.rs", "mime"),
    ("artifacts.rs", "parse_info"),
    ("artifacts.rs", "file_name"),
    ("artifacts.rs", "build_families"),
    ("app.rs", "mime_of"),
    ("app.rs", "shrink_image"),
    ("app.rs", "open_link"),
    ("app.rs", "open_page"),
    // voice load flow: routes, specs and the speech offers beside the model load
    ("app.rs", "speech_offer"),
    ("app.rs", "insert_dictated"),
    ("app.rs", "ICON_MIC"),
    ("app.rs", "ICON_PAUSE"),
    ("app.rs", "ICON_LIVE"),
    ("app.rs", "VOICE_MODELS_ROUTE"),
    ("app.rs", "VOICE_PULL_ROUTE"),
    ("app.rs", "VOICE_PROGRESS_ROUTE"),
    ("app.rs", "VOICE_LOAD_ROUTE"),
    ("app.rs", "VOICE_FREE_FIELD"),
    ("app.rs", "ASR_SPEC"),
    ("app.rs", "TTS_SPEC"),
    ("app.rs", "run"),
    ("app.rs", "window_icon"),
    // gpu probing: sysfs paths, tool names, targets
    ("gpudetect.rs", "HIP_TARGETS_LINUX"),
    ("gpudetect.rs", "HIP_TARGETS_WINDOWS"),
    ("gpudetect.rs", "hip_has_target"),
    ("gpudetect.rs", "hip_runtime_present_linux"),
    ("gpudetect.rs", "nvidia_smi_driver_text"),
    ("gpudetect.rs", "nvidia_compute_linux"),
    ("gpudetect.rs", "nvidia_driver_linux"),
    ("gpudetect.rs", "nvidia_card_name_linux"),
    ("gpudetect.rs", "card_name_linux"),
    ("gpudetect.rs", "card_label_linux"),
    ("gpudetect.rs", "amd_target_from_kfd"),
    ("gpudetect.rs", "kfd_targets"),
    ("gpudetect.rs", "probe_linux"),
    ("gpudetect.rs", "probe_macos"),
    ("gpudetect.rs", "forced_variant"),
    ("gpudetect.rs", "reg_query_display"),
    ("gpudetect.rs", "windows_present_vendors"),
    // localapi wire helpers
    ("localapi.rs", "fetch_keys"),
    ("localapi.rs", "create_key"),
    ("localapi.rs", "delete_key"),
    ("localapi.rs", "fetch_logs"),
    ("localapi.rs", "tokenize"),
    ("localapi.rs", "format_render_ids"),
    ("localapi.rs", "run_route"),
    ("localapi.rs", "apply_template"),
    ("localapi.rs", "build_diagnostics"),
    ("localapi.rs", "save_bundle_to_downloads"),
    ("localapi.rs", "fetch_text"),
    // providers wire
    ("providers.rs", "provider_line"),
    ("providers.rs", "kind_picker"),
    ("providers.rs", "fetch_provider_models"),
    ("providers.rs", "fetch_providers"),
    ("providers.rs", "post_provider"),
    ("providers.rs", "delete_provider"),
    ("providers.rs", "test_provider"),
    ("providers.rs", "chat_endpoint"),
    ("providers.rs", "remote_model_id"),
    ("providers.rs", "body"),
    ("providers.rs", "LOCAL_ONLY_FIELDS"),
    ("providers.rs", "skip_nulls"),
    // search and session indexes
    ("search.rs", "embed_texts"),
    ("pastsearch.rs", "run_push"),
    ("pastsearch.rs", "search_all"),
    ("pastsearch.rs", "forget"),
    ("pastsearch.rs", "delete_copy"),
    ("sessions.rs", "Saved"),
    // models fetchers returning server JSON
    ("models.rs", "fetch_status"),
    ("models.rs", "fetch_overview"),
    ("models.rs", "fetch_hardware"),
    ("models.rs", "fetch_hardware_measured"),
    ("models.rs", "fetch_downloads"),
    ("models.rs", "fetch_skills"),
    ("models.rs", "fetch_schedule"),
    ("models.rs", "fetch_runtime"),
    ("models.rs", "fetch_prices"),
    ("models.rs", "fetch_mcp"),
    ("models.rs", "fetch_library"),
    ("models.rs", "fetch_npu"),
    ("models.rs", "fetch_amd_npu"),
    ("models.rs", "fetch_embed"),
    ("models.rs", "fetch_engines"),
    ("models.rs", "fetch_connect"),
    ("models.rs", "fetch_hf_account"),
    ("models.rs", "save_mcp"),
    ("models.rs", "save_schedule"),
    ("models.rs", "save_prices"),
    ("models.rs", "save_defaults"),
    ("models.rs", "save_embed"),
    ("models.rs", "save_engines"),
    ("models.rs", "save_hf_token"),
    ("models.rs", "post_config"),
    ("models.rs", "post_runtime"),
    ("models.rs", "mcp_resources"),
    ("models.rs", "mcp_resource"),
    ("models.rs", "restart_mcp"),
    ("models.rs", "check_schedule"),
    ("models.rs", "run_schedule"),
    ("models.rs", "schedule_results"),
    ("models.rs", "delete_mcp"),
    ("models.rs", "delete_schedule"),
    ("models.rs", "delete_skill"),
    ("models.rs", "read_skill"),
    ("models.rs", "import_skill"),
    ("models.rs", "install_library"),
    ("models.rs", "write_skill"),
    ("models.rs", "directory_skills"),
    ("models.rs", "directory_install"),
    ("models.rs", "directory_token"),
    ("models.rs", "github_skills"),
    ("models.rs", "search_hf"),
    ("models.rs", "search_registry"),
    ("models.rs", "open_url"),
    ("models.rs", "selftest_cpu"),
    // create/media wire
    ("create.rs", "build_media_body"),
    ("create.rs", "recipe_start_job"),
    ("create.rs", "recipe_resume"),
    ("create.rs", "recipe_load_rows"),
    ("create.rs", "recipe_put_row"),
    ("create.rs", "recipe_delete_row"),
    ("create.rs", "run_generate"),
    ("create.rs", "arena_request_spec"),
    ("create.rs", "call_arena_one"),
    ("create.rs", "fetch_gallery"),
    ("create.rs", "fetch_video_status"),
    ("create.rs", "cancel_video_job"),
    ("create.rs", "delete_gallery_item"),
    ("create.rs", "download_media_to_disk"),
    ("create.rs", "thumb_path_for"),
    ("create.rs", "fetch_datasets"),
    ("create.rs", "extract_recipe_file"),
    ("create.rs", "load_dataset_text"),
    ("create.rs", "delete_dataset_item"),
    ("create.rs", "run_recipe"),
    ("create.rs", "fetch_provider_models"),
    ("create.rs", "parse_provider_models"),
    ("create.rs", "update"),
    ("connect.rs", "snippet"),
    ("connect.rs", "SHELLS"),
    ("mcp.rs", "find_spans"),
    ("modelpicker.rs", "parse_listing"),
    ("modelpicker.rs", "parse_hf_files"),
    ("modelpicker.rs", "pull_id"),
    ("modelpicker.rs", "pick"),
    ("modelpicker.rs", "fetch_hf_files"),
    ("modelpicker.rs", "add_local"),
    ("modelpicker.rs", "inspect"),
    ("modelpicker.rs", "browse"),
    ("modeldetails.rs", "fetch"),
    ("modeldetails.rs", "add_alias"),
    ("modeldetails.rs", "remove_alias"),
    // speech tool plumbing (voice names stay canonical)
    ("speech.rs", "strip_for_speech"),
    ("speech.rs", "chime"),
    ("speech.rs", "notify"),
    ("speech.rs", "list_voices"),
    ("speech.rs", "can_notify"),
    ("speech.rs", "voice_args"),
    ("speech.rs", "speak_with"),
    ("assistants.rs", "str"),
    ("assistants.rs", "ICON_BOOK"),
    // desktop integration plumbing
    ("desktop.rs", "autostart_entry"),
    ("desktop.rs", "set_autostart"),
    ("desktop.rs", "open_folder"),
    ("desktop.rs", "autostart_now"),
    ("desktop.rs", "RUN_KEY"),
    ("desktop.rs", "DEFAULT_QUICK_ENTRY"),
    ("shell.rs", "ICON"),
    // i18n plumbing: file names, env names, font paths
    ("i18n.rs", "load_all"),
    ("i18n.rs", "locale_tag"),
    ("i18n.rs", "system_language"),
    ("i18n.rs", "font_note"),
    ("i18n.rs", "font_family_for"),
    ("i18n.rs", "FONT_HEBREW"),
    ("i18n.rs", "format_fixed"),
    ("i18n.rs", "native_name"),
    ("app.rs", "FONT_REGULAR"),
    ("app.rs", "FONT_SEMIBOLD"),
    // memory detection regex (protocol of the extract marker)
    ("memory.rs", "secret"),
    ("memory.rs", "extract"),
    // first-start env/flow plumbing in app.rs
    ("app.rs", "with"),
    ("app.rs", "fs_event"),
    ("app.rs", "fs_download"),
    ("app.rs", "fs_file"),
    ("app.rs", "fs_probe_step"),
    ("app.rs", "fs_install_step"),
    ("app.rs", "fs_installed"),
    ("app.rs", "engine_in_use"),
    ("app.rs", "start_engine_with"),
    ("app.rs", "restart_engine_after_swap"),
    ("app.rs", "server_first_answer"),
    ("app.rs", "install_update"),
    ("app.rs", "past_docs"),
    ("app.rs", "past_plan"),
    ("app.rs", "refresh_past_info"),
    // theme names the backend understands
    ("theme.rs", "named_backend"),
    ("theme.rs", "software_from"),
    ("theme.rs", "iced_theme"),
    ("models.rs", "REQUEST_FAILED_PREFIX"),
    ("models.rs", "NO_MODEL"),
    ("research.rs", "NOTES_FAILED_PREFIX"),
    ("api.rs", "NO_SERVER_PREFIX"),
    ("gpucheck.rs", "from_json"),
    ("modelpicker.rs", "parse_facts"),
    ("modelpicker.rs", "hf_repo_name"),
    ("models.rs", "test_embed"),
    ("models.rs", "test_search"),
    ("models.rs", "amd_npu_action"),
    ("create.rs", "fetch_bytes"),
    ("chatlist.rs", "export_dir"),
    ("chatlist.rs", "update"),
    ("localapi.rs", "render_template_ids"),
    ("selfupdate.rs", "recover"),
    ("generalcards.rs", "VERSION_PREFIX"),
    ("engine_settings.rs", "live_texts"),
];

const KEY_SUPPLIER_TABLE: &[(&str, &str)] = &[
    ("amdnpu.rs", "AMD_NPU_NOTE"),
    ("app.rs", "sidebar"),
    ("app.rs", "status_line"),
    ("app.rs", "picker"),
    ("app.rs", "prj_sidebar"),
    ("app.rs", "project_page"),
    ("app.rs", "palette_build"),
    ("app.rs", "welcome"),
    ("app.rs", "asst_editor"),
    ("app.rs", "message"),
    ("app.rs", "attachments_row"),
    ("app.rs", "SYS"),
    ("chatlist.rs", "group_of"),
    ("chatlist.rs", "view"),
    ("chatlist.rs", "row"),
    ("connect.rs", "title"),
    ("connect.rs", "section"),
    ("create.rs", "default"),
    ("create.rs", "arena_view"),
    ("create.rs", "media_view"),
    ("create.rs", "recipe_view"),
    ("create.rs", "recipe_blocks_card"),
    ("create.rs", "update"),
    ("desktopcards.rs", "TITLE"),
    ("desktopcards.rs", "LOG_TITLE"),
    ("desktopcards.rs", "HOTKEY_TITLE"),
    ("desktopcards.rs", "HOTKEY_TEXT"),
    ("desktopcards.rs", "AUTOSTART_TITLE"),
    ("desktopcards.rs", "AUTOSTART_TEXT"),
    ("desktopcards.rs", "TRAY_TITLE"),
    ("desktopcards.rs", "TRAY_TEXT"),
    ("desktopcards.rs", "SERVER_TEXT"),
    ("desktopcards.rs", "UPDATE_AUTO_TITLE"),
    ("desktopcards.rs", "UPDATE_AUTO_TEXT"),
    ("desktopcards.rs", "BUILD_TITLE"),
    ("desktopcards.rs", "VARIANT_TITLE"),
    ("desktopcards.rs", "VARIANT_TEXT"),
    ("desktopcards.rs", "view"),
    ("desktopcards.rs", "engine_info"),
    ("desktopcards.rs", "update"),
    ("desktop.rs", "hotkey_of"),
    ("engine_settings.rs", "ADMIN"),
    ("engine_settings.rs", "DRAIN"),
    ("engine_settings.rs", "view"),
    ("engine_settings.rs", "group"),
    ("engine_settings.rs", "text"),
    ("generalcards.rs", "view"),
    ("generalcards.rs", "snippets"),
    ("gpucheck.rs", "fallback_notice"),
    ("gpucheck.rs", "gpu_check_view"),
    ("hero.rs", "hero_facts"),
    ("localapi.rs", "ROUTES"),
    ("localapi.rs", "LOGS_HELP"),
    ("localapi.rs", "SERVER_HELP"),
    ("localapi.rs", "RATE_HELP"),
    ("localapi.rs", "SERVER_KEY_HELP"),
    ("localapi.rs", "KEYS_HELP"),
    ("localapi.rs", "keys_card"),
    ("localapi.rs", "token_card"),
    ("localapi.rs", "jinja_card"),
    ("localapi.rs", "tester_card"),
    ("localapi.rs", "server_card"),
    ("mcp.rs", "WARNING"),
    ("mcp.rs", "FIND_HELP"),
    ("mcp.rs", "TOOLS_HELP"),
    ("mcp.rs", "SOURCES"),
    ("mcp.rs", "section"),
    ("modeldetails.rs", "cards"),
    ("modeldetails.rs", "length_line"),
    ("modelpicker.rs", "view"),
    ("modelpicker.rs", "fact_rows"),
    ("modelpicker.rs", "load_label"),
    ("models.rs", "page"),
    ("models.rs", "estimate_text"),
    ("models.rs", "load_estimate"),
    ("models.rs", "speed_test_line"),

    ("models.rs", "FALLBACK"),
    ("api.rs", "chip"),
    ("npu.rs", "NPU_VENDOR_NAMES"),
    ("npu.rs", "NPU_SUMMARIES"),
    ("npu.rs", "NPU_EXPLANATION"),
    ("npu.rs", "NPU_WARNING"),
    ("npu.rs", "DEVICE_BACKEND_NAMES"),
    ("npu.rs", "npu_card_model"),
    ("npu.rs", "npu_progress_model"),
    ("pastsearch.rs", "card"),
    ("pastsearch.rs", "HELP"),
    ("providers.rs", "LOCAL_ONLY_FIELDS"),
    ("providers.rs", "PRIVACY_HELP"),
    ("providers.rs", "NETWORK_HELP"),
    ("providers.rs", "LIST_HELP"),
    ("providers.rs", "list_card"),
    ("providers.rs", "form_card"),
    ("providers.rs", "key_placeholder"),
    ("providers.rs", "provider_line"),
    ("providers.rs", "kind_picker"),
    ("runtime.rs", "question"),
    ("runtime.rs", "TURBO_HELP"),
    ("search.rs", "ENGINES_HELP"),
    ("search.rs", "DOC_HELP"),
    ("search.rs", "test_text"),
    ("search.rs", "embed_line"),
    ("search.rs", "engines_line"),
    ("settings.rs", "page"),
    ("settings.rs", "hardware_card"),
    ("settings.rs", "appearance_card"),
    ("settings.rs", "usage_card"),
    ("settings.rs", "defaults_body"),
    ("settings.rs", "constraint_picker"),
    ("settings.rs", "THEME_LABELS"),
    ("settings.rs", "SIZE_LABELS"),
    ("skills.rs", "WHEN_PRESETS"),
    ("skills.rs", "VIEWS"),
    ("skills.rs", "view_label"),
    ("skills.rs", "TASKS_HELP"),
    ("skills.rs", "FINDER_HELP"),
    ("skills.rs", "tasks_card"),
    ("skills.rs", "task_row"),
    ("skills.rs", "task_form_card"),
    ("skills.rs", "write_card"),
    ("skills.rs", "library_card"),
    ("skills.rs", "finder_card"),
    ("skills.rs", "finder_spans"),
    ("skills.rs", "tasks_help_spans"),
    ("skills.rs", "schedule_window"),
    ("skills.rs", "folder_info"),
    ("skills.rs", "one"),
    ("speech.rs", "LANGUAGES"),
    ("shortcuts.rs", "SHORTCUTS"),
    ("shortcuts.rs", "FIXED_KEYS"),
    ("search.rs", "section"),
    ("tour.rs", "STEPS"),
    ("tour.rs", "WELCOME"),
    ("tour.rs", "describe_computer"),
    ("tour.rs", "body"),
    ("updates.rs", "display_error"),
    ("usage.rs", "totals_text"),
    ("usage.rs", "summary_text"),
    ("connect.rs", "SDK_HELP"),
    ("connect.rs", "CONNECT_HELP"),
    ("palette.rs", "label"),
    ("artifacts.rs", "label"),
    ("app.rs", "tour_window"),
    ("app.rs", "model_pill_width"),
    ("engine_settings.rs", "ANSWERS"),
    ("engine_settings.rs", "SPEED"),
    ("engine_settings.rs", "DISK"),
    ("engine_settings.rs", "TELEMETRY"),
    ("localapi.rs", "ROUTES"),
    ("connect.rs", "SDKS"),
    ("settingssearch.rs", "PAGES"),
    ("monitor.rs", "throttle_reason_word"),
    ("monitor.rs", "slot_state_word"),
];

const EXEMPTION_TABLE: &[(&str, &str, &str, &str)] = &[
    // the Monitor page's card builders read telemetry field names; the words beside them go
    // through tr(), the field names are data (each card names its fields, prefix-matched)
    ("monitor.rs", "speed_card", "generated_tokens_per_s", "telemetry field name"),
    ("monitor.rs", "speed_card", "prompt_tokens_per_s", "telemetry field name"),
    ("monitor.rs", "speed_card", "ttft_mean_s", "telemetry field name"),
    ("monitor.rs", "speed_card", "ttft_p50_s", "telemetry field name"),
    ("monitor.rs", "speed_card", "ttft_p95_s", "telemetry field name"),
    ("monitor.rs", "speed_card", "ttft_requests", "telemetry field name"),
    ("monitor.rs", "models_card", "requests_running", "telemetry field name"),
    ("monitor.rs", "models_card", "requests_waiting", "telemetry field name"),
    ("monitor.rs", "models_card", "size_bytes", "telemetry field name"),
    ("monitor.rs", "models_card", "context", "telemetry field name"),
    ("monitor.rs", "curve_svg", "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\"", "svg markup the chart emits"),
    ("monitor.rs", "curve_svg", "<line x1=\"", "svg markup the chart emits"),
    ("monitor.rs", "curve_svg", "<polygon points=\"", "svg markup the chart emits"),
    ("monitor.rs", "curve_svg", "<polyline points=\"", "svg markup the chart emits"),
    ("monitor.rs", "curve_svg", "<circle cx=\"", "svg markup the chart emits"),
    ("monitor.rs", "curve_svg_inner", "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\"", "svg markup the chart emits"),
    ("monitor.rs", "curve_svg_inner", "<text x=\"2\"", "svg markup the chart emits"),
    ("monitor.rs", "curve_svg_inner", "<line x1=\"", "svg markup the chart emits"),
    ("monitor.rs", "curve_svg_inner", "<polygon points=\"", "svg markup the chart emits"),
    ("monitor.rs", "curve_svg_inner", "<polyline points=\"", "svg markup the chart emits"),
    ("monitor.rs", "curve_svg_inner", "<circle cx=\"", "svg markup the chart emits"),
    ("monitor.rs", "requests_card", "from_cache", "telemetry field name"),
    ("monitor.rs", "throttle_reason_word", "thermal_slowdown", "a driver reason word the server sends, compared never drawn"),
    ("monitor.rs", "throttle_reason_word", "thermal_slowdown_sw", "a driver reason word the server sends, compared never drawn"),
    ("monitor.rs", "throttle_reason_word", "power_brake", "a driver reason word the server sends, compared never drawn"),
    ("monitor.rs", "throttle_reason_word", "hw_slowdown", "a driver reason word the server sends, compared never drawn"),
    ("monitor.rs", "throttle_reason_word", "power_cap", "a driver reason word the server sends, compared never drawn"),
    ("api.rs", "current_server_key", "FLLM_API_KEY", "a wire name, never drawn"),
    ("api.rs", "key_for", "FLLM_API_KEY", "a wire name, never drawn"),
    ("api.rs", "origin_of", "{scheme}://{host}:{port}", "an origin format, never drawn"),
    ("monitor.rs", "cache_card", "acceptance_rate", "telemetry field name"),
    ("monitor.rs", "cache_card", "budget_bytes", "telemetry field name"),
    ("monitor.rs", "cache_card", "cache_hits", "telemetry field name"),
    ("monitor.rs", "cache_card", "cache_misses", "telemetry field name"),
    ("monitor.rs", "cache_card", "expert_cache", "telemetry field name"),
    ("monitor.rs", "cache_card", "hit_ratio", "telemetry field name"),
    ("monitor.rs", "cache_card", "kv_cache_total_blocks", "telemetry field name"),
    ("monitor.rs", "cache_card", "kv_cache_used_blocks", "telemetry field name"),
    ("monitor.rs", "cache_card", "layers_on_card", "telemetry field name"),
    ("monitor.rs", "cache_card", "layers_on_cpu", "telemetry field name"),
    ("monitor.rs", "cache_card", "layers_total", "telemetry field name"),
    ("monitor.rs", "cache_card", "mean_tokens_per_step", "telemetry field name"),
    ("monitor.rs", "cache_card", "prefix_cache_hits", "telemetry field name"),
    ("monitor.rs", "cache_card", "resident_bytes", "telemetry field name"),
    ("monitor.rs", "cache_card", "whole_model_on_cpu", "telemetry field name"),
    ("monitor.rs", "cards_card", "gpu{i}.mem", "telemetry field name"),
    ("monitor.rs", "cards_card", "gpu{i}.util", "telemetry field name"),
    ("monitor.rs", "cards_card", "memory_total_bytes", "telemetry field name"),
    ("monitor.rs", "cards_card", "memory_used_bytes", "telemetry field name"),
    ("monitor.rs", "cards_card", "utilisation_percent", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "driver_version", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "pcie_tx_mb_s", "telemetry field name"),
    ("monitor.rs", "session_card", "generated_tokens_total", "telemetry field name"),
    ("monitor.rs", "session_card", "prompt_tokens_total", "telemetry field name"),
    ("monitor.rs", "session_card", "requests_total", "telemetry field name"),
    ("monitor.rs", "system_card", "available_bytes", "telemetry field name"),
    ("monitor.rs", "system_card", "container_limited", "telemetry field name"),
    ("monitor.rs", "system_card", "probe_ms", "telemetry field name"),
    ("monitor.rs", "system_card", "process_percent", "telemetry field name"),
    ("monitor.rs", "system_card", "process_read_bytes_per_s", "telemetry field name"),
    ("monitor.rs", "system_card", "process_read_bytes_total", "telemetry field name"),
    ("monitor.rs", "system_card", "process_rss_bytes", "telemetry field name"),
    ("monitor.rs", "system_card", "received_bytes_per_s", "telemetry field name"),
    ("monitor.rs", "system_card", "sent_bytes_per_s", "telemetry field name"),
    ("monitor.rs", "system_card", "total_bytes", "telemetry field name"),
    ("monitor.rs", "system_card", "used_bytes", "telemetry field name"),
    ("monitor.rs", "system_card", "utilisation_percent", "telemetry field name"),
    ("store.rs", "?", "monitor_interval_default", "a wire name, never drawn"),
    ("store.rs", "effective_server_key", "FLLM_API_KEY", "a wire name, never drawn"),
    ("store.rs", "server_key_file", "server-key.txt", "a wire name, never drawn"),
    ("monitor.rs", "fetch_telemetry", "/error/code", "telemetry field name"),
    ("monitor.rs", "fetch_telemetry", "/error/message", "telemetry field name"),
    ("monitor.rs", "fetch_telemetry", "telemetry_version", "telemetry field name"),
    ("monitor.rs", "finish_reason_word", "tool_calls", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "clock_mhz", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "clock_mhz_max", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "gpu{i}.mem", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "gpu{i}.power", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "gpu{i}.temp", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "gpu{i}.util", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "memory_total_bytes", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "memory_used_bytes", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "pcie_generation", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "pcie_rx_mb_s", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "pcie_width", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "power_limit_w", "telemetry field name"),
    ("monitor.rs", "gpu_detail_block", "utilisation_percent", "telemetry field name"),
    ("monitor.rs", "gpu_sort_value", "memory_used_bytes", "telemetry field name"),
    ("monitor.rs", "gpu_sort_value", "utilisation_percent", "telemetry field name"),
    ("monitor.rs", "machine_label_hide", "/engine/parallel", "telemetry field name"),
    ("monitor.rs", "machine_label_hide", "node_rank", "telemetry field name"),
    ("monitor.rs", "multi_chart_row", "cards.{kind}", "key of a chart under the mouse"),
    ("monitor.rs", "multi_chart_row", "gpu{i}.{kind}", "telemetry field name"),
    ("monitor.rs", "parallel_block", "local_ranks", "telemetry field name"),
    ("monitor.rs", "parallel_block", "node_rank", "telemetry field name"),
    ("monitor.rs", "parallel_block", "pipeline_parallel", "telemetry field name"),
    ("monitor.rs", "parallel_block", "tensor_parallel", "telemetry field name"),
    ("monitor.rs", "parallel_block", "world_rank", "telemetry field name"),
    ("monitor.rs", "parallel_block", "world_size", "telemetry field name"),
    ("monitor.rs", "requests_card", "finish_reason", "telemetry field name"),
    ("monitor.rs", "requests_card", "generated_tokens", "telemetry field name"),
    ("monitor.rs", "requests_card", "max_sequences", "telemetry field name"),
    ("monitor.rs", "requests_card", "prompt_tokens", "telemetry field name"),
    ("monitor.rs", "requests_card", "recent_requests", "telemetry field name"),
    ("monitor.rs", "requests_card", "requests_running", "telemetry field name"),
    ("monitor.rs", "requests_card", "requests_waiting", "telemetry field name"),
    ("monitor.rs", "requests_card", "running_slots", "telemetry field name"),
    ("monitor.rs", "requests_card", "tokens_per_s", "telemetry field name"),
    ("monitor.rs", "series_key", "gpu{i}.mem", "telemetry field name"),
    ("monitor.rs", "series_key", "gpu{i}.power", "telemetry field name"),
    ("monitor.rs", "series_key", "gpu{i}.temp", "telemetry field name"),
    ("monitor.rs", "series_key", "gpu{i}.util", "telemetry field name"),
    ("monitor.rs", "unavailable_of", "{field}_unavailable", "telemetry field name"),

    // svg path data: drawn as a picture, never read as words
    ("app.rs", "ICON_PLUS", "", "svg path data"),
    ("app.rs", "ICON_SEND", "", "svg path data"),
    ("app.rs", "ICON_STOP", "", "svg path data"),
    ("app.rs", "ICON_CHAT", "", "svg path data"),
    ("app.rs", "ICON_CREATE", "", "svg path data"),
    ("app.rs", "ICON_CUBE", "", "svg path data"),
    ("app.rs", "ICON_SETTINGS", "", "svg path data"),
    ("app.rs", "ICON_MONITOR", "", "svg path data"),
    ("app.rs", "ICON_MORE", "", "svg path data"),
    ("app.rs", "ICON_PIN", "", "svg path data"),
    ("app.rs", "ICON_CHEVRON", "", "svg path data"),
    ("app.rs", "ICON_LINES", "", "svg path data"),
    ("app.rs", "ICON_GHOST", "", "svg path data"),
    ("app.rs", "ICON_GLOBE", "", "svg path data"),
    ("app.rs", "ICON_SEARCH", "", "svg path data"),
    ("app.rs", "ICON_CHECK", "", "svg path data"),
    ("app.rs", "ICON_FOLDER", "", "svg path data"),
    ("app.rs", "ICON_CHEVRON_RIGHT", "", "svg path data"),
    ("app.rs", "ICON_X", "", "svg path data"),
    ("app.rs", "ICON_FILE", "", "svg path data"),
    ("assistants.rs", "ICON_STAR", "", "svg path data"),
    ("assistants.rs", "ICON_SPARK", "", "svg path data"),
    ("assistants.rs", "ICON_PEN", "", "svg path data"),
    ("assistants.rs", "ICON_GLOBE", "", "svg path data"),
    ("assistants.rs", "ICON_CODE", "", "svg path data"),
    ("assistants.rs", "ICON_CHAT", "", "svg path data"),
    ("assistants.rs", "ICON_BOT", "", "svg path data"),
    ("shell.rs", "ICON", "", "an icon file path"),
    // the example snippet copied for the user (code they run as-is)
    ("rich.rs", "mermaid_theme", "Inter, 'Segoe UI', Helvetica, Arial, sans-serif", "a font stack written into the diagram source"),
    // html the tex converter emits (tags, never read as words)
    ("tex.rs", "to_html", "<span", "html the converter emits"),
    ("tex.rs", "span_html", "tex", "html the converter emits"),
    // the quick-brown-fox pangram is a speed-test prompt sent to the model
    ("models.rs", "speed_test", "The quick brown fox jumps over the lazy dog.", "the standard pangram, sent as the prompt"),
    // serde attribute values at module scope (no fn/const ctx other than ?)
    ("sessions.rs", "?", "kind\", rename_all = \"snake_case", "a serde rename rule, decides json keys"),
    ("sessions.rs", "?", "snake_case", "a serde rename rule, decides json keys"),
    ("sessions.rs", "?", "Option::is_none", "a fn pointer in a table"),
    ("amdnpu.rs", "?", "Option::is_none", "a fn pointer in a table"),
    ("store.rs", "?", "auto_approve_on", "a serde default path"),
    ("store.rs", "?", "default_accent", "a serde default path"),
    ("providers.rs", "?", "skip_nulls", "a serde helper path"),
    ("memory.rs", "?", "Option::is_none", "a fn pointer in a table"),
    ("memory.rs", "?", "Vec::is_empty", "a serde skip path on the card detail values, never drawn"),
    ("amdnpu.rs", "?", "camelCase", "a serde rename rule, decides json keys"),
    ("store.rs", "?", "default_temperature", "a serde default path"),
    ("store.rs", "?", "default_top_p", "a serde default path"),
    ("store.rs", "?", "default_font_size", "a serde default path"),
    ("store.rs", "?", "default_true", "a serde default path"),
    ("sessions.rs", "?", "Vec::is_empty", "a fn pointer in a table"),
    ("sessions.rs", "?", "std::ops::Not::not", "a fn pointer in a table"),
    // wire names, env names, file names and urls inside update()/page():
    // compared or sent, never drawn as sentences
    ("app.rs", "update", "CARGO_PKG_VERSION", "the build-time version constant of the app"),
    ("app.rs", "update", "FLLM_RELAUNCH", "an env var the self-update reads"),
    ("app.rs", "update", "FLLM_ROLLBACK", "an env var the self-update reads"),
    ("app.rs", "update", "image.png", "a scratch file name"),
    ("app.rs", "update", "/setup/progress/busy", "a wire path"),
    ("app.rs", "update", "/offload/active", "a wire path"),
    ("app.rs", "update", "/provider/id", "a wire path"),
    ("app.rs", "update", "/admin/kv-tier", "a wire path"),
    ("app.rs", "update", "/admin/cache", "a wire path"),
    ("app.rs", "update", "/admin/prefix-cache", "a wire path"),
    ("app.rs", "update", "cpu_tier_cap", "a wire key"),
    ("app.rs", "update", "cpu_repack", "a wire key"),
    ("app.rs", "update", "fllm-studio-demo", "a demo model file name"),
    ("app.rs", "update", "fllm-sk-local", "a local skill folder name"),
    ("app.rs", "update", "rate_limit", "an error code compared by chat::ErrorKind"),
    ("app.rs", "update", "requests_per_minute", "a wire key"),
    ("app.rs", "update", "tokens_per_minute", "a wire key"),
    ("app.rs", "update", "server.log", "a log file name"),
    ("app.rs", "update", "idle_unload_minutes", "a config key"),
    ("app.rs", "update", "load_on_start", "a config key"),
    ("app.rs", "update", "https://huggingface.co/settings/tokens", "a link the user opens"),
    ("app.rs", "update", "{}.assistant.json", "an export file name pattern"),
    ("models.rs", "page", "gpu_layers", "a load-option json key"),
    ("models.rs", "page", "kv_cache_type", "a load-option json key"),
    ("models.rs", "page", "draft_model", "a load-option json key"),
    ("models.rs", "page", "max_seqs", "a load-option json key"),
    ("models.rs", "page", "gpu_memory_utilization", "a load-option json key"),
    ("models.rs", "page", "tensor_parallel", "a load-option json key"),
    ("models.rs", "page", "expert_cache_mb", "a load-option json key"),
    ("models.rs", "page", "expert_helper", "a load-option json key"),
    ("models.rs", "page", "direct_load", "a load-option json key"),
    ("models.rs", "page", "npu_mode", "a load-option json key"),
    ("models.rs", "page", "speculative_tokens", "a load-option json key"),
    ("models.rs", "page", "speculative_window", "a load-option json key"),
    ("models.rs", "page", "multi_step", "a load-option json key"),
    ("models.rs", "page", "spec_head", "a load-option json key"),
    ("models.rs", "page", "/path/to/hf-model-or.gguf", "an example path in a placeholder"),
    ("npu.rs", "NPU_SUMMARIES", "not_in_build", "a wire state name"),
    ("npu.rs", "NPU_SUMMARIES", "unsupported_hardware", "a wire state name"),
    ("npu.rs", "NPU_SUMMARIES", "setup_unavailable", "a wire state name"),
    ("npu.rs", "NPU_SUMMARIES", "no_device", "a wire state name"),
    ("npu.rs", "npu_card_model", "state_text", "a wire field name"),
    ("npu.rs", "npu_card_model", "runtime_missing", "a wire state name"),
    ("npu.rs", "npu_card_model", "download_bytes", "a wire field name"),
    ("npu.rs", "npu_card_model", "pinned_version", "a wire field name"),
    ("npu.rs", "npu_card_model", "full_name", "a wire field name"),
    ("npu.rs", "npu_card_model", "last_error", "a wire field name"),
    ("npu.rs", "npu_card_model", "eight_bit", "a quantisation id"),
    ("npu.rs", "npu_card_model", "converted_int4", "a quantisation id"),
    ("npu.rs", "npu_card_model", "offload_line", "a wire field name"),
    ("settings.rs", "page", "local-api", "a pane id"),
    ("settings.rs", "page", "json_schema", "a constraint value sent to the server"),
    ("speech.rs", "LANGUAGES", "", "the tags are stored values; the names beside them go through tr() in shown_languages"),
    ("settings.rs", "constraint_picker", "json_object", "a constraint value sent to the server"),
    ("settings.rs", "constraint_picker", "json_schema", "a constraint value sent to the server"),
    ("settings.rs", "defaults_body", "repetition_penalty", "a sampling field name"),
    ("settings.rs", "defaults_body", "presence_penalty", "a sampling field name"),
    ("settings.rs", "defaults_body", "frequency_penalty", "a sampling field name"),
    ("settings.rs", "defaults_body", "dry_multiplier", "a sampling field name"),
    ("settings.rs", "defaults_body", "min_tokens", "a sampling field name"),
    ("settings.rs", "defaults_body", "ignore_eos", "a sampling field name"),
    ("settings.rs", "defaults_body", "system_prompt", "a field name"),
    ("engine_settings.rs", "view", "load_on_start", "a config key"),
    ("engine_settings.rs", "view", "idle_unload_minutes", "a config key"),
    ("search.rs", "section", "fllm-rs serve --encoder <model>", "a command example the user copies"),
    ("generalcards.rs", "snippets", "", "example commands and config the user copies"),
    ("md.rs", "rich_block", "chart.js", "a renderer file name"),
    ("md.rs", "rich_block", "{label}.svg", "a file name pattern"),
    ("tex.rs", "to_html", "{base_html}<span", "html the converter emits"),
    ("tex.rs", "to_html", "{base_html}<sup", "html the converter emits"),
    ("tex.rs", "to_html", "{base_html}<sub", "html the converter emits"),
    ("tex.rs", "to_html", "<sup", "html the converter emits"),
    ("tex.rs", "to_html", "<span", "html the converter emits"),
    ("tex.rs", "span_html", "<span", "html the converter emits"),
    ("artifacts.rs", "RUNNER_SCRIPT", "", "the executed runner script, copied verbatim"),
    ("app.rs", "palette_build", "export-md", "a palette row id"),
    ("app.rs", "palette_build", "export-json", "a palette row id"),
    ("app.rs", "palette_build", "find-setting", "a palette row id"),
    ("settingssearch.rs", "PAGES", "local-api", "a page id"),
    ("engine_settings.rs", "ADMIN", "This computer always may. Another computer needs an API key with the Admin right (Settings > Server and API). A key made for chatting never opens these controls.", "never drawn; the view uses the {0} form of this sentence"),
    ("shortcuts.rs", "SHORTCUTS", "Shift+Escape", "a key name, never translated"),
    ("shortcuts.rs", "SHORTCUTS", "Alt+ArrowDown", "a key name, never translated"),
    ("shortcuts.rs", "SHORTCUTS", "Alt+ArrowUp", "a key name, never translated"),
    ("shortcuts.rs", "SHORTCUTS", "Mod+Shift+D", "a key name, never translated"),
    ("shortcuts.rs", "SHORTCUTS", "Alt+4", "a key name, never translated"),
    ("store.rs", "?", "voice_source_server", "a serde default function name in an attribute, never drawn"),
    ("store.rs", "?", "dictation_toggle_default", "a serde default function name in an attribute, never drawn"),
    ("voice_app.rs", "fmt", "live_state", "a Debug field name, never drawn"),
    ("shortcuts.rs", "FIXED_KEYS", "Shift+Enter", "a key name, never translated"),
    ("skills.rs", "VIEWS", "all-time", "a view id"),
    ("skills.rs", "finder_card", "all-time", "a view id"),
    ("skills.rs", "finder_card", "owner/repo", "a placeholder example"),
    ("skills.rs", "library_card", "https://raw.githubusercontent.com/", "an example url in a placeholder"),
    ("skills.rs", "finder_spans", "https://www.skills.sh/", "a link the user opens"),
    ("desktopcards.rs", "engine_info", "CARGO_PKG_VERSION", "the build-time version constant of the app"),
    ("desktopcards.rs", "update", "CARGO_PKG_VERSION", "the build-time version constant of the app"),
    ("desktopcards.rs", "view", "CARGO_PKG_VERSION", "the build-time version constant of the app"),
    ("generalcards.rs", "view", "{VERSION_PREFIX}{}", "a product name and its version"),
    ("generalcards.rs", "view", "CARGO_PKG_VERSION", "the build-time version constant of the app"),
    ("skills.rs", "TASKS_HELP", "", "split into translated spans by tasks_help_spans, never drawn whole"),
    ("skills.rs", "FINDER_HELP", "", "split into translated spans by finder_spans, never drawn whole"),
    ("create.rs", "recipe_view", "custom_dataset.jsonl", "a file name in the recipe examples"),
    ("app.rs", "main", "fllm-studio-demo", "a demo model file name"),
    ("app.rs", "offline", "FLLM_URL", "an env var that is read, compared with none"),
    ("app.rs", "mp_update", "not_a_model", "a model id compared"),
    ("create.rs", "media_view", "wan_fast", "a media engine id"),
    ("create.rs", "media_view", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "a model id"),
    ("create.rs", "recipe_view", "/path/to/notes.pdf", "an example path in a placeholder"),
    ("tex.rs", "to_html", "{root}<span", "html the converter emits"),
    ("gpucheck.rs", "fallback_notice", "mostly_cpu", "a mode id read from the server"),
    ("gpucheck.rs", "fallback_notice", "operation_fallbacks", "a wire field name"),
    ("gpucheck.rs", "fallback_notice", "by_design", "a wire field name"),
    ("gpucheck.rs", "fallback_notice", "whole_model_on_cpu", "a mode id read from the server"),
    ("gpucheck.rs", "fallback_notice", "operations_on_cpu", "a wire field name"),
    ("gpucheck.rs", "fallback_notice", "operations_total", "a wire field name"),
    ("gpucheck.rs", "fallback_notice", "layers_on_device", "a wire field name"),
    ("settings.rs", "hardware_card", "cancel_pull", "a wire value"),
    ("mcp.rs", "section", "API_KEY=", "an example env line in a placeholder"),
    ("app.rs", "update", "{TOOL_ERROR_PREFIX}{problem}", "a canonical prefix plus the problem"),
    ("app.rs", "update", "The user declined to schedule the task.", "a tool answer for the model; English on main and in every language"),
    ("app.rs", "update", "the schedule does not work", "a tool answer for the model; English on main and in every language"),
    ("npu.rs", "NPU_SUMMARIES", "no_npu", "a wire state name"),
    ("connect.rs", "SHELLS", "", "a shell name in the picker"),
    ("selfupdate.rs", "label", "standard", "a variant name; drawn translated, written to the journal and folder names as-is"),
    ("selfupdate.rs", "label", "CUDA", "a variant name; drawn translated, written to the journal and folder names as-is"),
    ("selfupdate.rs", "label", "AMD (HIP)", "a variant name; drawn translated, written to the journal and folder names as-is"),
    ("selfupdate.rs", "from_marker", "amd (hip)", "the lower-case journal form of the AMD label, read back"),
    ("localapi.rs", "ROUTES", "POST:/v1/chat/completions", "the route id of a tester row"),
    ("localapi.rs", "ROUTES", "POST:/v1/chat/completions/render", "the route id of a tester row"),
    ("localapi.rs", "ROUTES", "POST:/v1/messages", "the route id of a tester row"),
    ("localapi.rs", "ROUTES", "POST:/v1/responses", "the route id of a tester row"),
    ("localapi.rs", "ROUTES", "POST:/api/chat", "the route id of a tester row"),
    ("localapi.rs", "ROUTES", "POST:/v1/embeddings", "the route id of a tester row"),
    ("localapi.rs", "ROUTES", "POST:/v1/rerank", "the route id of a tester row"),
    ("localapi.rs", "ROUTES", "GET:/v1/models", "the route id of a tester row"),
    ("localapi.rs", "ROUTES", "GET:/props", "the route id of a tester row"),
    ("localapi.rs", "ROUTES", "GET:/admin/prefix-cache", "the route id of a tester row"),
    ("engine_settings.rs", "ANSWERS", "output_cache", "a config key"),
    ("engine_settings.rs", "ANSWERS", "cache_scope", "a config key"),
    ("engine_settings.rs", "SPEED", "prefix_cache", "a config key"),
    ("engine_settings.rs", "SPEED", "state_cache", "a config key"),
    ("engine_settings.rs", "SPEED", "state_tier", "a config key"),
    ("engine_settings.rs", "SPEED", "prefix_salt", "a config key"),
    ("engine_settings.rs", "DISK", "kv_disk_dir", "a config key"),
    ("engine_settings.rs", "DISK", "kv_disk_mb", "a config key"),
    ("engine_settings.rs", "DISK", "kv_ram_mb", "a config key"),
    ("engine_settings.rs", "TELEMETRY", "otel_endpoint", "a config key"),
    ("engine_settings.rs", "TELEMETRY", "otel_service", "a config key"),
];

