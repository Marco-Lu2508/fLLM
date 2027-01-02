//! All window and logic tests of the app in one program. Every file in `tests/` used to be a program of its own, and each of them linked the
//! whole app: that was most of the time of the CI job. A new test file gets a `mod` line here (the test below fails when it is missing).
//!
//! Three files stay programs of their own (`[[test]]` in Cargo.toml): they set `FLLM_EXPORT_DIR`, which belongs to the whole process. `german_store` is one because it opens the app with a saved language, which belongs to the whole process too. The stand-in engine (`fake_engine`, a `[[bin]]`) is a program of its own the same way: the window tests copy it into the variant folders.

#[path = "i18n.rs"]
mod i18n;
#[path = "pseudo.rs"]
mod pseudo;
#[path = "snapshots.rs"]
mod snapshots;
#[path = "actions.rs"]
mod actions;
#[path = "amdnpu_fixtures.rs"]
mod amdnpu_fixtures;
#[path = "artifacts.rs"]
mod artifacts;
#[path = "assistants.rs"]
mod assistants;
#[path = "attachments.rs"]
mod attachments;
#[path = "connect_window.rs"]
mod connect_window;
#[path = "desktop_window.rs"]
mod desktop_window;
#[path = "details_live.rs"]
mod details_live;
#[path = "engine.rs"]
mod engine;
#[path = "engine_live.rs"]
mod engine_live;
#[path = "general_window.rs"]
mod general_window;
mod fontpass;
#[path = "gpucheck.rs"]
mod gpucheck;
#[path = "firststart_server.rs"]
mod firststart_server;
#[path = "firststart_window.rs"]
mod firststart_window;
#[path = "hardware_window.rs"]
mod hardware_window;
#[path = "hero_window.rs"]
mod hero_window;
#[path = "hf_account.rs"]
mod hf_account;
mod diagnostics_window;
#[path = "logs_window.rs"]
mod logs_window;
#[path = "look_window.rs"]
mod look_window;
#[path = "math_window.rs"]
mod math_window;
#[path = "mcp_window.rs"]
mod mcp_window;
#[path = "monitor_window.rs"]
mod monitor_window;
#[path = "model_details.rs"]
mod model_details;
#[path = "modelpicker_window.rs"]
mod modelpicker_window;
#[path = "models.rs"]
mod models;
#[path = "npu_fixtures.rs"]
mod npu_fixtures;
#[path = "palette.rs"]
mod palette;
#[path = "palette_window.rs"]
mod palette_window;
#[path = "panels.rs"]
mod panels;
#[path = "paste_image.rs"]
mod paste_image;
#[path = "pastsearch.rs"]
mod pastsearch;
#[path = "personalization.rs"]
mod personalization;
#[path = "picker.rs"]
mod picker;
#[path = "projects.rs"]
mod projects;
#[path = "promptlib.rs"]
mod promptlib;
#[path = "providers_window.rs"]
mod providers_window;
#[path = "runtime_window.rs"]
mod runtime_window;
#[path = "search_window.rs"]
mod search_window;
#[path = "serverapi_window.rs"]
mod serverapi_window;
#[path = "sessions_fixtures.rs"]
mod sessions_fixtures;
#[path = "settings.rs"]
mod settings;
#[path = "settingssearch_window.rs"]
mod settingssearch_window;
#[path = "shortcuts.rs"]
mod shortcuts;
#[path = "shortcuts_window.rs"]
mod shortcuts_window;
#[path = "skills_window.rs"]
mod skills_window;
#[path = "stream.rs"]
mod stream;
#[path = "style.rs"]
mod style;
#[path = "switch_live.rs"]
mod switch_live;
#[path = "switch_wait.rs"]
mod switch_wait;
#[path = "temporary.rs"]
mod temporary;

mod textplace;
#[path = "tex.rs"]
mod tex;
#[path = "thinking_chat.rs"]
mod thinking_chat;
#[path = "tokenizer_window.rs"]
mod tokenizer_window;
#[path = "tour.rs"]
mod tour;
#[path = "tour_once.rs"]
mod tour_once;
#[path = "toolcards_window.rs"]
mod toolcards_window;
#[path = "tour_window.rs"]
mod tour_window;
#[path = "ui.rs"]
mod ui;
#[path = "usage_window.rs"]
mod usage_window;
#[path = "voice.rs"]
mod voice;
#[path = "voice_e2e.rs"]
mod voice_e2e;
#[path = "web.rs"]
mod web;
#[path = "window_research.rs"]
mod window_research;
#[path = "window_state.rs"]
mod window_state;

#[path = "recipes_window.rs"]
mod recipes_window;
#[path = "dialog_dim.rs"]
mod dialog_dim;

/// The files with a program of their own, see above.
const OWN_PROGRAM: [&str; 6] = ["chatlist", "rich_blocks", "sessions_window", "fake_engine", "german_store", "libpath_helper"];

#[test]
fn every_test_file_is_part_of_a_test_program() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let listed = include_str!("all.rs");
    let manifest = include_str!("../Cargo.toml");
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        let Some(name) = file.strip_suffix(".rs").filter(|n| *n != "all") else { continue };
        if OWN_PROGRAM.contains(&name) {
            assert!(manifest.contains(&format!("path = \"tests/{file}\"")), "tests/{file} needs a [[test]] entry in Cargo.toml");
        } else {
            assert!(listed.lines().any(|l| l == format!("mod {name};")), "tests/{file} is not run: add `mod {name};` to tests/all.rs");
        }
    }
}

/// All tests of this program share one process, and an app that opens with a saved language, or
/// changes it, sets it for the whole process: a test beside it then reads its own texts in that
/// language. Such tests are in `german_store.rs`, a program of its own; here a test sets the
/// language of its thread (`set_language_here`).
#[test]
fn no_test_of_this_program_changes_the_language_of_the_process() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let own: Vec<String> = OWN_PROGRAM.iter().map(|n| format!("{n}.rs")).collect();
    let mut wrong = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        if !file.ends_with(".rs") || file == "all.rs" || own.contains(&file) {
            continue;
        }
        let text = std::fs::read_to_string(entry.path()).unwrap();
        let mut here = "en";
        for (n, line) in text.lines().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            if line.starts_with("fn ") {
                here = "en";
            } else if let Some((_, arg)) = code.split_once("set_language_here(") {
                here = if arg.starts_with("\"en\"") { "en" } else { "another" };
            }
            // closing the first-start language layer saves the language of the thread, and the
            // next app on that file sets it for the process
            if code.contains("LangFirstStartDone") && here != "en" {
                wrong.push(format!("{file}:{}: {} (saves the language {here})", n + 1, code.trim()));
            }
            if code.contains("set_language(") || code.contains("Message::LookLang(") || code.contains("ui_lang =") || code.contains("ui_lang:") {
                wrong.push(format!("{file}:{}: {}", n + 1, code.trim()));
            }
        }
    }
    assert!(wrong.is_empty(), "these set the language of the whole process: {wrong:#?}");
}
