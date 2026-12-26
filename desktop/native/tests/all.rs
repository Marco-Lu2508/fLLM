//! All window and logic tests of the app in one program. Every file in `tests/` used to be a program of its own, and each of them linked the
//! whole app: that was most of the time of the CI job. A new test file gets a `mod` line here (the test below fails when it is missing).
//!
//! Three files stay programs of their own (`[[test]]` in Cargo.toml): they set `FLLM_EXPORT_DIR`, which belongs to the whole process.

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
#[path = "autoapprove_window.rs"]
mod autoapprove_window;
#[path = "browser_fixtures.rs"]
mod browser_fixtures;
#[path = "browser_live.rs"]
mod browser_live;
#[path = "browser_look.rs"]
mod browser_look;
#[path = "browser_panel_logic.rs"]
mod browser_panel_logic;
#[path = "browser_window.rs"]
mod browser_window;
#[path = "code_page.rs"]
mod code_page;
#[path = "commands_fixtures.rs"]
mod commands_fixtures;
#[path = "commands_window.rs"]
mod commands_window;
#[path = "computer_begin.rs"]
mod computer_begin;
#[path = "computer_fixtures.rs"]
mod computer_fixtures;
#[path = "computer_live.rs"]
mod computer_live;
#[path = "computer_window.rs"]
mod computer_window;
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
#[path = "gpucheck.rs"]
mod gpucheck;
#[path = "hardware_window.rs"]
mod hardware_window;
#[path = "hero_window.rs"]
mod hero_window;
#[path = "hf_account.rs"]
mod hf_account;
#[path = "hooks_window.rs"]
mod hooks_window;
#[path = "inbox_window.rs"]
mod inbox_window;
#[path = "jobs_fixtures.rs"]
mod jobs_fixtures;
#[path = "jobs_window.rs"]
mod jobs_window;
#[path = "learn_fixtures.rs"]
mod learn_fixtures;
#[path = "learn_server.rs"]
mod learn_server;
#[path = "learn_window.rs"]
mod learn_window;
#[path = "learncards_window.rs"]
mod learncards_window;
#[path = "diagnostics_window.rs"]
mod diagnostics_window;
#[path = "logs_window.rs"]
mod logs_window;
#[path = "look_window.rs"]
mod look_window;
#[path = "math_window.rs"]
mod math_window;
#[path = "mcp_media_window.rs"]
mod mcp_media_window;
#[path = "mcp_window.rs"]
mod mcp_window;
#[path = "minimized.rs"]
mod minimized;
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
#[path = "plugins_window.rs"]
mod plugins_window;
#[path = "projects.rs"]
mod projects;
#[path = "promptlib.rs"]
mod promptlib;
#[path = "providers_window.rs"]
mod providers_window;
#[path = "queue_window.rs"]
mod queue_window;
#[path = "review_fixtures.rs"]
mod review_fixtures;
#[path = "review_window.rs"]
mod review_window;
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
#[path = "skillpropose.rs"]
mod skillpropose;
#[path = "skills_window.rs"]
mod skills_window;
#[path = "specs_server.rs"]
mod specs_server;
#[path = "specs_window.rs"]
mod specs_window;
#[path = "stream.rs"]
mod stream;
#[path = "style.rs"]
mod style;
#[path = "subagent_fixtures.rs"]
mod subagent_fixtures;
#[path = "subagents_server.rs"]
mod subagents_server;
#[path = "subagents_window.rs"]
mod subagents_window;
#[path = "switch_live.rs"]
mod switch_live;
#[path = "switch_wait.rs"]
mod switch_wait;
#[path = "temporary.rs"]
mod temporary;
#[path = "tex.rs"]
mod tex;
#[path = "thinking_chat.rs"]
mod thinking_chat;
#[path = "tokenizer_window.rs"]
mod tokenizer_window;
#[path = "toolcard_fixtures.rs"]
mod toolcard_fixtures;
#[path = "tour.rs"]
mod tour;
#[path = "tour_once.rs"]
mod tour_once;
#[path = "tour_window.rs"]
mod tour_window;
#[path = "ui.rs"]
mod ui;
#[path = "usage_window.rs"]
mod usage_window;
#[path = "voice.rs"]
mod voice;
#[path = "web.rs"]
mod web;
#[path = "window_research.rs"]
mod window_research;
#[path = "window_state.rs"]
mod window_state;
#[path = "worktree_window.rs"]
mod worktree_window;

/// The files with a program of their own, see above.
const OWN_PROGRAM: [&str; 3] = ["chatlist", "rich_blocks", "sessions_window"];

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
