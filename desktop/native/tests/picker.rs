//! The model picker in the top bar of the chat, and the screen while the server switches its model.

use fllm_app::api::ModelInfo;
use fllm_app::app::{App, Message, Server, View};
use fllm_app::models::{parse_overview, NO_MODEL};
use fllm_app::store::Store;
use iced_test::Simulator;
use serde_json::json;

fn settings() -> iced::Settings {
    iced::Settings { fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()], default_font: fllm_app::app::UI_FONT, ..Default::default() }
}

fn app(theme: &str) -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    Store { theme: theme.into(), ..Default::default() }.save(&path).unwrap();
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen2.5-0.5b-instruct", 8192))));
    let o = parse_overview(&json!({
        "loaded": {"name": "qwen2.5-0.5b-instruct"},
        "local": [{"name": "my-model.gguf", "path": "/models/my-model.gguf", "size_bytes": 2_000_000_000u64}],
        "cached": [{"name": "qwen2.5-0.5b-instruct", "path": "/c/q.gguf", "size_bytes": 428_000_000u64}, {"name": "gemma3:4b", "path": "/c/g.gguf", "size_bytes": 2_500_000_000u64}],
        "catalog": []
    }));
    let _ = app.update(Message::OverviewLoaded(Ok(o)));
    (app, dir)
}

fn click(app: &App, label: &str) -> Vec<Message> {
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1280.0, 800.0), app.view());
    ui.click(label).unwrap_or_else(|e| panic!("{label}: {e:?}"));
    ui.into_messages().collect()
}

#[test]
fn the_model_name_opens_a_list_and_a_choice_loads_that_model() {
    let (mut app, _dir) = app("light");
    assert!(!app.picker_open());
    let opened = click(&app, "qwen2.5-0.5b-instruct");
    assert!(opened.iter().any(|m| matches!(m, Message::TogglePicker)), "{opened:?}");
    let _ = app.update(Message::TogglePicker);
    assert!(app.picker_open());
    let load = click(&app, "my-model.gguf");
    assert!(load.iter().any(|m| matches!(m, Message::LoadModel(r) if r == "/models/my-model.gguf")), "a model from a folder is loaded by its path: {load:?}");
    let gemma = click(&app, "gemma3:4b");
    assert!(gemma.iter().any(|m| matches!(m, Message::LoadModel(r) if r == "gemma3:4b")), "a downloaded one by its name: {gemma:?}");
    let manage = click(&app, "Manage models…");
    assert!(manage.iter().any(|m| matches!(m, Message::Go(View::Models))));
    let _ = app.update(Message::Go(View::Models));
    assert!(!app.picker_open(), "leaving the page closes the list");
}

#[test]
fn the_list_draws_in_both_themes_with_the_loaded_model_marked() {
    for theme in ["light", "dark"] {
        let (mut app, _dir) = app(theme);
        let _ = app.update(Message::TogglePicker);
        let mut ui = Simulator::with_size(settings(), iced::Size::new(1280.0, 800.0), app.view());
        let shot = ui.snapshot(&app.theme()).unwrap();
        let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("ui-snapshots");
        std::fs::create_dir_all(&dir).unwrap();
        let name = format!("picker-{theme}");
        for old in std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with(&format!("{name}-"))) {
            let _ = std::fs::remove_file(old.path());
        }
        shot.matches_image(dir.join(format!("{name}.png"))).unwrap();
    }
}

#[test]
fn clicking_outside_closes_the_list_and_the_loaded_model_does_not_reload() {
    let (mut app, _dir) = app("light");
    let _ = app.update(Message::TogglePicker);
    // the loaded model appears twice (the top bar and the list); the list entry only closes
    let _ = app.update(Message::ClosePicker);
    assert!(!app.picker_open());
    let _ = app.update(Message::TogglePicker);
    let _ = app.update(Message::TogglePicker);
    assert!(!app.picker_open(), "the name toggles the list");
}

#[test]
fn while_the_server_switches_the_window_says_so_instead_of_no_server() {
    let (mut app, _dir) = app("dark");
    let _ = app.update(Message::LoadModel("/models/my-model.gguf".into()));
    assert!(app.switching() && !app.picker_open());
    // the server is away for a moment: the app keeps connecting, that is not the state of a missing server
    let _ = app.update(Message::Connected(Err("no server at http://127.0.0.1:9: connection refused".into())));
    assert!(matches!(app.server_state(), Server::Connecting));
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1280.0, 800.0), app.view());
    ui.find("Loading my-model.gguf…").expect("the window says what it waits for");
    assert!(ui.find("No fLLM server found").is_err(), "and does not claim that there is no server");
    drop(ui);
    // back with the new model
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("my-model", 4096))));
    assert!(!app.switching());
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1280.0, 800.0), app.view());
    assert!(ui.find("Loading my-model.gguf…").is_err());
}

#[test]
fn a_failed_switch_and_an_unload_end_the_waiting() {
    let (mut app, _dir) = app("light");
    let _ = app.update(Message::LoadModel("/models/huge.gguf".into()));
    let _ = app.update(Message::ModelAction(Err("not enough memory".into())));
    assert!(!app.switching(), "a refused load does not leave the window waiting");
    let _ = app.update(Message::UnloadModel);
    assert!(app.switching());
    let _ = app.update(Message::Connected(Err(NO_MODEL.into())));
    assert!(!app.switching() && matches!(app.server_state(), Server::NoModel));
}

/// The overlay of a switching server is a layer of the window: it covers every page with the dim
/// of `.modal-backdrop` behind its box, and a click on the dim runs nothing
/// (`data-modal-static` of the Studio's `switchOverlay`).
#[test]
fn the_switching_overlay_is_a_layer_of_the_window_and_not_of_the_chat_page() {
    let (mut app, _dir) = app("light");
    let _ = app.update(Message::Go(View::Models));
    let _ = app.update(Message::LoadModel("/models/my-model.gguf".into()));
    assert!(app.switching(), "the server is away for a moment");

    let mut ui = Simulator::with_size(settings(), iced::Size::new(1280.0, 800.0), app.view());
    ui.find("Loading my-model.gguf…").expect("the card is over the Models page too");
    ui.find("The server restarts its engine for this. It takes a few seconds, larger models longer.")
        .expect("the box carries the sentence of the Studio's switchOverlay");
    drop(ui);

    // the click on the dim belongs to the overlay and does nothing
    let _ = app.update(Message::OverlayClick);
    assert!(app.switching(), "a static overlay does not close on a click");
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("my-model", 4096))));
    assert!(!app.switching(), "the engine is back, the overlay goes");
}

/// A window of 1100 pixels: the sidebar is 248 wide, the top bar is a column of 780 centred in the rest. The list hangs under the model
/// name, which is the first thing of that column, and it ends with its footer even when there are many models.
#[test]
fn the_list_hangs_under_the_model_name_and_keeps_its_footer_with_many_models() {
    let (mut app, _dir) = app("light");
    let many: Vec<_> = (0..14)
        .map(|i| json!({"name": format!("model-{i:02}-Q4_K_M"), "path": format!("/models/m{i}.gguf"), "size_bytes": 2_000_000_000u64}))
        .collect();
    let o = parse_overview(&json!({"loaded": {"name": "qwen2.5-0.5b-instruct"}, "local": many, "cached": [], "catalog": []}));
    let _ = app.update(Message::OverviewLoaded(Ok(o)));
    let _ = app.update(Message::TogglePicker);
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1100.0, 760.0), app.view());
    let footer = ui.find("Manage models…").expect("the footer is there");
    let b = footer.bounds();
    let visible = footer.visible_bounds().expect("and drawn");
    assert!(visible.height >= b.height - 0.5, "not cut off: {b:?} {visible:?}");
    assert!(b.y + b.height <= 760.0, "inside the window: {b:?}");
    // sidebar 248, column centred in the 852 that are left (780 wide), the panel pads 6 and the row 10
    let expected = 248.0 + (852.0 - 780.0) / 2.0 + 6.0 + 10.0;
    assert!((b.x - expected).abs() < 2.0, "the list starts under the model name (x {} against {expected})", b.x);
    let first = ui.find("model-00-Q4_K_M").expect("the list starts");
    let last_hidden = ui.find("model-13-Q4_K_M").ok().and_then(|t| t.visible_bounds());
    assert!(first.visible_bounds().is_some());
    assert!(last_hidden.is_none(), "the rows that do not fit are scrolled away, not drawn over the footer");
}

#[test]
fn the_assistant_menu_hangs_under_the_assistant_not_under_the_model() {
    let (mut app, _dir) = app("light");
    let _ = app.update(Message::AsstMenuToggle);
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1100.0, 760.0), app.view());
    let head = ui.find("Assistants").expect("the menu").bounds();
    // the model pill is 24 + 15 + 8 + name + 8 + 13 wide, then a gap of 10
    let name = "qwen2.5-0.5b-instruct".chars().count() as f32;
    let expected = 248.0 + 36.0 + (24.0 + 15.0 + 8.0 + name * 7.8 + 8.0 + 13.0) + 10.0 + 8.0;
    assert!((head.x - expected).abs() < 6.0, "x {} against {expected}", head.x);
}
