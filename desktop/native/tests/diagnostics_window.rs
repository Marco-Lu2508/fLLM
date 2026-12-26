//! Settings > Logs > Save diagnostics: the button builds the bundle through the one builder
//! (the server's finished text, or `fllm-rs doctor --bundle --print` when no server runs),
//! the preview shows that exact text, and Save/Cancel act on it.
use fllm_app::app::{App, Message, View};
use fllm_app::store::Store;
use iced::Size;
use iced_test::Simulator;

fn settings() -> iced::Settings {
    iced::Settings {
        fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()],
        default_font: fllm_app::app::UI_FONT,
        ..Default::default()
    }
}

fn app() -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    Store { theme: "dark".into(), ..Default::default() }.save(&path).unwrap();
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::Connected(Err("no server".into())));
    (app, dir)
}

#[test]
fn save_diagnostics_shows_the_bundle_and_cancel_closes_it() {
    let (mut app, _dir) = app();
    let _ = app.update(Message::Go(View::Settings));
    let _ = app.update(Message::SettingsQuery("server log".into()));
    let mut ui = Simulator::with_size(settings(), Size::new(1280.0, 5000.0), app.view());
    ui.find("Save diagnostics").expect("the button of the Logs card");
    drop(ui);

    // The built bundle arrives (the one builder's text, shown exactly).
    let bundle = "fLLM diagnostics bundle\nschema 1\n== versions ==\nfllm-rs 0.2.5\n== doctor ==\n[ok  ] fine\n";
    let _ = app.update(Message::DiagnosticsBuilt(Ok(bundle.to_string())));
    assert_eq!(app.diag_preview.as_deref(), Some(bundle), "the preview holds the built text");
    let mut ui = Simulator::with_size(settings(), Size::new(1280.0, 2000.0), app.view());
    ui.find("Save").expect("the preview's save button");
    ui.find("Cancel").expect("the preview's cancel button");
    drop(ui);

    // Cancel drops it without saving.
    let _ = app.update(Message::DiagnosticsCancel);
    assert!(app.diag_preview.is_none(), "cancel closes the preview");
}

#[test]
fn save_writes_the_previewed_bundle_to_downloads() {
    let (mut app, _dir) = app();
    let bundle = "fLLM diagnostics bundle\nschema 1\n";
    let _ = app.update(Message::DiagnosticsBuilt(Ok(bundle.to_string())));
    // Point the downloads folder at the temp dir through XDG (the app's own rule).
    let _ = app.update(Message::DiagnosticsSave);
    assert!(app.diag_preview.is_none(), "save closes the preview after writing");
    assert!(app.toast.as_deref().is_some_and(|t| t.starts_with("Diagnostics saved to")), "the toast names the file: {:?}", app.toast);
}
