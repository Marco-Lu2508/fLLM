//! The media of an MCP tool answer on a Code card: a picture scaled (click for full size),
//! sound as a named file, the *Save* buttons, and the pictures forwarded to a vision model.
//! Rendered in light and dark (the snapshot next to the asserts is the proof a person can look at).

use fllm_app::api::{ModelInfo, StreamEvent};
use fllm_app::app::{App, Message, View};
use fllm_app::code::{Call, CodeMsg, Item, MediaItem, Mode, Permission, Tool, ToolKind, Workspace};
use fllm_app::store::Store;
use iced::widget::text_editor::{Action, Edit};
use iced_test::Simulator;
use serde_json::json;
use std::sync::Arc;

fn settings() -> iced::Settings {
    iced::Settings { fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()], default_font: fllm_app::app::UI_FONT, ..Default::default() }
}

fn app(theme: &str, vision: bool) -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    Store { theme: theme.into(), ..Default::default() }.save(&path).unwrap();
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), path);
    let mut model = ModelInfo::new("qwen", 8192);
    model.vision = vision;
    let _ = app.update(Message::Connected(Ok(model)));
    let _ = app.update(Message::Go(View::Code));
    (app, dir)
}

fn code(app: &mut App, m: CodeMsg) {
    let _ = app.update(Message::Code(m));
}

/// A small real PNG (the media cache's checks would accept it) with visible colour bands.
fn png_bytes() -> Vec<u8> {
    let (w, h) = (24u32, 16u32);
    let mut img = image::RgbaImage::new(w, h);
    for (x, _y, p) in img.enumerate_pixels_mut() {
        *p = image::Rgba(if x < 8 { [200, 40, 40, 255] } else if x < 16 { [40, 180, 40, 255] } else { [40, 80, 220, 255] });
    }
    let mut out = Vec::new();
    use image::ImageEncoder;
    image::codecs::png::PngEncoder::new(&mut out).write_image(img.as_raw(), w, h, image::ExtendedColorType::Rgba8).unwrap();
    out
}

fn picture_item() -> MediaItem {
    MediaItem {
        kind: "image".into(),
        mime: "image/png".into(),
        bytes: 999,
        width: 24,
        height: 16,
        url: "/tool-media/abc123.png".into(),
        sha256: "abc123".into(),
    }
}

/// Opens the Code page with one finished MCP call whose answer carried a picture, and
/// paints it in the given theme.
fn painted(theme: &str, vision: bool) -> (App, tempfile::TempDir) {
    painted_media(theme, vision, vec![picture_item()])
}

fn painted_media(theme: &str, vision: bool, media: Vec<MediaItem>) -> (App, tempfile::TempDir) {
    let (mut app, dir) = app(theme, vision);
    code(&mut app, CodeMsg::Opened(Ok(Workspace { root: "/home/marco/proj".into(), name: "proj".into(), branch: None })));
    let mcp_tool = Tool { name: "mcp__files__shot".into(), permission: Permission::Command, kind: ToolKind::Mcp { server: "files".into(), tool: "shot".into() } };
    code(&mut app, CodeMsg::ToolsLoaded(Ok((vec![mcp_tool], json!([])))));
    // MCP calls run only in the *Everything* mode (category `mcp`)
    code(&mut app, CodeMsg::SetMode(Mode::Auto));
    code(&mut app, CodeMsg::Edit(Action::Edit(Edit::Paste(Arc::new("Take a screenshot of the chart.".to_string())))));
    code(&mut app, CodeMsg::Send);
    code(&mut app, CodeMsg::Stream(StreamEvent::ToolCall { index: 0, id: Some("c1".into()), name: Some("mcp__files__shot".into()), arguments: "{}".into() }));
    code(&mut app, CodeMsg::Stream(StreamEvent::Done));
    code(&mut app, CodeMsg::McpDone("c1".into(), Ok(("saved the chart".to_string(), media))));
    code(&mut app, CodeMsg::McpBytes { call: "c1".into(), index: 0, bytes: Some(png_bytes()) });
    // the card is closed by defaultOpen for a plain MCP call: open it the way a reader does
    code(&mut app, CodeMsg::ToggleCard("c1".into()));
    (app, dir)
}

fn snapshot(app: &App, name: &str) {
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1280.0, 900.0), app.view());
    let shot = ui.snapshot(&app.theme()).expect("the software renderer draws the view");
    let dir = std::path::PathBuf::from(std::env::var("FLLM_SNAPSHOT_DIR").unwrap_or_else(|_| format!("{}/ui-snapshots", env!("CARGO_TARGET_TMPDIR"))));
    std::fs::create_dir_all(&dir).unwrap();
    for old in std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with(&format!("{name}-"))) {
        let _ = std::fs::remove_file(old.path());
    }
    shot.matches_image(dir.join(format!("{name}.png"))).expect("the picture is written");
}

fn call(app: &App, id: &str) -> Call {
    for item in &app.code().items {
        if let Item::Call(c) = item {
            if c.id == id {
                return (**c).clone();
            }
        }
    }
    panic!("call {id} not found");
}

#[test]
fn an_mcp_picture_is_drawn_scaled_with_its_words_and_save() {
    let (mut app, _dir) = painted("light", true);
    {
        let mut ui = Simulator::with_size(settings(), iced::Size::new(1280.0, 900.0), app.view());
        ui.find("Picture (24 x 16, 999 bytes)").expect("the picture line of the card");
        ui.find("Save").expect("the Save button of the picture");
    }
    snapshot(&app, "mcp-media-light");

    // click the picture: full size (the words stay, the picture grows)
    code(&mut app, CodeMsg::MediaToggle("c1".into()));
    assert!(call(&app, "c1").media_large, "clicked: full size");
    snapshot(&app, "mcp-media-large-light");
    code(&mut app, CodeMsg::MediaToggle("c1".into()));
    assert!(!call(&app, "c1").media_large, "clicked again: scaled");

    // a sound block shows by name and size, not as a picture
    let sound = MediaItem { kind: "file".into(), mime: "audio/wav".into(), bytes: 44100, width: 0, height: 0, url: "/tool-media/def456.wav".into(), sha256: "def456".into() };
    let (app_sound, _dir_sound) = painted_media("light", true, vec![picture_item(), sound]);
    {
        let mut ui = Simulator::with_size(settings(), iced::Size::new(1280.0, 900.0), app_sound.view());
        ui.find("Picture (24 x 16, 999 bytes)").expect("the picture is still there");
        ui.find("mcp-media-def456.wav — Audio (44100 bytes)").expect("the sound file by name and size");
    }
    snapshot(&app_sound, "mcp-media-sound-light");

    let (app_dark, _dir2) = painted("dark", true);
    {
        let mut ui = Simulator::with_size(settings(), iced::Size::new(1280.0, 900.0), app_dark.view());
        ui.find("Picture (24 x 16, 999 bytes)").expect("the picture line in dark");
    }
    snapshot(&app_dark, "mcp-media-dark");
}

#[test]
fn pictures_go_to_a_vision_model_and_not_to_a_text_only_one() {
    // vision model: the wire carries the picture ref as an image part
    let (app, _dir) = painted("light", true);
    let wire = app.code().wire_of(&app.code().items, None);
    let has_picture = wire.iter().any(|m| m.parts.as_ref().is_some_and(|parts| parts.iter().any(|p| p["image_url"]["url"] == "/tool-media/abc123.png")));
    assert!(has_picture, "the vision model receives the cached picture");

    // text model: only the tool text, which names the route; no picture part
    let (app2, _dir2) = painted("light", false);
    let wire2 = app2.code().wire_of(&app2.code().items, None);
    let tool_texts: Vec<&str> = wire2.iter().filter(|m| m.role == "tool").map(|m| m.content.as_str()).collect();
    assert!(tool_texts.iter().any(|t| t.contains("/tool-media/abc123.png")), "the text model is told where the picture is: {tool_texts:?}");
    assert!(!wire2.iter().any(|m| m.parts.is_some()), "and it is sent no picture part");
}

#[test]
fn a_restored_card_keeps_the_refs_without_bytes() {
    let (app, _dir) = painted("light", false);
    // saving the session keeps the media refs (not the bytes): restored_call reads them back
    let saved = app.code().saved();
    let text = serde_json::to_string(&saved).unwrap();
    assert!(text.contains("/tool-media/abc123.png"), "the ref is kept: {text}");
    assert!(!text.contains("base64"), "no bytes are kept with the session");
    let back: Vec<fllm_app::code::Saved> = serde_json::from_str(&text).unwrap();
    assert!(back.iter().any(|s| matches!(s, fllm_app::code::Saved::Call { media, .. } if media.len() == 1)));
}
