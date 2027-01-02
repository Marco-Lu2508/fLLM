//! The tool cards of an answer in the window, in German and Japanese: the label and the
//! detail stand in the language of the window, the words are the Studio's, and a card saved
//! by an older version (only the finished English label) still loads and shows that text.
//! The cards are built from saved records with key and values apart, drawn through
//! `ToolCard::drawn_label` by the real `view`, collected with iced's simulator.

use fllm_app::api::ModelInfo;
use fllm_app::app::{App, Message};
use fllm_app::memory::ToolCard;
use fllm_app::store::{ChatRecord, Record, Role, Store};
use iced_test::selector::Candidate;
use iced_test::Simulator;
use std::sync::{Arc, Mutex};

fn settings() -> iced::Settings {
    iced::Settings { fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()], default_font: fllm_app::app::UI_FONT, ..Default::default() }
}

fn collect(app: &App) -> Vec<String> {
    let sink: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let sink2 = sink.clone();
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1300.0, 3800.0), app.view());
    let _ = ui.find(move |candidate: Candidate<'_>| -> Option<String> {
        if let Candidate::Text { content, .. } = candidate {
            sink2.lock().unwrap().push(content.to_string());
        }
        None
    });
    Arc::try_unwrap(sink).map(|m| m.into_inner().unwrap()).unwrap_or_default()
}

fn parts(key: &str, values: &[&str], status: &str) -> ToolCard {
    ToolCard {
        label: String::new(),
        label_key: Some(key.to_string()),
        label_values: values.iter().map(|s| s.to_string()).collect(),
        detail_key: None,
        detail_count: None,
        detail_values: Vec::new(),
        status: status.to_string(),
        change: None,
        undone: false,
        quiet: false,
    }
}

fn with_detail(mut card: ToolCard, key: &str, count: Option<i64>) -> ToolCard {
    card.detail_key = Some(key.to_string());
    card.detail_count = count;
    card
}

fn rec(role: Role, content: &str, cards: Vec<ToolCard>) -> Record {
    let mut r = Record { role, content: content.into(), reasoning: String::new(), stats: None, passages: None, images: Vec::new(), files: Vec::new(), tool_calls: None, tool_call_id: None, tool_cards: cards, sources: Vec::new(), research: None, logprobs: Vec::new() };
    let _ = &mut r;
    r
}

fn cards() -> Vec<ToolCard> {
    vec![
        with_detail(parts("Searched: {0}", &["rust version"], "done"), "{0} result", Some(2)),
        with_detail(parts("Read: {0}", &["example.com/page"], "done"), "{0} characters", Some(20)),
        parts("Saved to memory: {0}", &["Flies the DA40"], "done"),
        parts("Memory: not saved (looks like a secret)", &[], "error"),
        with_detail(parts("Searched your chats: {0}", &["lisbon"], "done"), "project.chats.word", Some(3)),
        parts("Skill: {0}", &["deploy"], "done"),
        parts("Setting up a schedule: {0}", &["Tea"], "error"),
        parts("Searching: {0}", &["tea"], "running"),
        parts("Searched: {0}", &["tea"], "done"),
        parts("Searched: {0}", &["tea"], "error"),
        ToolCard { label: "Searched: rust version".into(), label_key: None, label_values: Vec::new(), detail_key: None, detail_count: None, detail_values: Vec::new(), status: "done".into(), change: None, undone: false, quiet: false },
    ]
}

fn app_with_cards() -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    let mut assistant = rec(Role::Assistant, "The answer.", cards());
    assistant.tool_cards = cards();
    let chats = vec![ChatRecord {
        id: 7,
        title: "cards".into(),
        messages: vec![rec(Role::User, "question", Vec::new()), assistant],
        ..Default::default()
    }];
    Store { chats, next_id: 8, theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    let _ = app.update(Message::OpenChat(7));
    (app, dir)
}

#[test]
fn tool_cards_are_drawn_in_german_and_japanese() {
    let (app, _dir) = app_with_cards();
    for (lang, searched, read, memory, refused, chats, skill, schedule) in [
        ("de", "Gesucht: rust version", "Gelesen: example.com/page", "Im Speicher gespeichert: Flies the DA40",
         "Speicher: nicht gespeichert (sieht wie ein Geheimnis aus)", "3 Unterhaltungen", "Skill: deploy", "Richte einen Zeitplan ein: Tea"),
        ("ja", "検索しました：rust version", "読み取りました：example.com/page", "メモリに保存しました：Flies the DA40",
         "メモリ：保存しませんでした（秘密のようです）", "3 件のチャット", "スキル：deploy", "スケジュールを設定中：Tea"),
    ] {
        fllm_app::i18n::set_language_here(lang);
        let texts = collect(&app);
        let joined = texts.join("\n");
        for want in [searched, read, memory, refused, skill, schedule] {
            assert!(joined.contains(want), "{lang}: the window does not show {want:?} (texts: {})", texts.join(" | "));
        }
        // the detail (the title of the card in the Studio) is drawn from its key here too
        for card in cards() {
            let want = match card.detail_key.as_deref() {
                Some("{0} result") => match lang { "de" => "2 Ergebnisse", _ => "2 件の結果" },
                Some("{0} characters") => match lang { "de" => "20 Zeichen", _ => "20 文字" },
                Some("project.chats.word") => chats,
                _ => continue,
            };
            assert_eq!(card.drawn_detail(), want, "{lang}: detail of {card:?}");
        }
        assert!(!joined.contains("Searched: rust version\nGelesen"), "{lang}: english label leaked");
        fllm_app::i18n::set_language_here("en");
    }
}

#[test]
fn an_old_card_shows_its_finished_label_in_every_language() {
    let (app, _dir) = app_with_cards();
    for lang in ["de", "ja", "en"] {
        fllm_app::i18n::set_language_here(lang);
        let texts = collect(&app);
        assert!(texts.iter().any(|t| t == "Searched: rust version"), "{lang}: the old finished label is gone: {}", texts.join(" | "));
        fllm_app::i18n::set_language_here("en");
    }
}
