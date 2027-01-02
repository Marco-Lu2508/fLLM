//! Settings > Skills, scheduled tasks and skill library: the procedures the model can read, the
//! tasks it runs on a clock and the skills that come with the app (`spane-skills` of `shell.html`,
//! `skills.js` and `skilllibrary.js` of the Studio).
//!
//! The pane holds seven cards here: the list, the improvements, the form, the tasks, the task
//! form, and the two cards `skilllibrary.js` appends. The *Search of past chats* card in the
//! middle of the page is not ported — its counts and its copy come out of the browser's
//! localStorage, which this window does not have (see PARITY.md).

use crate::app::Message;
use chrono::{Datelike, Timelike};
use crate::models::card;
use crate::theme::{self, Tokens};
use iced::widget::text::Span;
use iced::widget::{button, column, container, pick_list, rich_text, row, text, text_editor, text_input, Space};
use iced::{Alignment, Element, Font, Length};

/// Whether a name is one a skill may have (`skValidName`).
pub fn valid_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    let first = bytes[0];
    if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
        return false;
    }
    bytes[1..].iter().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_')
}

/// A readable title turned into a skill name (`skSlug`): lowercase, every run of what is no name
/// a dash, no dash at the start or the end, and no longer than 64 characters.
pub fn slug(text: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in text.to_lowercase().chars() {
        // `[^a-z0-9]+` of the page is one dash — an underscore is one of those characters, too
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            out.push(c);
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out.truncate(64.min(out.len()));
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// The front matter and the body of a `SKILL.md` (`skParse`): the keys of the front matter are
/// lowercased and their quotes at the ends are taken off; text without front matter is all body.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Parsed {
    pub meta: std::collections::BTreeMap<String, String>,
    pub body: String,
}

pub fn parse(text: &str) -> Parsed {
    let mut text = text;
    if let Some(rest) = text.strip_prefix('\u{feff}') {
        text = rest;
    }
    let bytes = text.as_bytes();
    // the page's `^---\r?\n`
    let open = if bytes.starts_with(b"---\r\n") { 5 } else { 4 };
    if bytes.len() < 8 || (!bytes.starts_with(b"---\n") && !bytes.starts_with(b"---\r\n")) {
        return Parsed { meta: Default::default(), body: text.to_string() };
    }
    // the front matter ends at a line that is `---` followed by nothing or by spaces and a newline
    let mut end = None;
    let mut cursor = open;
    while cursor < bytes.len() {
        let line_end = text[cursor..]
            .find('\n')
            .map(|i| cursor + i)
            .unwrap_or(text.len());
        let line = text[cursor..line_end].trim_end_matches(['\r', ' ']);
        if line == "---" {
            end = Some((cursor + (line_end - cursor) + 1).min(text.len()));
            break;
        }
        cursor = line_end + 1;
    }
    let (front, rest) = match end {
        Some(end) => (&text[open..end], &text[end..]),
        None => return Parsed { meta: Default::default(), body: text.to_string() },
    };
    let mut meta = std::collections::BTreeMap::new();
    for line in front.lines() {
        let line = line.trim_end_matches('\r');
        if line == "---" {
            continue;
        }
        let Some(i) = line.find(':') else { continue };
        if i < 1 {
            continue;
        }
        let key = line[..i].trim().to_lowercase();
        let value = line[i + 1..].trim();
        let value = value
            .strip_prefix(['"', '\''])
            .and_then(|v| v.strip_suffix(['"', '\'']))
            .unwrap_or(value);
        meta.insert(key, value.to_string());
    }
    Parsed { meta, body: rest.to_string() }
}

/// The text of a `SKILL.md` from its parts (`skCompose`): the front matter with the three fields
/// on one line each, and a body that ends in a newline.
pub fn compose(name: &str, description: &str, when: &str, body: &str) -> String {
    fn one(s: &str) -> String {
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    }
    let mut body = body.trim_start_matches('\n').to_string();
    if !body.is_empty() && !body.ends_with('\n') {
        body.push('\n');
    }
    format!("---\nname: {}\ndescription: {}\nwhen: {}\n---\n{}", one(name), one(description), one(when), body)
}

/// The text *New from template* puts into the box (`skTemplate` of `skills.js`).
pub fn template() -> String {
    compose(
        "my-skill",
        "What this skill does, in one sentence",
        "When to use it",
        "# Title\n\n1. First step\n2. Second step\n\n## Pitfalls\n- \n",
    )
}

/// One skill as the list has it (`GET /api/studio/skills`).
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct Skill {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub when: String,
    #[serde(default)]
    pub scope: String,
}

/// What `GET /api/studio/skills` answers.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct SkillsAnswer {
    #[serde(default)]
    pub skills: Vec<Skill>,
    #[serde(default)]
    pub user_folder: String,
}

/// The line under the list (`skFolderInfo` of `skills.js`).
pub fn folder_info(answer: &SkillsAnswer) -> String {
    crate::i18n::tr("Your skills are saved in {0}.", std::slice::from_ref(&answer.user_folder))
}

/// One task as the list has it (`GET /api/studio/schedule`).
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct Task {
    #[serde(default)]
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub prompt: String,
    pub when: String,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub folder: String,
    #[serde(default)]
    pub notify: bool,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub deliver: String,
    #[serde(default)]
    pub running: bool,
    #[serde(default)]
    pub next_run: Option<i64>,
    #[serde(default)]
    pub last: Option<TaskRun>,
}

/// The last run of a task as the list shows it.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct TaskRun {
    pub time: i64,
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub delivery: Option<String>,
}

/// What `GET /api/studio/schedule` answers.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct ScheduleAnswer {
    #[serde(default)]
    pub clock_running: bool,
    #[serde(default)]
    pub note: String,
    #[serde(default)]
    pub tasks: Vec<Task>,
}

/// The line over the tasks (`#scNote`): what the server says while its clock runs, and its own
/// sentence when it does not.
pub fn schedule_note(answer: &ScheduleAnswer) -> String {
    if answer.clock_running {
        answer.note.clone()
    } else {
        crate::i18n::tr("The scheduler starts when a model is loaded. Tasks can be defined now.", &[])
    }
}

/// The chips of a task and its buttons are drawn from the task itself; this is the chip of its
/// The chip of its kind (`t.mode === 'agent' ? 'agent' : 'chat'`; a task stored by an older build
/// with the removed kind reads as chat here, it cannot run).
pub fn mode_chip(mode: &str) -> &'static str {
    match mode {
        "agent" => "agent",
        _ => "chat",
    }
}

/// The first part of where a result is also sent (`t.deliver.split(':')[0]`), or nothing when
/// nothing is set.
pub fn deliver_chip(deliver: &str) -> String {
    if deliver.is_empty() {
        return String::new();
    }
    deliver.split(':').next().unwrap_or(deliver).to_string()
}

/// What a task's line says about its runs (`render()` of `scRefreshPane`): when it runs next, when
/// it last ran and how that went — or that it has not run yet.
pub fn task_runs_line(task: &Task) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(next) = task.next_run {
        parts.push(crate::i18n::tr("Next run: {0}.", std::slice::from_ref(&when(next))));
    }
    match &task.last {
        Some(run) => {
            let state = crate::i18n::tr(if run.ok { "ok" } else { "failed" }, &[]);
            parts.push(match &run.delivery {
                Some(delivery) => crate::i18n::tr("Last run: {0} ({1}; delivery {2}).", &[when(run.time), state, delivery.clone()]),
                None => crate::i18n::tr("Last run: {0} ({1}).", &[when(run.time), state]),
            });
        }
        None => parts.push(crate::i18n::tr("Has not run yet.", &[])),
    }
    parts.join(" ")
}

/// An epoch in seconds as the page writes it (`scWhen` of `skills.js`). The Studio writes
/// `toLocaleString()` of the browser, so its shape follows the locale of that machine; this window
/// writes the shape of English (United States), which is what a browser with no other locale
/// gives: `11/14/2026, 8:45:12 PM`.
pub fn when(epoch: i64) -> String {
    let local = chrono::DateTime::from_timestamp(epoch, 0)
        .map(|dt| dt.with_timezone(&chrono::Local))
        .expect("an epoch of a task");
    let hour = local.hour() % 12;
    let hour = if hour == 0 { 12 } else { hour };
    format!(
        "{}/{}/{}, {}:{:02}:{:02} {}",
        local.month(),
        local.day(),
        local.year(),
        hour,
        local.minute(),
        local.second(),
        if local.hour() < 12 { "AM" } else { "PM" },
    )
}

/// The examples the schedule select offers (`#scWhenPresets`): the value of the first entry is the
/// placeholder of that select, which the page reads as *Examples* and never sends.
pub const WHEN_PRESETS: [&str; 6] = [
    "every 30 minutes",
    "hourly",
    "daily at 08:30",
    "weekdays at 09:00",
    "weekly on mon at 09:00",
    "*/15 9-17 * * mon-fri",
];

/// A number of installs the way the page writes it (`Number(k.installs).toLocaleString()`):
/// `1234` becomes `1,234`, and a value that is no number becomes what JavaScript writes for it.
pub fn installs_text(value: &Option<serde_json::Value>) -> String {
    let Some(value) = value else { return String::new() };
    let number = match value {
        serde_json::Value::Number(n) => n.as_f64(),
        serde_json::Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    };
    let Some(number) = number else { return "NaN".into() };
    let integer = number as i64;
    let digits = integer.abs().to_string();
    let mut grouped = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(c);
    }
    format!("{}{grouped}", if integer < 0 { "-" } else { "" })
}

/// One skill that comes with the app (`GET /api/studio/skills/library`).
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct LibrarySkill {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub when: String,
    #[serde(default)]
    pub installed: bool,
}

/// What `GET /api/studio/skills/library` answers.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct LibraryAnswer {
    #[serde(default)]
    pub skills: Vec<LibrarySkill>,
}

/// One skill of a repository (`GET /api/studio/skills/github`).
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct GithubSkill {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub path: String,
    pub url: String,
    #[serde(default)]
    pub installed: bool,
}

/// What `GET /api/studio/skills/github?repo=` answers.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct GithubAnswer {
    #[serde(default)]
    pub skills: Vec<GithubSkill>,
    #[serde(default)]
    pub repo: String,
    #[serde(default)]
    pub truncated: bool,
}

/// One skill of the directory (`GET /api/studio/skills/directory`).
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct DirectorySkill {
    pub name: String,
    pub id: String,
    #[serde(default)]
    pub installs: Option<serde_json::Value>,
    #[serde(default)]
    pub installed: bool,
}

/// What `GET /api/studio/skills/directory?…` answers.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct DirectoryAnswer {
    #[serde(default)]
    pub configured: bool,
    #[serde(default)]
    pub skills: Vec<DirectorySkill>,
}

/// What a task answered the last times (`GET /api/studio/schedule/results`).
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct ResultsAnswer {
    #[serde(default)]
    pub results: Vec<TaskResult>,
}

/// One of those answers: when it ran, how long it took and what came out of it.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct TaskResult {
    pub time: i64,
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub seconds: f64,
    #[serde(default)]
    pub text: String,
}

/// What `GET /api/studio/schedule/check` answers.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct CheckAnswer {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub next: Vec<i64>,
    #[serde(default)]
    pub error: Option<String>,
}

/// One answer of a task as the page writes it under the task (`scShowResults`): when it ran, how
/// it went and how long it took.
pub fn result_line(answer: &TaskResult) -> String {
    // `(${r.seconds}s)` of `scShowResults`: the seconds carry their unit
    format!(
        "{} - {} ({}s)",
        when(answer.time),
        if answer.ok { "ok" } else { "failed" },
        answer.seconds
    )
}

/// What the Results button of one task has read so far (the page shows its answers in a box it
/// toggles under the row).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResultsState {
    pub shown: bool,
    pub filled: Option<Result<Vec<TaskResult>, String>>,
}

/// The dialog before something is taken away (`askDialog({title, text, ok, danger})`): its
/// question, the sentence under it, and the two buttons the caller brings.
pub fn delete_window<'a>(
    t: Tokens,
    title: String,
    sentence: String,
    ok: Message,
    cancel: Message,
) -> Element<'a, Message> {
    let window = container(
        column![
            text(crate::i18n::tr(&title, &[])).size(16).font(crate::models::bold()),
            text(sentence).size(13).color(t.fg_soft),
            row![
                Space::new().width(Length::Fill),
                button(text(crate::i18n::tr("Cancel", &[])).size(13))
                    .on_press(cancel)
                    .padding([6, 12])
                    .style(theme::ghost_button(t)),
                button(text(crate::i18n::tr("Delete", &[])).size(13))
                    .on_press(ok)
                    .padding([6, 12])
                    .style(move |_, status| {
                        let hovered = matches!(status, button::Status::Hovered | button::Status::Pressed);
                        button::Style {
                            background: Some(iced::Background::Color(if hovered { t.fill_hover } else { t.fill })),
                            text_color: t.danger,
                            border: iced::border::rounded(8),
                            ..Default::default()
                        }
                    }),
            ]
            .spacing(8),
        ]
        .spacing(14),
    )
    .padding(16)
    .width(460)
    .style(theme::card(t, theme::R_LG, false));
    container(iced::widget::opaque(window))
        .center_x(Length::Fill)
        .center_y(Length::Fill)
        .width(Length::Fill)
        .height(Length::Fill)
        .padding(24)
        .into()
}

/// The part of the system prompt that names the skills (`skIndexText` of `skills.js`):
/// one line each, capped; empty when there are none.
pub fn index_text(skills: &[Skill]) -> String {
    let list: Vec<&Skill> = skills.iter().filter(|s| valid_name(&s.name)).collect();
    if list.is_empty() {
        return String::new();
    }
    let head = "Skills are saved step-by-step procedures. When the task matches one, call the skill tool with action \"read\" and its name first, then follow it. Available skills:";
    let mut out = head.to_string();
    let mut shown = 0;
    for s in list.iter() {
        let desc: String = s.description.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(140).collect();
        let when = if s.when.is_empty() { String::new() } else { format!(" (use when: {})", s.when.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(100).collect::<String>()) };
        let line = format!("\n- {}: {}{}", s.name, desc, when);
        if shown >= 40 || out.len() + line.len() > 1800 {
            break;
        }
        out.push_str(&line);
        shown += 1;
    }
    if shown < list.len() {
        // the model reads this list: it stays English in every interface language
        out.push_str(&format!("\n({} more: call the skill tool with action \"list\")", list.len() - shown));
    }
    out
}

/// The dialog before a task the model asked for is saved (`askDialog` of
/// `fllmScheduleToolRun`): the summary, and **Schedule** / **Cancel**.
pub fn schedule_window<'a>(t: Tokens, summary: String, ok: Message, cancel: Message) -> Element<'a, Message> {
    let window = container(
        column![
            text(crate::i18n::tr("Schedule this task?", &[])).size(16).font(crate::models::bold()),
            text(summary).size(13).color(t.fg_soft),
            row![
                Space::new().width(Length::Fill),
                button(text(crate::i18n::tr("Cancel", &[])).size(13))
                    .on_press(cancel)
                    .padding([6, 12])
                    .style(theme::ghost_button(t)),
                button(text(crate::i18n::tr("Schedule task", &[])).size(13))
                    .on_press(ok)
                    .padding([6, 12])
                    .style(theme::primary_button(t)),
            ]
            .spacing(8),
        ]
        .spacing(14),
    )
    .padding(16)
    .width(520)
    .style(theme::card(t, theme::R_LG, false));
    container(iced::widget::opaque(window))
        .center_x(Length::Fill)
        .center_y(Length::Fill)
        .width(Length::Fill)
        .height(Length::Fill)
        .padding(24)
        .into()
}

/// The data the seven cards need (`spane-skills` of the page; the *Search of past chats* card in
/// the middle of the Studio's pane is not ported, see the top of this file).
#[derive(Clone, Copy)]
pub struct SkillsView<'a> {
    /// Card 1: the list, the line under it and the sentence that replaces it.
    pub skills: &'a [Skill],
    pub folder_info: &'a str,
    pub list_say: &'a str,
    /// Card 3: the form that writes one.
    pub name: &'a str,
    pub text: &'a text_editor::Content,
    /// Cards 4 and 5: the tasks, what their Results buttons read and the form over them.
    pub schedule_note: &'a str,
    pub tasks: &'a [Task],
    pub tasks_say: &'a str,
    pub results: &'a std::collections::HashMap<String, ResultsState>,
    /// Card 5: the task form (`scFill` of the page — *New task*, *Edit the task*).
    pub task_name: &'a str,
    pub task_prompt: &'a text_editor::Content,
    pub task_when: &'a str,
    pub task_preview: &'a str,
    pub task_deliver: &'a str,
    pub task_notify: bool,
    pub task_enabled: bool,
    pub task_editing: bool,
    /// Cards 6 and 7: the skills that come with the app and the finder. The sentence that
    /// replaces the library list when it could not be read sits beside the one under it — the
    /// page writes the first into the list and the second into its own line.
    pub library: &'a [LibrarySkill],
    pub library_list_say: &'a str,
    pub library_say: &'a str,
    pub import_url: &'a str,
    pub repo: &'a str,
    pub repo_say: &'a str,
    pub github: &'a [GithubSkill],
    pub directory: &'a [DirectorySkill],
    pub directory_q: &'a str,
    pub dir_view: &'a str,
    pub dir_token: &'a str,
}

/// The three views of the directory select (`#skDirView`): the name in the request and the label.
pub const VIEWS: [(&str, &str); 3] = [("all-time", "Most installed"), ("trending", "Trending"), ("hot", "Hot")];

/// The label of a view of the select.
pub fn view_label(id: &str) -> &'static str {
    VIEWS.iter().find(|(name, _)| *name == id).map(|(_, label)| *label).unwrap_or("Most installed")
}

/// A text box of the cards (`ui-input mono`).
fn input<'a>(
    t: Tokens,
    placeholder: &'a str,
    value: &'a str,
    typed: fn(String) -> Message,
) -> Element<'a, Message> {
    let shown_placeholder = if placeholder.is_empty() { String::new() } else { crate::i18n::tr(placeholder, &[]) };
    text_input(&shown_placeholder, value)
        .on_input(typed)
        .size(13)
        .padding([6, 10])
        .font(Font::MONOSPACE)
        .style(move |_, status| text_input::Style {
            background: iced::Background::Color(t.surface_2),
            border: iced::Border {
                radius: 8.0.into(),
                width: 1.0,
                color: if matches!(status, text_input::Status::Focused { .. }) { t.fg_soft } else { t.separator },
            },
            icon: t.muted,
            placeholder: t.muted,
            value: t.fg,
            selection: t.primary_soft,
        })
        .into()
}

pub(crate) fn editor_style<'a>(t: Tokens) -> impl Fn(&iced::Theme, text_editor::Status) -> text_editor::Style + 'a {
    move |_, status| text_editor::Style {
        background: iced::Background::Color(t.surface_2),
        border: iced::Border {
            radius: 8.0.into(),
            width: 1.0,
            color: if matches!(status, text_editor::Status::Focused { .. }) { t.fg_soft } else { t.separator },
        },
        placeholder: t.muted,
        value: t.fg,
        selection: iced::Color { a: 0.35, ..t.primary },
    }
}

/// The description of *Scheduled tasks*, with the sentence the page writes in `<strong>`.
pub const TASKS_HELP: &str = "A task runs a prompt on a schedule and keeps the last results here. Tasks run only while the app is running; a run that was missed while it was closed is not made up.";

fn tasks_help_spans() -> Vec<Span<'static, String>> {
    vec![
        Span::new(crate::i18n::tr("A task runs a prompt on a schedule and keeps the last results here. ", &[])),
        Span::new(crate::i18n::tr("Tasks run only while the app is running", &[])).font(Font { weight: iced::font::Weight::Semibold, ..Font::DEFAULT }),
        Span::new(crate::i18n::tr("; a run that was missed while it was closed is not made up.", &[])),
    ]
}

/// The line between two rows (`border-bottom` of the page).
fn divider(t: Tokens) -> Element<'static, Message> {
    container(Space::new())
        .width(Length::Fill)
        .height(Length::Fixed(1.0))
        .style(move |_| container::Style {
            background: Some(iced::Background::Color(t.separator)),
            ..Default::default()
        })
        .into()
}

/// A small button of a row (`.btn-xs` of the page).
fn small_button(t: Tokens, label: &'static str, message: Message) -> Element<'static, Message> {
    button(text(crate::i18n::tr(label, &[])).size(12))
        .on_press(message)
        .padding([2, 8])
        .style(theme::ghost_button(t))
        .into()
}

/// The chip the rows carry (`.quant-chip`).
fn chip(t: Tokens, label: String) -> Element<'static, Message> {
    container(text(label).size(11).color(t.fg_soft))
        .padding([1, 6])
        .style(theme::chip(t))
        .into()
}

/// Card 1 of the pane: the skills of the user.
fn skills_card<'a>(t: Tokens, v: &SkillsView<'a>) -> Element<'a, Message> {
    let mut body = column![].spacing(10);
    body = body.push(
        text(crate::i18n::tr("A skill is a saved procedure (a Markdown file): when a task matches one, the model reads it with the skill tool and follows it.", &[]))
            .size(13)
            .color(t.fg_soft),
    );
    if !v.list_say.is_empty() {
        body = body.push(text(v.list_say).size(13).color(t.fg_soft));
    } else if v.skills.is_empty() {
        body = body.push(
            text(crate::i18n::tr("No skills yet. Write one below, or let the model propose one after a long task.", &[]))
                .size(13)
                .color(t.fg_soft),
        );
    } else {
        let mut list = column![].spacing(0);
        for skill in v.skills {
            list = list.push(skill_row(t, skill));
        }
        body = body.push(list);
    }
    if !v.folder_info.is_empty() {
        body = body.push(text(v.folder_info).size(12).color(t.muted));
    }
    card(t, "Skills", body.into())
}

/// One skill of the list: its name, the buttons of its row and what it is for.
fn skill_row<'a>(t: Tokens, skill: &'a Skill) -> Element<'a, Message> {
    let mut head = row![
        text(skill.name.clone()).size(13).color(t.fg),
        Space::new().width(Length::Fill),
    ]
    .spacing(8)
    .align_y(Alignment::Center);
    head = head.push(small_button(t, "Edit", Message::SkEdit(skill.name.clone())));
    head = head.push(small_button(t, "Delete", Message::SkDelete(skill.name.clone())));
    let mut description = skill.description.clone();
    if !skill.when.is_empty() {
        description.push_str(&crate::i18n::tr(" Use when: {0}", std::slice::from_ref(&skill.when)));
    }
    column![
        head,
        text(description).size(12).color(t.fg_soft),
        divider(t),
    ]
    .spacing(4)
    .padding([4, 0])
    .into()
}

/// Card 3 of the pane: the form that writes a skill (`Write a skill`).
fn write_card<'a>(t: Tokens, v: &SkillsView<'a>) -> Element<'a, Message> {
    let mut body = column![].spacing(10);
    body = body.push(
        row![
            input(t, "name (lowercase, dashes)", v.name, Message::SkName),
        ]
        .spacing(8)
        .align_y(Alignment::Center),
    );
    body = body.push(
        text_editor(v.text)
            .on_action(Message::SkText)
            .placeholder("---")
            .padding(10)
            .size(13)
            .font(Font::MONOSPACE)
            .height(Length::Fixed(220.0))
            .style(editor_style(t)),
    );
    body = body.push(
        row![
            button(text(crate::i18n::tr("Save skill", &[])).size(13))
                .on_press(Message::SkSave)
                .padding([6, 12])
                .style(theme::primary_button(t)),
            button(text(crate::i18n::tr("New from template", &[])).size(13))
                .on_press(Message::SkNew)
                .padding([6, 12])
                .style(theme::ghost_button(t)),
        ]
        .spacing(6),
    );
    card(t, "Write a skill", body.into())
}

/// Card 4 of the pane: what runs on a clock (`Scheduled tasks`).
fn tasks_card<'a>(t: Tokens, v: &SkillsView<'a>) -> Element<'a, Message> {
    let mut body = column![].spacing(10);
    // one paragraph with its bold sentence in the middle (`<strong>` on the page)
    body = body.push(rich_text(tasks_help_spans()).size(13).color(t.fg_soft));
    if !v.schedule_note.is_empty() {
        body = body.push(text(v.schedule_note).size(12).color(t.fg_soft));
    }
    if !v.tasks_say.is_empty() {
        body = body.push(text(v.tasks_say).size(13).color(t.fg_soft));
    } else if v.tasks.is_empty() {
        body = body.push(text(crate::i18n::tr("No scheduled tasks yet.", &[])).size(13).color(t.fg_soft));
    } else {
        let mut list = column![].spacing(0);
        for task in v.tasks {
            list = list.push(task_row(t, task, v.results.get(&task.id)));
        }
        body = body.push(list);
    }
    card(t, "Scheduled tasks", body.into())
}

/// One task of the list: what it is called, when it runs, and the four buttons of its row.
fn task_row<'a>(
    t: Tokens,
    task: &'a Task,
    results: Option<&'a ResultsState>,
) -> Element<'a, Message> {
    let mut head = row![text(task.name.clone()).size(13).color(t.fg)]
        .spacing(6)
        .align_y(Alignment::Center);
    head = head.push(chip(t, task.when.clone()));
    head = head.push(chip(t, mode_chip(&task.mode).to_string()));
    if !task.deliver.is_empty() {
        head = head.push(chip(t, deliver_chip(&task.deliver)));
    }
    if !task.enabled {
        head = head.push(chip(t, "off".into()));
    }
    if task.running {
        head = head.push(text(crate::i18n::tr("running", &[])).size(12).color(t.primary));
    }
    head = head.push(Space::new().width(Length::Fill));
    head = head.push(small_button(t, "Run now", Message::ScAction("run".into(), task.id.clone())));
    head = head.push(small_button(t, "Results", Message::ScAction("results".into(), task.id.clone())));
    head = head.push(small_button(t, "Edit", Message::ScAction("edit".into(), task.id.clone())));
    head = head.push(small_button(t, "Delete", Message::ScAction("remove".into(), task.id.clone())));

    let description = task_runs_line(task);
    let mut body = column![head, text(description).size(12).color(t.fg_soft)].spacing(4);

    // the answers of the task, in the box the Results button toggles
    if let Some(state) = results.filter(|state| state.shown) {
        match &state.filled {
            None => {}
            Some(Err(reason)) => body = body.push(text(reason.clone()).size(12).color(t.fg_soft)),
            Some(Ok(list)) if list.is_empty() => {
                body = body.push(text(crate::i18n::tr("No results yet.", &[])).size(12).color(t.fg_soft));
            }
            Some(Ok(list)) => {
                let mut answers = column![].spacing(6);
                for answer in list {
                    answers = answers.push(
                        column![
                            text(result_line(answer))
                            .size(12)
                            .color(t.fg),
                            text(answer.text.clone()).size(12).font(Font::MONOSPACE).color(t.fg_soft),
                        ]
                        .spacing(2),
                    );
                }
                body = body.push(answers);
            }
        }
    }
    column![body, divider(t)].spacing(6).padding([4, 0]).into()
}

/// `models::card` with a title that is built on the spot: the task form changes between *New
/// task* and *Edit the task*, so its title is owned instead of borrowed from the page.
fn titled_card<'a>(t: Tokens, title: String, body: Element<'a, Message>) -> Element<'a, Message> {
    container(column![text(crate::i18n::tr(&title, &[])).size(13).color(t.fg_soft), body].spacing(12))
        .padding(16)
        .width(Length::Fill)
        .style(theme::card(t, theme::R_LG, false))
        .into()
}

/// One field of the task form (`app-card-item column` of the page).
fn field<'a>(t: Tokens, title: &'a str, control: Element<'a, Message>) -> Element<'a, Message> {
    let head: Element<'a, Message> = if title.is_empty() {
        column![].into()
    } else {
        text(crate::i18n::tr(title, &[]))
            .size(13)
            .color(t.fg)
            .font(Font { weight: iced::font::Weight::Semibold, ..Font::DEFAULT })
            .into()
    };
    column![head, control]
    .spacing(6)
    .into()
}

/// One of the boxes of the task form (`textarea`).
fn area<'a>(
    t: Tokens,
    content: &'a text_editor::Content,
    placeholder: &'a str,
    action: fn(text_editor::Action) -> Message,
    height: f32,
) -> Element<'a, Message> {
    text_editor(content)
        .on_action(action)
        .placeholder(crate::i18n::tr(placeholder, &[]))
        .padding(8)
        .size(13)
        .font(Font::MONOSPACE)
        .height(Length::Fixed(height))
        .style(editor_style(t))
        .into()
}

/// A switch of these cards (`ui-switch` of the page): the title and the two sides.
fn switch<'a>(
    t: Tokens,
    title: &'a str,
    on: bool,
    message: fn(bool) -> Message,
) -> Element<'a, Message> {
    row![
        text(crate::i18n::tr(title, &[])).size(13).color(t.fg),
        Space::new().width(Length::Fill),
        crate::settings::segmented(
            t,
            vec![("On", on, message(true)), ("Off", !on, message(false))],
        ),
    ]
    .spacing(8)
    .align_y(Alignment::Center)
    .into()
}

/// Card 5 of the pane: the form that writes a task (`New task`, *Edit the task* while one is
/// chosen).
fn task_form_card<'a>(t: Tokens, v: &SkillsView<'a>) -> Element<'a, Message> {
    let mut body = column![].spacing(10);
    body = body.push(field(t, "Name", input(t, "", v.task_name, Message::ScName)));
    body = body.push(field(
        t,
        "Prompt",
        area(
            t,
            v.task_prompt,
            "Summarise the open issues in this folder's TODO.md",
            Message::ScPrompt,
            92.0,
        ),
    ));
    body = body.push(
        row![
            input(t, "daily at 08:30", v.task_when, Message::ScWhen),
            pick_list(
                WHEN_PRESETS.iter().map(|p| crate::i18n::tr(p, &[])).collect::<Vec<String>>(),
                Some(crate::i18n::tr("Examples", &[])),
                |preset: String| {
                    let value = WHEN_PRESETS
                        .iter()
                        .find(|p| crate::i18n::tr(p, &[]) == preset)
                        .map(|p| (*p).to_string())
                        .unwrap_or(preset);
                    Message::ScPreset(value)
                },
            )
            .padding([6, 10]),
        ]
        .spacing(6)
        .align_y(Alignment::Center),
    );
    if !v.task_preview.is_empty() {
        body = body.push(text(v.task_preview).size(12).color(t.fg_soft));
    }
    body = body.push(
        text(crate::i18n::tr("Also accepted: \"every 2 hours\", \"hourly at :15\", or a cron line (minute hour day month weekday). Local time.", &[]))
            .size(12)
            .color(t.fg_soft),
    );
    body = body.push(field(
        t,
        "Also send the result to (webhook, ntfy or Telegram)",
        input(
            t,
            "webhook:https://... | ntfy:https://ntfy.host/topic | telegram:CHAT_ID",
            v.task_deliver,
            Message::ScDeliver,
        ),
    ));
    body = body.push(
        text(crate::i18n::tr("Empty: only here. Telegram needs the bot token in FLLM_TELEGRAM_TOKEN on the server; the token is never stored in the task. The last result shows whether the delivery worked.", &[]))
            .size(12)
            .color(t.fg_soft),
    );
    body = body.push(switch(t, "Desktop notification when a result is ready", v.task_notify, Message::ScNotify));
    body = body.push(switch(t, "Enabled", v.task_enabled, Message::ScEnabled));
    body = body.push(
        row![
            button(text(crate::i18n::tr("Save task", &[])).size(13))
                .on_press(Message::ScSave)
                .padding([6, 12])
                .style(theme::primary_button(t)),
            button(text(crate::i18n::tr("Clear", &[])).size(13))
                .on_press(Message::ScClear)
                .padding([6, 12])
                .style(theme::ghost_button(t)),
        ]
        .spacing(6),
    );
    let title = if v.task_editing { "Edit the task".to_string() } else { "New task".to_string() };
    titled_card(t, title, body.into())
}

/// Card 6 of the pane: what comes with the app, and the box that imports one from a URL
/// (`skilllibrary.js` appends this card to the pane).
fn library_card<'a>(t: Tokens, v: &SkillsView<'a>) -> Element<'a, Message> {
    let mut body = column![].spacing(10);
    body = body.push(
        text(crate::i18n::tr("One click writes them into your skills folder — as a normal file you can change afterwards.", &[]))
            .size(13)
            .color(t.fg_soft),
    );
    if !v.library_list_say.is_empty() {
        // a read that failed writes its sentence where the list was
        body = body.push(text(v.library_list_say).size(13).color(t.fg_soft));
    } else if v.library.is_empty() {
        body = body.push(text(crate::i18n::tr("The library is empty.", &[])).size(13).color(t.fg_soft));
    } else {
        let mut list = column![].spacing(0);
        for skill in v.library {
            list = list.push(library_row(t, skill));
        }
        body = body.push(list);
    }
    body = body.push(
        row![
            input(
                t,
                "https://raw.githubusercontent.com/you/repo/main/SKILL.md",
                v.import_url,
                Message::LibUrl,
            ),
            button(text(crate::i18n::tr("Import from URL", &[])).size(13))
                .on_press(Message::LibImport)
                .padding([6, 12])
                .style(theme::secondary_button(t)),
        ]
        .spacing(6)
        .align_y(Alignment::Center),
    );
    if !v.library_say.is_empty() {
        body = body.push(text(v.library_say).size(11).font(Font::MONOSPACE).color(t.fg_soft));
    }
    card(t, "Skills that come with the app", body.into())
}

/// One skill of the library: what it is for, and the button that writes it into the folder.
fn library_row<'a>(t: Tokens, skill: &'a LibrarySkill) -> Element<'a, Message> {
    let mut head = row![text(skill.name.clone()).size(12).color(t.fg)]
        .push(Space::new().width(Length::Fill))
        .align_y(Alignment::Center);
    let action: Element<'a, Message> = if skill.installed {
        // the button of the page is there and says *installed*, but does nothing (no `on_press`)
        button(text(crate::i18n::tr("installed", &[])).size(12))
            .padding([2, 8])
            .style(theme::ghost_button(t))
            .into()
    } else {
        button(text(crate::i18n::tr("Install", &[])).size(12))
            .on_press(Message::LibInstall(skill.name.clone()))
            .padding([2, 8])
            .style(theme::secondary_button(t))
            .into()
    };
    head = head.push(action);
    column![
        head,
        text(skill.description.clone()).size(12).color(t.fg_soft),
        text(format!("when: {}", skill.when)).size(11).color(t.fg_soft),
        divider(t),
    ]
    .spacing(4)
    .padding([4, 0])
    .into()
}

/// The description of *Find skills on GitHub*, with its link to the directory (`#skFindWeb`).
pub const FINDER_HELP: &str = "Skills are folders with a SKILL.md in a GitHub repository, for example anthropics/skills or vercel-labs/skills. Type the repository (or paste the command of a skills directory) to see what it offers. A skill is a text file that tells the assistant how to do something: read it before you install it. Browse the directory at skills.sh";

fn finder_spans(link_colour: Option<iced::Color>) -> Vec<Span<'static, String>> {
    let browse = Span::new(crate::i18n::tr("Browse the directory at skills.sh", &[]));
    vec![
        Span::new(crate::i18n::tr("Skills are folders with a SKILL.md in a GitHub repository, for example anthropics/skills or vercel-labs/skills. Type the repository (or paste the command of a skills directory) to see what it offers. A skill is a text file that tells the assistant how to do something: read it before you install it. ", &[])),
        Span {
            link: Some("https://www.skills.sh/".into()),
            underline: true,
            color: link_colour,
            ..browse
        },
    ]
}

/// Card 7 of the pane: the skills of a repository and the directory of skills.sh
/// (`skilllibrary.js` appends this card after the one above it).
fn finder_card<'a>(t: Tokens, v: &SkillsView<'a>) -> Element<'a, Message> {
    let mut body = column![].spacing(10);
    body = body.push(rich_text(finder_spans(Some(t.primary))).size(13).color(t.fg_soft));
    body = body.push(
        row![
            input(t, "owner/repo", v.repo, Message::RepoQuery),
            button(text(crate::i18n::tr("Show skills", &[])).size(13))
                .on_press(Message::RepoGo)
                .padding([6, 12])
                .style(theme::secondary_button(t)),
        ]
        .spacing(6)
        .align_y(Alignment::Center),
    );
    for skill in v.github {
        // the row shows what the repository says about it, or where the file stands (`k.description
        // || k.path`)
        let detail = if skill.description.is_empty() {
            skill.path.clone()
        } else {
            skill.description.clone()
        };
        body = body.push(installable_row(
            t,
            &skill.name,
            &detail,
            skill.installed,
            Message::GithubInstall(skill.url.clone(), skill.name.clone()),
        ));
    }
    for skill in v.directory {
        let mut detail = skill.id.clone();
        let installs = installs_text(&skill.installs);
        if !installs.is_empty() {
            detail.push_str(&crate::i18n::tr(" · {0} installs", std::slice::from_ref(&installs)));
        }
        body = body.push(installable_row(
            t,
            &skill.name,
            &detail,
            skill.installed,
            Message::DirInstall(skill.id.clone()),
        ));
    }

    // `<details>` of the page: the directory is drawn open
    body = body.push(
        column![
            text(crate::i18n::tr("Search the skills.sh directory from here (needs a Vercel token)", &[]))
                .size(12)
                .color(t.fg_soft),
            text(crate::i18n::tr("skills.sh lets you search and see the most installed skills when you send a token of a Vercel project with OIDC Federation turned on (vercel env pull writes it as VERCEL_OIDC_TOKEN). The token is saved on this computer only, never shown again, and expires after about 12 hours. Without it, the GitHub search above does the same job for a repository you name.", &[]))
                .size(12)
                .color(t.fg_soft),
            row![
                input(t, "Vercel token", v.dir_token, Message::DirToken),
                button(text(crate::i18n::tr("Save token", &[])).size(13))
                    .on_press(Message::DirTokenSave)
                    .padding([6, 12])
                    .style(theme::secondary_button(t)),
                button(text(crate::i18n::tr("Remove it", &[])).size(13))
                    .on_press(Message::DirTokenRemove)
                    .padding([6, 12])
                    .style(theme::ghost_button(t)),
            ]
            .spacing(6)
            .align_y(Alignment::Center),
            row![
                input(t, "Search skills (empty: the most installed)", v.directory_q, Message::DirQuery),
                pick_list(
                    VIEWS.iter().map(|(_, l)| crate::i18n::tr(l, &[])).collect::<Vec<String>>(),
                    Some(crate::i18n::tr(view_label(v.dir_view), &[])),
                    |label: String| Message::DirView(
                        VIEWS
                            .iter()
                            .find(|(_, l)| crate::i18n::tr(l, &[]) == label)
                            .map(|(id, _)| id.to_string())
                            .unwrap_or_else(|| "all-time".into()),
                    ),
                )
                .padding([6, 10]),
                button(text(crate::i18n::tr("Search", &[])).size(13))
                    .on_press(Message::DirGo)
                    .padding([6, 12])
                    .style(theme::secondary_button(t)),
            ]
            .spacing(6)
            .align_y(Alignment::Center),
        ]
        .spacing(8),
    );
    if !v.repo_say.is_empty() {
        body = body.push(text(v.repo_say).size(11).font(Font::MONOSPACE).color(t.fg_soft));
    }
    card(t, "Find skills on GitHub", body.into())
}

/// One row of a list that offers an Install button — of a repository, of the directory or of the
/// library (the page writes all three the same way).
fn installable_row<'a>(
    t: Tokens,
    name: &str,
    detail: &str,
    installed: bool,
    install: Message,
) -> Element<'a, Message> {
    let name = name.to_string();
    let detail = detail.to_string();
    let mut head = row![text(name).size(12).color(t.fg)]
        .push(Space::new().width(Length::Fill))
        .align_y(Alignment::Center);
    let action: Element<'a, Message> = if installed {
        button(text(crate::i18n::tr("installed", &[])).size(12)).padding([2, 8]).style(theme::ghost_button(t)).into()
    } else {
        button(text(crate::i18n::tr("Install", &[])).size(12))
            .on_press(install)
            .padding([2, 8])
            .style(theme::secondary_button(t))
            .into()
    };
    head = head.push(action);
    column![head, text(detail).size(12).color(t.fg_soft), divider(t)]
        .spacing(4)
        .padding([4, 0])
        .into()
}

/// The seven cards of `spane-skills`, in the order the page builds them.
pub fn section<'a>(t: Tokens, v: SkillsView<'a>, past: Element<'a, Message>) -> Element<'a, Message> {
    column![
        skills_card(t, &v),
        write_card(t, &v),
        tasks_card(t, &v),
        task_form_card(t, &v),
        library_card(t, &v),
        finder_card(t, &v),
        past,
    ]
    .spacing(14)
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule of a skill name, and a title turned into one (`skValidName`, `skSlug`).
    #[test]
    fn a_name_is_lowercase_with_dashes_and_at_most_64_characters() {
        assert!(valid_name("my-skill"));
        assert!(valid_name("skill_2"));
        assert!(valid_name("9lives"));
        assert!(!valid_name(""), "empty");
        assert!(!valid_name("-start"), "the first character has to be a letter or a digit");
        assert!(!valid_name("Upper"), "uppercase");
        assert!(!valid_name("with space"));
        assert!(!valid_name(&"a".repeat(65)), "64 at most");

        assert_eq!(slug("My Skill!"), "my-skill");
        assert_eq!(slug("  --Hello, World--  "), "hello-world");
        assert_eq!(slug("___"), "", "no name character is a dash, and a dash alone is nothing");
        assert_eq!(slug(&"x".repeat(100)), "x".repeat(64), "capped at 64");
        assert_eq!(slug(&format!("{}-", "x".repeat(70))), "x".repeat(64), "no dash at the end of a cap");
    }

    /// The front matter of a `SKILL.md` and the text that builds one back (`skParse`, `skCompose`).
    #[test]
    fn the_front_matter_round_trips_through_parse_and_compose() {
        let text = "---\nname: my-skill\ndescription: \"What it does\"\nwhen: When to use it\n---\n1. Step\n";
        let parsed = parse(text);
        assert_eq!(parsed.meta.get("name").map(String::as_str), Some("my-skill"));
        assert_eq!(parsed.meta.get("description").map(String::as_str), Some("What it does"), "the quotes at the ends are taken off");
        assert_eq!(parsed.meta.get("when").map(String::as_str), Some("When to use it"));
        assert_eq!(parsed.body, "1. Step\n", "the body starts after the second ---");

        // a file without front matter is body from the first character
        let plain = parse("# Title\n1. Step\n");
        assert!(plain.meta.is_empty());
        assert_eq!(plain.body, "# Title\n1. Step\n");

        // a byte order mark at the start is not part of the text
        assert!(parse("\u{feff}---\nname: bom\n---\nx").meta.contains_key("name"));

        // keys are lowercased, and a line without a colon is no field
        let odd = parse("---\nNAME: kept\n---\nnote");
        assert_eq!(odd.meta.get("name").map(String::as_str), Some("kept"));

        let composed = compose("my-skill", "What\n  it does", "When to use it", "1. Step");
        assert_eq!(
            composed,
            "---\nname: my-skill\ndescription: What it does\nwhen: When to use it\n---\n1. Step\n",
            "a description over two lines becomes one, and the body ends in a newline"
        );
    }

    /// *New from template* writes the file the Studio writes (`skTemplate`).
    #[test]
    fn the_template_is_the_one_of_the_page() {
        let text = template();
        assert_eq!(
            text,
            "---\nname: my-skill\ndescription: What this skill does, in one sentence\nwhen: When to use it\n---\n# Title\n\n1. First step\n2. Second step\n\n## Pitfalls\n- \n"
        );
        assert_eq!(parse(&text).meta.get("name").map(String::as_str), Some("my-skill"));
    }

    /// The chips of a task and the line under it (`mode_chip`, `deliver_chip`, `task_runs_line`).
    #[test]
    fn a_task_is_told_by_its_chips_and_its_runs() {
        assert_eq!(mode_chip("agent"), "agent");
        assert_eq!(mode_chip("learn"), "chat", "a stored task of the removed kind has no chip of its own");
        assert_eq!(mode_chip("chat"), "chat");
        assert_eq!(mode_chip("something else"), "chat");
        assert_eq!(deliver_chip(""), "", "nothing to send to is no chip");
        assert_eq!(deliver_chip("telegram:1234"), "telegram", "the first part before the colon");
        assert_eq!(deliver_chip("webhook:https://x/y"), "webhook");

        let task = Task { name: "morning".into(), when: "daily at 08:30".into(), ..Default::default() };
        assert_eq!(task_runs_line(&task), "Has not run yet.");
        let with_next = Task { next_run: Some(1_700_000_000), ..task.clone() };
        assert!(
            task_runs_line(&with_next).starts_with("Next run: "),
            "{}",
            task_runs_line(&with_next)
        );
        let ran = Task {
            last: Some(TaskRun { time: 1_700_000_000, ok: true, delivery: None }),
            ..with_next.clone()
        };
        assert!(
            task_runs_line(&ran).ends_with("(ok)."),
            "{}",
            task_runs_line(&ran)
        );
        let refused = Task {
            last: Some(TaskRun { time: 1_700_000_000, ok: false, delivery: Some("401".into()) }),
            ..ran
        };
        assert!(
            task_runs_line(&refused).ends_with("(failed; delivery 401)."),
            "{}",
            task_runs_line(&refused)
        );
    }

    /// The line of one answer under its task (`scShowResults`).
    #[test]
    fn an_answer_says_when_it_ran_how_it_went_and_how_long_it_took() {
        assert_eq!(
            result_line(&TaskResult {
                time: 1_699_990_000,
                ok: true,
                seconds: 1.5,
                text: String::new(),
            }),
            format!("{} - ok (1.5s)", when(1_699_990_000))
        );
        assert_eq!(
            result_line(&TaskResult {
                time: 0,
                ok: false,
                seconds: 12.0,
                text: String::new(),
            }),
            "1/1/1970, 12:00:00 AM - failed (12s)",
            "a whole number of seconds is written without a dot, as JavaScript writes it"
        );
    }

    /// A number of installs is written the way the page writes it (`toLocaleString`).
    #[test]
    fn the_installs_of_a_skill_are_grouped_by_thousands() {
        assert_eq!(installs_text(&None), "", "a value that is not there is no number");
        assert_eq!(installs_text(&Some(serde_json::json!(12))), "12");
        assert_eq!(installs_text(&Some(serde_json::json!(1234))), "1,234");
        assert_eq!(installs_text(&Some(serde_json::json!(1234567))), "1,234,567");
        assert_eq!(installs_text(&Some(serde_json::json!("1234"))), "1,234", "a number as text counts");
        assert_eq!(installs_text(&Some(serde_json::json!("many"))), "NaN", "JavaScript writes NaN");
    }
}
