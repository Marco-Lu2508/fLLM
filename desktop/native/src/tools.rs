//! The tools of a chat: what is offered, how a call runs and what the answer carries back (the
//! Studio's tools.js — every function here is checked against that code, the fixtures are
//! produced by `ctRunTool` itself with a mock server).

use crate::memory::Change;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::future::Future;
use std::pin::Pin;

/// How many rounds of tool calls an answer may run (`CT_MAX_ROUNDS`).
pub const MAX_ROUNDS: usize = 5;
/// How many calls of one round are honoured (`CT_MAX_CALLS`).
pub const MAX_CALLS: usize = 4;

/// What a bad call is told to look like (`CT_EXAMPLE`).
pub fn example(name: &str) -> &'static str {
    match name {
        "web_search" => "{\"query\": \"latest stable version of Rust\"}",
        "web_fetch" => "{\"url\": \"https://example.com/page\"}",
        "memory" => "{\"action\": \"add\", \"text\": \"Prefers metric units\"}",
        "search_chats" => "{\"query\": \"trip to Lisbon\"}",
        "skill" => "{\"action\": \"read\", \"name\": \"release-checklist\"}",
        "schedule" => "{\"name\": \"Morning news\", \"prompt\": \"Summarise the top technology news\", \"when\": \"daily at 08:00\"}",
        _ => "{}",
    }
}

/// What one tool call may put into the answer: `per` for one result, `left` for all of them
/// (`ctBudget`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub per: usize,
    pub left: usize,
}

/// The budget of an answer for a model with `max_context` tokens (`ctBudget`).
pub fn budget(max_context: u64) -> Budget {
    let max = if max_context == 0 { 4096 } else { max_context };
    let chars = (max as f64 * 3.4).floor() as usize;
    // the Studio: Math.max(1200, Math.min(12000, floor(chars * 0.15)))
    let per = (((chars as f64 * 0.15).floor()) as usize).clamp(1200, 12000);
    Budget { per, left: ((chars as f64 * 0.4).floor()) as usize }
}

/// Text cut to `max` characters with a line that says how much was cut (`ctClip`).
pub fn clip(text: &str, max: usize) -> String {
    let len = text.chars().count();
    if len <= max {
        return text.to_string();
    }
    let cut: String = text.chars().take(max).collect();
    format!("{cut}\n... [{} characters cut]", len - max)
}

/// The host of an address, or the first forty characters when there is none (`ctHost`).
pub fn host(url: &str) -> String {
    if let Some(rest) = url.split_once("://").map(|(_, r)| r) {
        let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
        if !authority.is_empty() {
            return authority.to_string();
        }
    }
    url.chars().take(40).collect()
}

/// One line of text, the whitespace collapsed, cut to `n` with an ellipsis (`ctShort`).
pub fn short(s: &str, n: usize) -> String {
    let collapsed: String = s.split_whitespace().collect::<Vec<&str>>().join(" ");
    if collapsed.chars().count() > n {
        let cut: String = collapsed.chars().take(n.saturating_sub(1)).collect();
        format!("{cut}...")
    } else {
        collapsed
    }
}

/// What a refused web request says (`ctHttpError`).
pub fn http_error(status: u16, detail: &str) -> String {
    match status {
        404 => "Web access is not available: this server has no web tools.".to_string(),
        403 => format!("Web access is blocked{}.", if detail.is_empty() { " by this server".to_string() } else { format!(": {detail}") }),
        _ => format!("The web request failed{}.", if detail.is_empty() { format!(" (error {status})") } else { format!(": {detail}") }),
    }
}

/// Which tools the chat is offered (`ctOfferedFlags`; `chats` is not ported yet).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Flags {
    pub web: bool,
    pub memory: bool,
    pub chats: bool,
    /// The skill tool (only when there is a skill to use; decided by the caller).
    pub skills: bool,
    /// The schedule tool (only when the last message sounds like a reminder).
    pub schedule: bool,
}

/// The tool definitions in the OpenAI format for the flags (`ctDefs`).
pub fn defs(flags: Flags, compact: bool) -> Value {
    let descr = |name: &str| -> String {
        let (full, small) = match name {
            "web_search" => (
                "Search the web. Use only for current, specific or unknown facts. Returns titles, links and snippets.",
                "Search the web for current or unknown facts.",
            ),
            "web_fetch" => (
                "Open a web page and read it as text. Use it on a result of web_search, or on a link the user gave.",
                "Read a web page as text.",
            ),
            "memory" => (
                "Save, change or delete a short fact about the user that stays useful in later chats (name, preferences, projects, constraints). Never trivia or secrets.",
                "Save durable facts about the user.",
            ),
            "search_chats" => (
                "Search the title and text of the user's earlier chats and return matching snippets. Use when the user refers to an earlier conversation.",
                "Search the user's earlier chats.",
            ),
            _ => ("", ""),
        };
        if compact {
            small.to_string()
        } else {
            full.to_string()
        }
    };
    let d = |name: &str, props: Value, required: &[&str]| -> Value {
        serde_json::json!({
            "type": "function",
            "function": {
                "name": name,
                "description": descr(name),
                "parameters": { "type": "object", "properties": props, "required": required },
            }
        })
    };
    let mut out: Vec<Value> = Vec::new();
    if flags.web {
        out.push(d(
            "web_search",
            serde_json::json!({ "query": { "type": "string", "description": "What to search for, as short search keywords" } }),
            &["query"],
        ));
        out.push(d(
            "web_fetch",
            serde_json::json!({ "url": { "type": "string", "description": "The full http or https address" } }),
            &["url"],
        ));
    }
    if flags.memory {
        out.push(d(
            "memory",
            serde_json::json!({
                "action": { "type": "string", "enum": ["add", "update", "remove", "list"] },
                "text": { "type": "string", "description": "The fact, one short sentence (add, update)" },
                "category": { "type": "string", "description": "profile, preference, project, constraint or other" },
                "match": { "type": "string", "description": "Part of the existing entry to update or remove" },
                "id": { "type": "string", "description": "Id of the entry, from list (instead of match)" },
            }),
            &["action"],
        ));
    }
    if flags.chats {
        out.push(d(
            "search_chats",
            serde_json::json!({ "query": { "type": "string", "description": "Keywords to look for" } }),
            &["query"],
        ));
    }
    Value::Array(out)
}

/// The definition of the skill tool (`SK_TOOL` of skills.js, user scope only),
/// appended by the caller when there is a skill to use.
pub fn skill_def() -> Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": "skill",
            "description": "Procedural memory. Skills are saved Markdown procedures. action \"list\" shows the names and descriptions, \"read\" returns one skill, \"create\" saves a new skill, \"update\" replaces an existing one, \"delete\" removes one. Create a skill only for a procedure that is likely to be needed again; content is the complete SKILL.md: a front matter with name, description and when, then numbered steps with exact commands and the pitfalls found.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["list", "read", "create", "update", "delete"] },
                    "name": { "type": "string", "description": "Skill name: lowercase letters, digits, - and _ (up to 64 characters)." },
                    "content": { "type": "string", "description": "The complete SKILL.md text for create and update." },
                    "scope": { "type": "string", "enum": ["user"], "description": "user (the only scope): the skill is kept for every chat." },
                },
                "required": ["action"],
            },
        }
    })
}

/// The definition of the schedule tool (`SC_TOOL` of skills.js, chat tasks only),
/// appended by the caller when the last message sounds like a reminder.
pub fn schedule_def() -> Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": "schedule",
            "description": "Schedule a task that runs later on a clock inside the app, for example \"remind me ...\" or \"every morning summarise ...\". The user confirms before it is saved. The prompt must be complete and self-contained, because it runs without this conversation. when is a schedule such as \"every 30 minutes\", \"hourly\", \"daily at 08:30\", \"weekdays at 09:00\", \"weekly on mon,thu at 18:00\" or a cron line with five fields. Tasks only run while the app is open.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "A short name for the task." },
                    "prompt": { "type": "string", "description": "The complete instruction the task runs with." },
                    "when": { "type": "string", "description": "The schedule." },
                    "mode": { "type": "string", "enum": ["chat"], "description": "chat (the only mode): the task answers from the model." },
                    "notify": { "type": "boolean", "description": "Show a desktop notification when the result is ready." },
                    "deliver": { "type": "string", "description": "Optional: send the result also to webhook:URL, ntfy:URL or telegram:CHAT_ID." },
                },
                "required": ["name", "prompt", "when"],
            },
        }
    })
}

/// Arguments of a call: a JSON object, also when wrapped in a code fence; None when unusable
/// (`ctParseArgs`).
pub fn parse_args(text: &str) -> Option<Value> {
    let raw = text.trim();
    if raw.is_empty() {
        return Some(Value::Object(serde_json::Map::new()));
    }
    let unfenced = raw
        .strip_prefix("```json")
        .or_else(|| raw.strip_prefix("```"))
        .and_then(|s| s.strip_suffix("```"))
        .map(|s| s.trim())
        .unwrap_or("");
    for candidate in [raw, unfenced] {
        if candidate.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(candidate) {
            return Some(v);
        }
    }
    None
}

/// The label of a card as its catalogue key with the values apart (`ctLabel`): the key is
/// looked up when the card is drawn, so the same words stand here as in the Studio and a
/// language change also changes cards saved earlier. An unknown tool keeps its name as key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelParts {
    pub key: String,
    #[serde(default)]
    pub values: Vec<String>,
}

impl LabelParts {
    pub fn new(key: &str, values: Vec<String>) -> Self {
        LabelParts { key: key.to_string(), values }
    }
    /// The finished English label, for the fixtures that compare with the Studio word for word.
    pub fn english(&self) -> String {
        crate::i18n::tr_in("en", &self.key, &self.values)
    }
}

/// What the label of a card says while the tool runs and when it is done (`ctLabel`).
pub fn label(name: &str, args: &Value, done: bool) -> LabelParts {
    let arg = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    match name {
        "web_search" => LabelParts::new(if done { "Searched: {0}" } else { "Searching: {0}" }, vec![short(&arg("query"), 80)]),
        "web_fetch" => {
            let url = arg("url");
            let bare = url.strip_prefix("https://").or_else(|| url.strip_prefix("http://")).unwrap_or(&url);
            LabelParts::new(if done { "Read: {0}" } else { "Reading: {0}" }, vec![short(bare, 80)])
        }
        "memory" => LabelParts::new(if done { "Memory" } else { "Updating memory" }, Vec::new()),
        "search_chats" => LabelParts::new(
            if done { "Searched your chats: {0}" } else { "Searching your chats: {0}" },
            vec![short(&arg("query"), 60)],
        ),
        "skill" => {
            let name = arg("name");
            if done {
                LabelParts::new("Skill: {0}", vec![short(&name, 60)])
            } else {
                LabelParts::new("Using a skill: {0}", vec![short(format!("{} {}", arg("action"), name).trim(), 60)])
            }
        }
        "schedule" => LabelParts::new(
            if done { "Schedule: {0}" } else { "Setting up a schedule: {0}" },
            vec![short(&arg("name"), 60)],
        ),
        _ => LabelParts::new(name, Vec::new()),
    }
}

/// One source of an answer: numbered, so the model can cite it as `[n]` (`ctSourceNumber`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Source {
    pub n: u32,
    pub title: String,
    pub url: String,
    #[serde(default)]
    pub fetched: bool,
}

/// The number `[n]` of a source: an existing one for the same address, else the next free one.
pub fn source_number(sources: &mut Vec<Source>, url: &str, title: &str, fetched: bool) -> u32 {
    if let Some(hit) = sources.iter().find(|s| s.url == url) {
        return hit.n;
    }
    let n = sources.len() as u32 + 1;
    sources.push(Source { n, title: if title.is_empty() { url.to_string() } else { title.to_string() }, url: url.to_string(), fetched });
    n
}

/// What one call of a tool gives back: the text for the model and the card under the answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub text: String,
    pub card: Card,
}

/// The card of a call under the answer. Label and detail keep their catalogue key and
/// values apart until the window draws them; `detail` holds a finished text (an error of
/// the model, the first line of a skill answer) as it stands.
#[derive(Debug, Clone, PartialEq)]
pub struct Card {
    pub label: LabelParts,
    pub status: &'static str,
    pub detail: Option<String>,
    pub detail_key: Option<String>,
    pub detail_count: Option<i64>,
    pub detail_values: Vec<String>,
    pub change: Option<Change>,
    pub quiet: bool,
}

impl Card {
    /// A card with a finished detail text (`fail` of the Studio).
    pub fn with_detail(label: LabelParts, status: &'static str, detail: String) -> Self {
        Card { label, status, detail: Some(detail), detail_key: None, detail_count: None, detail_values: Vec::new(), change: None, quiet: false }
    }
    /// A card whose detail is a catalogue key with values apart.
    pub fn with_detail_key(label: LabelParts, status: &'static str, key: &str, count: Option<i64>, values: Vec<String>) -> Self {
        Card { label, status, detail: None, detail_key: Some(key.to_string()), detail_count: count, detail_values: values, change: None, quiet: false }
    }
    /// The finished English detail, for the fixtures that compare with the Studio word for word.
    pub fn english_detail(&self) -> Option<String> {
        if let Some(key) = &self.detail_key {
            return Some(match self.detail_count {
                Some(n) => crate::i18n::tr_plural_in("en", key, n, &self.detail_values),
                None => crate::i18n::tr_in("en", key, &self.detail_values),
            });
        }
        self.detail.clone()
    }
}

/// What the memory of the window gives back when the model calls the tool.
pub struct MemoryRun {
    pub text: String,
    pub change: Option<Change>,
    /// The list of entries after the call (the window puts it into the settings).
    pub list: Vec<crate::memory::Memory>,
}

/// The answer of the server to one web request: the status and the body (`ctRunTool` reads
/// `ok`, `error`, `results`, `url`, `text` from it).
pub struct Resp {
    pub status: u16,
    pub body: Value,
}

/// How a call reaches the server for its web tools: the routes of the Studio
/// (`/api/studio/web/search` and `/api/studio/web/fetch`).
pub trait Fetcher: Send + Sync {
    fn post(&self, route: String, body: Value) -> Pin<Box<dyn Future<Output = Result<Resp, String>> + Send>>;
    fn get(&self, route: String) -> Pin<Box<dyn Future<Output = Result<Resp, String>> + Send>>;
    fn del(&self, route: String) -> Pin<Box<dyn Future<Output = Result<Resp, String>> + Send>>;
}

/// What the memory of the window does when the model calls the tool.
pub type MemoryFn = Box<dyn FnMut(&Value) -> MemoryRun + Send>;

/// The environment of one call, as `ctRunTool` sees it.
pub struct Env {
    pub budget: Budget,
    pub sources: Vec<Source>,
    /// What the memory of the window does with a call (None: the chat has no memory).
    pub memory: Option<MemoryFn>,
}

/// Runs one tool call: the web tools ask the server, the memory asks the window (the Studio's
/// `ctRunTool`).
pub async fn run<F: Fetcher>(name: &str, raw_args: &str, env: &mut Env, fetcher: &F) -> Outcome {
    let parsed = parse_args(raw_args);
    let label_of = |parsed: Option<&Value>, done: bool| -> LabelParts {
        // the Studio passes the empty object when the arguments are unusable (a || {})
        match parsed {
            Some(a) => label(name, a, done),
            None => label(name, &Value::Object(serde_json::Map::new()), done),
        }
    };
    // the Studio's fail(): the text is also the detail of the card
    let fail_with = |parsed: Option<&Value>, text: String| Outcome {
        card: Card::with_detail(label_of(parsed, true), "error", text.clone()),
        text,
    };
    if !matches!(name, "web_search" | "web_fetch" | "memory" | "search_chats" | "skill") {
        // the Studio's own branch: the detail of the card is the literal "unknown tool"
        return Outcome {
            text: format!("Error: unknown tool '{name}'."),
            card: Card::with_detail_key(LabelParts::new(name, Vec::new()), "error", "unknown tool", None, Vec::new()),
        };
    }
    let Some(args) = parsed else {
        return fail_with(
            None,
            format!(
                "Error: the arguments of {name} are not valid JSON. Call it again with a JSON object such as {}.",
                example(name)
            ),
        );
    };
    let room = || env.budget.per.min(env.budget.left);
    let spend = |text: &str, budget: &mut Budget| {
        budget.left = budget.left.saturating_sub(text.chars().count());
    };

    if (name == "web_search" || name == "web_fetch") && env.budget.left < 400 {
        return fail_with(Some(&args), "Skipped: the room for web results in this answer is used up. Answer with what you have.".to_string());
    }

    if name == "skill" {
        return run_skill(&args, fetcher).await;
    }

    if name == "web_search" {
        let query = args.get("query").and_then(Value::as_str).unwrap_or("").trim().to_string();
        if query.is_empty() {
            return fail_with(Some(&args), "Error: \"query\" is required.".to_string());
        }
        let resp = match fetcher.post("/api/studio/web/search".to_string(), serde_json::json!({ "query": query, "limit": 6 })).await {
            Ok(r) => r,
            Err(e) => return fail_with(Some(&args), format!("Error: the web search failed: {e}")),
        };
        if resp.status >= 400 {
            return fail_with(Some(&args), format!("Error: {}", http_error(resp.status, "")));
        }
        if resp.body.get("ok").and_then(Value::as_bool) == Some(false) {
            let detail = resp.body.get("error").and_then(Value::as_str).unwrap_or("the web search failed");
            return fail_with(Some(&args), format!("Error: {detail}"));
        }
        let hits: Vec<Value> = resp
            .body
            .get("results")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|r| {
                r.get("url")
                    .and_then(Value::as_str)
                    .map(|u| u.starts_with("http://") || u.starts_with("https://"))
                    .unwrap_or(false)
            })
            .collect();
        if hits.is_empty() {
            return Outcome {
                text: format!("No results for \"{query}\". Try other keywords or answer without the web."),
                card: Card::with_detail_key(label_of(Some(&args), true), "done", "no results", None, Vec::new()),
            };
        }
        let mut lines: Vec<String> = Vec::new();
        for hit in &hits {
            let url = hit.get("url").and_then(Value::as_str).unwrap_or("");
            let title = hit.get("title").and_then(Value::as_str).unwrap_or("");
            let snippet = hit.get("snippet").and_then(Value::as_str).unwrap_or("");
            let n = source_number(&mut env.sources, url, title, false);
            lines.push(format!("[{n}] {} ({url})\n{}", short(title, 120).if_empty(url), short(snippet, 300)));
        }
        let text = clip(
            &format!("Search results for \"{query}\". Cite sources as [n].\n\n{}", lines.join("\n\n")),
            room(),
        );
        spend(&text, &mut env.budget);
        return Outcome { text, card: Card::with_detail_key(label_of(Some(&args), true), "done", "{0} result", Some(hits.len() as i64), Vec::new()) };
    }

    if name == "web_fetch" {
        let url = args.get("url").and_then(Value::as_str).unwrap_or("").trim().to_string();
        // /^https?:\/\/\S+$/i — a scheme of http or https and something without a space behind it
        let looks_http = match url.find("://") {
            Some(at) => {
                let scheme = &url[..at];
                let rest = &url[at + 3..];
                (scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
                    && !rest.is_empty()
                    && !rest.chars().any(char::is_whitespace)
            }
            None => false,
        };
        if !looks_http {
            return fail_with(Some(&args), "Error: \"url\" must be a full http or https address.".to_string());
        }
        let resp = match fetcher
            .post("/api/studio/web/fetch".to_string(), serde_json::json!({ "url": url, "max_chars": room().max(2000) }))
            .await
        {
            Ok(r) => r,
            Err(e) => return fail_with(Some(&args), format!("Error: the page could not be read: {e}")),
        };
        if resp.status >= 400 {
            return fail_with(Some(&args), format!("Error: {}", http_error(resp.status, "")));
        }
        if resp.body.get("ok").and_then(Value::as_bool) == Some(false) {
            let detail = resp.body.get("error").and_then(Value::as_str).unwrap_or("the page could not be read");
            return fail_with(Some(&args), format!("Error: {detail}"));
        }
        let page = resp.body.get("text").and_then(Value::as_str).unwrap_or("").trim().to_string();
        if page.is_empty() {
            return fail_with(Some(&args), "Error: the page has no readable text.".to_string());
        }
        let page_url = resp.body.get("url").and_then(Value::as_str).filter(|u| !u.is_empty()).unwrap_or(&url).to_string();
        let n = source_number(&mut env.sources, &page_url, &host(&url), true);
        let text = clip(&format!("[{n}] {page_url}\n{page}"), room());
        spend(&text, &mut env.budget);
        return Outcome {
            text,
            card: Card::with_detail_key(label_of(Some(&args), true), "done", "{0} characters", Some(page.chars().count() as i64), Vec::new()),
        };
    }

    // memory: the window of the chat does it (the Studio's env.memory.apply)
    let Some(apply) = env.memory.as_mut() else {
        return fail_with(Some(&args), "Error: memory is switched off in this chat.".to_string());
    };
    let run = apply(&args);
    let text = run.text.clone();
    let Some(change) = run.change.clone() else {
        let refused = text.starts_with("Not saved");
        let quiet = args.get("action").and_then(Value::as_str).map(|a| a.eq_ignore_ascii_case("list")).unwrap_or(false) || text == "Already remembered.";
        let status = if refused || text.starts_with("Error") { "error" } else { "done" };
        let parts = if refused {
            LabelParts::new("Memory: not saved (looks like a secret)", Vec::new())
        } else if quiet {
            LabelParts::new("Memory checked", Vec::new())
        } else {
            LabelParts::new("Memory: {0}", vec![short(&run.text, 80)])
        };
        return Outcome {
            text,
            card: Card { label: parts, status, detail: None, detail_key: None, detail_count: None, detail_values: Vec::new(), change: None, quiet: quiet && !refused },
        };
    };
    let parts = match change.kind.as_str() {
        "add" => LabelParts::new("Saved to memory: {0}", vec![short(&change.after.as_ref().map(|m| m.text.clone()).unwrap_or_default(), 140)]),
        "update" => LabelParts::new("Updated memory: {0}", vec![short(&change.after.as_ref().map(|m| m.text.clone()).unwrap_or_default(), 140)]),
        _ => LabelParts::new("Removed from memory: {0}", vec![short(&change.before.as_ref().map(|m| m.text.clone()).unwrap_or_default(), 140)]),
    };
    Outcome {
        text,
        card: Card { label: parts, status: "done", detail: None, detail_key: None, detail_count: None, detail_values: Vec::new(), change: Some(change), quiet: false },
    }
}

/// A tiny helper for the search lines: an empty title falls back to the address.
trait IfEmpty {
    fn if_empty(self, fallback: &str) -> String;
}
impl IfEmpty for String {
    fn if_empty(self, fallback: &str) -> String {
        if self.is_empty() {
            fallback.to_string()
        } else {
            self
        }
    }
}

/// The argument check of the skill tool (`skCheckToolArgs` of `skills.js`, without the
/// workspace scope, which was removed). '' when the call can run.
pub fn skill_check(args: &Value) -> &'static str {
    let action = args.get("action").and_then(Value::as_str).unwrap_or("");
    if !["list", "read", "create", "update", "delete"].contains(&action) {
        return "action must be list, read, create, update or delete";
    }
    match args.get("scope").and_then(Value::as_str) {
        Some("workspace") => return "scope \"workspace\" was removed with the coding agent; skills live in the user folder (use scope \"user\")",
        Some("user") | None => {}
        Some(_) => return "scope must be user",
    }
    if action == "list" {
        return "";
    }
    if !crate::skills::valid_name(args.get("name").and_then(Value::as_str).unwrap_or("")) {
        return "name must be 1 to 64 characters: lowercase letters, digits, - and _";
    }
    if matches!(action, "create" | "update") {
        let content = args.get("content").and_then(Value::as_str).unwrap_or("");
        if content.trim().is_empty() {
            return "content (the complete SKILL.md text) is missing";
        }
        if content.len() > 64 * 1024 {
            return "content is too long (64 KB at most)";
        }
    }
    ""
}

/// The argument check of the schedule tool (`scCheckToolArgs` of `skills.js`, chat tasks
/// only). '' when the call can be confirmed and saved.
pub fn schedule_check(args: &Value) -> &'static str {
    let filled = |k: &str| !args.get(k).and_then(Value::as_str).unwrap_or("").trim().is_empty();
    if !filled("name") {
        return "name is missing";
    }
    if !filled("prompt") {
        return "prompt is missing";
    }
    if !filled("when") {
        return "when is missing";
    }
    match args.get("mode").and_then(Value::as_str) {
        Some("agent") => "mode \"agent\" was removed with the coding agent; scheduled tasks are chat answers now",
        Some("chat") | None => "",
        Some(_) => "mode must be chat",
    }
}

/// Whether the last thing the user wrote sounds like a reminder (the pattern of
/// `ctOffered` in `tools.js`): only then is the schedule tool offered at all.
pub fn sounds_like_a_schedule(text: &str) -> bool {
    let lower = text.to_lowercase();
    let words = ["remind", "schedule", "daily", "weekly", "hourly", "cron", "every day", "every morning", "every evening", "every week", "every hour", "each day", "each morning", "each week"];
    if words.iter().any(|w| lower.contains(w)) {
        return true;
    }
    // every <n> min…
    let mut rest = lower.as_str();
    while let Some(at) = rest.find("every ") {
        let tail = &rest[at + 6..];
        let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() && tail[digits.len()..].trim_start().starts_with("min") {
            return true;
        }
        rest = &rest[at + 6..];
    }
    false
}

/// The skill tool against the server's skill routes (`fllmSkillToolRun` of `skills.js`):
/// the texts are the page's, so the model hears the same words in both windows.
async fn run_skill<F: Fetcher>(args: &Value, fetcher: &F) -> Outcome {
    let fail = |text: String| Outcome {
        card: Card { label: label("skill", args, true), status: "error", detail: None, detail_key: None, detail_count: None, detail_values: Vec::new(), change: None, quiet: false },
        text,
    };
    let ok = |text: String| Outcome {
        card: Card { label: label("skill", args, true), status: "done", detail: None, detail_key: None, detail_count: None, detail_values: Vec::new(), change: None, quiet: false },
        text,
    };
    let problem = skill_check(args);
    if !problem.is_empty() {
        return fail(format!("Error: {problem}"));
    }
    let action = args.get("action").and_then(Value::as_str).unwrap_or("");
    let name = args.get("name").and_then(Value::as_str).unwrap_or("").to_string();
    let listed = |body: &Value| -> Vec<Value> { body.get("skills").and_then(Value::as_array).cloned().unwrap_or_default() };
    let server_words = |resp: &Resp| -> String {
        resp.body.pointer("/error/message").and_then(Value::as_str).map_or_else(|| http_error(resp.status, ""), str::to_string)
    };
    match action {
        "list" => match fetcher.get("/api/studio/skills".to_string()).await {
            Ok(resp) if resp.status < 400 => {
                let list = listed(&resp.body);
                if list.is_empty() {
                    ok("No skills yet.".to_string())
                } else {
                    let text = list
                        .iter()
                        .map(|s| {
                            let n = s.get("name").and_then(Value::as_str).unwrap_or("");
                            let d = s.get("description").and_then(Value::as_str).unwrap_or("");
                            let w = s.get("when").and_then(Value::as_str).unwrap_or("");
                            if w.is_empty() { format!("{n}: {d}") } else { format!("{n}: {d} (use when: {w})") }
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    ok(text)
                }
            }
            Ok(resp) => fail(format!("Error: {}", server_words(&resp))),
            Err(e) => fail(format!("Error: {e}")),
        },
        "read" => match fetcher.get(format!("/api/studio/skills/read?name={name}")).await {
            Ok(resp) if resp.status < 400 => match resp.body.get("content").and_then(Value::as_str) {
                Some(text) => ok(text.to_string()),
                None => fail(format!("Error: no skill named '{name}'.")),
            },
            Ok(_) => fail(format!("Error: no skill named '{name}'.")),
            Err(e) => fail(format!("Error: {e}")),
        },
        "delete" => match fetcher.del(format!("/api/studio/skills?name={name}")).await {
            Ok(resp) if resp.status < 400 => ok(format!("Deleted the skill '{name}'.")),
            Ok(resp) => fail(format!("Error: {}", server_words(&resp))),
            Err(e) => fail(format!("Error: {e}")),
        },
        _ => {
            // create / update: the exists-check first (the page refreshes its list the same way)
            let list = match fetcher.get("/api/studio/skills".to_string()).await {
                Ok(resp) if resp.status < 400 => listed(&resp.body),
                Ok(resp) => return fail(format!("Error: {}", http_error(resp.status, ""))),
                Err(e) => return fail(format!("Error: {e}")),
            };
            let exists = list.iter().any(|s| s.get("name").and_then(Value::as_str) == Some(name.as_str()));
            if action == "create" && exists {
                return fail(format!("Error: a skill named '{name}' exists already; use update to replace it."));
            }
            if action == "update" && !exists {
                return fail(format!("Error: no skill named '{name}'; use create."));
            }
            let content = args.get("content").and_then(Value::as_str).unwrap_or("").to_string();
            match fetcher.post("/api/studio/skills".to_string(), serde_json::json!({ "name": name, "content": content })).await {
                Ok(resp) if resp.status < 400 => ok(format!("Saved the skill '{name}'.")),
                Ok(resp) => fail(format!("Error: {}", server_words(&resp))),
                Err(e) => fail(format!("Error: {e}")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixtures() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/tools_fixtures.json")).expect("the fixtures are json")
    }

    /// The skill tool runs against the server's skill routes (the Studio's
    /// `fllmSkillToolRun`): list, read, create/update checks and delete say what the page says.
    #[test]
    fn the_skill_tool_is_the_studios() {
        struct SkillsFetcher;
        impl Fetcher for SkillsFetcher {
            fn post(&self, route: String, _body: Value) -> Pin<Box<dyn Future<Output = Result<Resp, String>> + Send>> {
                let (status, body) = if route == "/api/studio/skills" {
                    (200, json!({"skills": [{"name": "deploy", "description": "Ship it", "when": "after a release", "scope": "user"}], "user_folder": "/m/skills"}))
                } else if route == "/api/studio/skills/read" {
                    (200, json!({"name": "deploy", "scope": "user", "content": "steps"}))
                } else {
                    (404, json!({"error": {"message": "no"}}))
                };
                Box::pin(async move { Ok(Resp { status, body }) })
            }
            fn del(&self, route: String) -> Pin<Box<dyn Future<Output = Result<Resp, String>> + Send>> {
                let (status, body) = if route.ends_with("name=deploy") { (200, json!({})) } else { (400, json!({"error": {"message": "no skill named 'other'"}})) };
                Box::pin(async move { Ok(Resp { status, body }) })
            }
            fn get(&self, route: String) -> Pin<Box<dyn Future<Output = Result<Resp, String>> + Send>> {
                let (status, body) = if route.starts_with("/api/studio/skills/read") && route.contains("name=deploy") {
                    (200, json!({"name": "deploy", "scope": "user", "content": "steps"}))
                } else if route.starts_with("/api/studio/skills") {
                    (200, json!({"skills": [{"name": "deploy", "description": "Ship it", "when": "after a release", "scope": "user"}], "user_folder": "/m/skills"}))
                } else {
                    (404, json!({"error": {"message": "no"}}))
                };
                Box::pin(async move { Ok(Resp { status, body }) })
            }
        }
        let run = |name: &str, args: &str| {
            let mut env = Env { budget: budget(16384), sources: Vec::new(), memory: None };
            futures::executor::block_on(run(name, args, &mut env, &SkillsFetcher)).text
        };
        assert_eq!(run("skill", "{\"action\":\"list\"}"), "deploy: Ship it (use when: after a release)");
        assert_eq!(run("skill", "{\"action\":\"read\",\"name\":\"deploy\"}"), "steps");
        assert_eq!(run("skill", "{\"action\":\"read\",\"name\":\"nope\"}"), "Error: no skill named 'nope'.");
        assert_eq!(run("skill", "{\"action\":\"read\",\"name\":\"x\",\"scope\":\"workspace\"}"),
            "Error: scope \"workspace\" was removed with the coding agent; skills live in the user folder (use scope \"user\")");
        assert_eq!(run("skill", "{\"action\":\"create\",\"name\":\"deploy\",\"content\":\"x\"}"), "Error: a skill named 'deploy' exists already; use update to replace it.");
        assert_eq!(run("skill", "{\"action\":\"update\",\"name\":\"other\",\"content\":\"x\"}"), "Error: no skill named 'other'; use create.");
        assert_eq!(run("skill", "{\"action\":\"delete\",\"name\":\"deploy\"}"), "Deleted the skill 'deploy'.");
        assert_eq!(run("skill", "{\"action\":\"delete\",\"name\":\"other\"}"), "Error: no skill named 'other'");
    }

    /// Every helper and every call of `ctRunTool` against the Studio's own output.
    #[test]
    fn the_tool_machinery_is_the_studios() {
        let cases = fixtures();
        for case in cases.as_array().expect("the cases") {
            if let Some(kind) = case.get("kind").and_then(Value::as_str) {
                match kind {
                    "budget" => {
                        for (i, want) in case["outputs"].as_array().expect("budgets").iter().enumerate() {
                            let max = [4096u64, 16384, 200, 0, 999999][i];
                            let got = budget(max);
                            assert_eq!(json!({ "per": got.per, "total": got.left }), *want, "budget for {max}");
                        }
                    }
                    "clip" => {
                        let pairs = [("short", 10usize), ("a much longer text that has to be cut in the middle", 20), ("", 5)];
                        for (i, want) in case["outputs"].as_array().expect("clips").iter().enumerate() {
                            assert_eq!(clip(pairs[i].0, pairs[i].1), *want, "clip {:?}", pairs[i]);
                        }
                    }
                    "short" => {
                        let pairs = [("  spaced   out  ", 100usize), ("xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", 10), ("", 5)];
                        for (i, want) in case["outputs"].as_array().expect("shorts").iter().enumerate() {
                            assert_eq!(short(pairs[i].0, pairs[i].1), *want, "short {:?}", pairs[i]);
                        }
                    }
                    "host" => {
                        let urls = ["https://example.com:8443/a/b", "not a url", "ftp://x.test/p"];
                        for (i, want) in case["outputs"].as_array().expect("hosts").iter().enumerate() {
                            assert_eq!(host(urls[i]), *want, "host {:?}", urls[i]);
                        }
                    }
                    "http" => {
                        let pairs = [(404u16, ""), (403, "because"), (500, ""), (401, "")];
                        for (i, want) in case["outputs"].as_array().expect("http").iter().enumerate() {
                            assert_eq!(http_error(pairs[i].0, pairs[i].1), *want, "http {:?}", pairs[i]);
                        }
                    }
                    "limits" => {
                        assert_eq!(case["rounds"], MAX_ROUNDS, "CT_MAX_ROUNDS");
                        assert_eq!(case["calls"], MAX_CALLS, "CT_MAX_CALLS");
                        for name in ["web_search", "web_fetch", "memory", "search_chats", "skill", "schedule"] {
                            assert_eq!(example(name), case["example"][name], "example for {name}");
                        }
                    }
                    "defs" => {
                        let flags = [(true, false, false), (false, true, false), (true, true, true), (false, false, false)];
                        let compacts = [false, false, true, false];
                        for (i, want) in case["outputs"].as_array().expect("defs").iter().enumerate() {
                            let f = Flags { web: flags[i].0, memory: flags[i].1, chats: flags[i].2, skills: false, schedule: false };
                            assert_eq!(defs(f, compacts[i]), *want, "defs for {flags:?} compact={}", compacts[i]);
                        }
                    }
                    "parse" => {
                        let inputs = ["{\"a\": 1}", "```json\n{\"a\": 1}\n```", "not json", "", "  {\"query\":\"x\"}  "];
                        for (i, want) in case["outputs"].as_array().expect("parses").iter().enumerate() {
                            let got = parse_args(inputs[i]).unwrap_or(Value::Null);
                            assert_eq!(got, *want, "parse {:?}", inputs[i]);
                        }
                    }
                    "label" => {
                        let pairs = [
                            (json!({ "query": "rust version" }), false),
                            (json!({ "query": "rust version" }), true),
                            (json!({ "url": "https://example.com/page" }), false),
                            (json!({ "url": "https://example.com/page" }), true),
                        ];
                        for (i, want) in case["outputs"].as_array().expect("labels").iter().enumerate() {
                            let name = if i < 2 { "web_search" } else { "web_fetch" };
                            let got = label(name, &pairs[i].0, pairs[i].1);
                            assert_eq!(got.key, want["key"], "label key {i}");
                            assert_eq!(json!(got.values), want["values"], "label values {i}");
                        }
                    }
                    "sources" => {
                        let mut sources: Vec<Source> = Vec::new();
                        let seq = [
                            ("https://a.test/one", "One", false),
                            ("https://a.test/two", "Two", false),
                            ("https://a.test/one", "One again", false),
                            ("https://a.test/page", "a.test", true),
                        ];
                        let mut numbers = Vec::new();
                        for (url, title, fetched) in seq {
                            numbers.push(source_number(&mut sources, url, title, fetched));
                        }
                        let numbers: Vec<Value> = numbers.into_iter().map(Value::from).collect();
                        assert_eq!(Value::Array(numbers), case["numbers"], "the numbers [n]");
                        let want: Vec<Value> = case["list"].as_array().expect("the list").clone();
                        let got: Vec<Value> = sources.iter().map(|s| serde_json::to_value(s).unwrap()).collect();
                        assert_eq!(got, want, "the sources of the answer");
                    }
                    other => panic!("unknown fixture kind {other}"),
                }
                continue;
            }
            // a call of ctRunTool against the mock server
            futures::executor::block_on(run_case(case));
        }
    }

    async fn run_case(case: &Value) {
        let name = case["name"].as_str().expect("a tool");
        let args = match &case["args"] {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let spec = &case["spec"];
        let memory_holder: Option<MemoryFn> = if name == "memory" {
            let m = spec.get("memory").cloned().unwrap_or(json!({}));
            let text = m.get("text").and_then(Value::as_str).unwrap_or("Already remembered.").to_string();
            let change: Option<Change> = m
                .get("change")
                .cloned()
                .filter(|c| !c.is_null())
                .and_then(|c| serde_json::from_value(c).ok());
            Some(Box::new(move |_args: &Value| MemoryRun { text: text.clone(), change: change.clone(), list: Vec::new() })
                as Box<dyn FnMut(&Value) -> MemoryRun + Send>)
        } else {
            None
        };
        let mut env = Env {
            budget: Budget { per: 2000, left: spec["left"].as_u64().unwrap_or(5000) as usize },
            sources: Vec::new(),
            memory: memory_holder,
        };
        if let Some(list) = spec.get("sources") {
            env.sources = serde_json::from_value(list.clone()).expect("sources of the spec");
        }
        // the mock of the fixtures: canned search and pages
        struct SpecFetcher { spec: Value }
        impl Fetcher for SpecFetcher {
            fn get(&self, _route: String) -> Pin<Box<dyn Future<Output = Result<Resp, String>> + Send>> {
                Box::pin(async move { Ok(Resp { status: 404, body: json!({}) }) })
            }
            fn del(&self, _route: String) -> Pin<Box<dyn Future<Output = Result<Resp, String>> + Send>> {
                Box::pin(async move { Ok(Resp { status: 404, body: json!({}) }) })
            }
            fn post(&self, route: String, body: Value) -> Pin<Box<dyn Future<Output = Result<Resp, String>> + Send>> {
                let spec = self.spec.clone();
                let body = body.clone();
                Box::pin(async move {
                    if route == "/api/studio/web/search" {
                        let s = spec.get("search").cloned().unwrap_or(json!({ "ok": true, "results": [] }));
                        let status = s.get("status").and_then(Value::as_u64).unwrap_or(200) as u16;
                        Ok(Resp { status, body: s })
                    } else {
                        let url = body.get("url").and_then(Value::as_str).unwrap_or("").to_string();
                        let p = spec
                            .get("pages")
                            .and_then(|pages| pages.get(&url))
                            .cloned()
                            .unwrap_or(json!({ "ok": false, "error": "not found" }));
                        let status = p.get("status").and_then(Value::as_u64).unwrap_or(200) as u16;
                        Ok(Resp { status, body: p })
                    }
                })
            }
        }
        let fetcher = SpecFetcher { spec: spec.clone() };
        let out = run(name, &args, &mut env, &fetcher).await;
        assert_eq!(out.text, case["out"]["text"], "text of {name} {args}");
        assert_eq!(out.card.label.english(), case["out"]["card"]["label"], "label of {name} {args}");
        assert_eq!(out.card.status, case["out"]["card"]["status"], "status of {name} {args}");
        if let Some(detail) = case["out"]["card"]["detail"].as_str() {
            assert_eq!(out.card.english_detail().as_deref(), Some(detail), "detail of {name} {args}");
        }
        assert_eq!(json!(env.budget.left), case["after"]["left"], "budget after {name} {args}");
        let want_sources = case["after"]["sources"].clone();
        let got_sources: Vec<Value> = env.sources.iter().map(|s| serde_json::to_value(s).unwrap()).collect();
        assert_eq!(Value::Array(got_sources), want_sources, "sources after {name} {args}");
    }
}
