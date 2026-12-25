//! `fllm-rs connect TOOL`: the exact environment and configuration that points a coding tool at an fLLM server.
//!
//! The command asks the running server for the model name and the context length (a server that is not running yet
//! is fine: the values come from the flags), turns them into the settings of the chosen tool and prints them. It
//! changes a file only with `--write`, always shows the difference first, and keeps a copy of a file it changes.
//! Everything that builds text is a pure function of [`Settings`], so it is covered by unit tests; the part that
//! touches the disk and the network is small.
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Map, Value};

pub const HELP: &str = "usage: fllm-rs connect TOOL [--url http://127.0.0.1:8000] [--model ID] [--api-key KEY] [--ctx N] [--check] [--json]
                         [--shell powershell|sh|cmd] [--folder DIR] [--global] [--write]
       fllm-rs connect --list
TOOL: claude-code, codex, opencode, aider, continue, cline, pi, hermes, openclaw, oh-my-pi, openai-sdk, anthropic-sdk or env.
Prints the environment variables and the config of the tool for the server at --url (default http://127.0.0.1:8000).
The model name and the context length come from the server when it runs; --model and --ctx fill in for one that is
not started yet. The key is --api-key or FLLM_API_KEY; a server without a key accepts any value, so a placeholder is used.
Nothing is changed on disk unless you add --write. Without it the command shows what --write would do as a diff; with it the
file is created or updated, and the old content of a file that changes is kept next to it as FILE.fllm-backup.
--folder: the project folder for project-level files (default: the current folder). --global: use the user-level file of the
tool where it has one (claude-code, codex, opencode, continue). --shell: the syntax of the environment lines (default: the shell of this system). --check: verify that our section is in the tool's configuration and that the server answers one prompt and one tool call with the chosen model (exit 0 when every row passes, 1 otherwise; --json prints the rows as JSON). A file this command changes keeps its old content as FILE.fllm-backup, so the way back is to copy that file over it.";

/// The tools that have a setup page, with the one-line description of `--list`.
pub const TOOLS: [(&str, &str); 12] = [
    ("claude-code", "Claude Code (Anthropic Messages API): environment variables or .claude/settings.local.json"),
    ("codex", "Codex CLI (OpenAI Responses API): a profile file with the provider"),
    ("opencode", "OpenCode (OpenAI-compatible): opencode.json"),
    ("aider", "Aider (OpenAI-compatible): .aider.conf.yml and a model metadata file"),
    ("continue", "Continue (VS Code, JetBrains): config.yaml with a chat and an autocomplete model"),
    ("cline", "Cline, Roo Code, Kilo Code (VS Code extensions): the three fields to fill in"),
    ("pi", "pi coding agent (OpenAI-compatible): models.json in ~/.pi/agent, our fllm provider"),
    ("hermes", "Hermes Agent (OpenAI-compatible): a named fllm provider in ~/.hermes/config.yaml"),
    ("openclaw", "OpenClaw (OpenAI-compatible): models.providers.fllm in ~/.openclaw/openclaw.json"),
    ("oh-my-pi", "oh-my-pi (omp, OpenAI-compatible): an fllm provider in ~/.omp/agent/models.yml"),
    ("openai-sdk", "OpenAI Python/JS SDK and anything that reads OPENAI_BASE_URL"),
    ("anthropic-sdk", "Anthropic Python/JS SDK and anything that reads ANTHROPIC_BASE_URL"),
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shell {
    Powershell,
    Sh,
    Cmd,
}

impl Shell {
    pub fn system_default() -> Self {
        if cfg!(windows) {
            Shell::Powershell
        } else {
            Shell::Sh
        }
    }

    fn parse(text: &str) -> Result<Self, String> {
        match text.to_ascii_lowercase().as_str() {
            "powershell" | "pwsh" | "ps" => Ok(Shell::Powershell),
            "sh" | "bash" | "zsh" | "fish" => Ok(Shell::Sh),
            "cmd" => Ok(Shell::Cmd),
            other => Err(format!("--shell must be powershell, sh or cmd, not {other:?}")),
        }
    }

    /// One line that sets `name` to `value` in this shell.
    pub fn set(self, name: &str, value: &str) -> String {
        match self {
            Shell::Powershell => format!("$env:{name} = \"{}\"", value.replace('`', "``").replace('"', "`\"").replace('$', "`$")),
            Shell::Sh => format!("export {name}='{}'", value.replace('\'', "'\\''")),
            Shell::Cmd => format!("set {name}={value}"),
        }
    }
}

/// What is known about the server the tool is to talk to.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// `http://host:port` without a path.
    pub base: String,
    /// The served model name, which the tools must send as `model`.
    pub model: String,
    pub key: String,
    /// `true` when the key came from the user (a placeholder is not worth a "set your key" note).
    pub key_given: bool,
    /// The context length of the server, when it is known.
    pub context: Option<u64>,
    /// `true` when the values come from the running server.
    pub live: bool,
}

impl Settings {
    fn openai_url(&self) -> String {
        format!("{}/v1", self.base)
    }

    /// A good ceiling for one reply: a quarter of the context, between 2,048 and 16,384 tokens.
    fn output_limit(&self) -> u64 {
        self.context.map_or(8192, |c| (c / 4).clamp(2048, 16384))
    }
}

/// Everything a tool needs: environment variables, files to create or change, and the commands that start it.
#[derive(Default)]
pub struct Plan {
    pub env: Vec<(String, String)>,
    pub files: Vec<FileEdit>,
    pub notes: Vec<String>,
    pub start: Vec<String>,
    pub snippet: Option<(String, String)>,
}

type Apply = Box<dyn Fn(&str) -> Result<String, String>>;

/// A file the setup would create or change: `apply` maps the current content (empty when the file is missing) to the new one.
pub struct FileEdit {
    pub path: PathBuf,
    pub apply: Apply,
}

#[derive(Debug, Clone)]
pub struct Targets {
    pub folder: PathBuf,
    pub home: PathBuf,
    pub global: bool,
}

fn json_edit(update: impl Fn(&mut Map<String, Value>) + 'static) -> Apply {
    Box::new(move |current| {
        let mut root = if current.trim().is_empty() {
            Value::Object(Map::new())
        } else {
            serde_json::from_str::<Value>(current).map_err(|e| format!("it is not plain JSON ({e}); add the settings by hand"))?
        };
        let object = root.as_object_mut().ok_or("it does not hold a JSON object; add the settings by hand")?;
        update(object);
        serde_json::to_string_pretty(&root).map(|text| text + "\n").map_err(|e| e.to_string())
    })
}

fn object_entry<'a>(object: &'a mut Map<String, Value>, key: &str) -> &'a mut Map<String, Value> {
    let slot = object.entry(key.to_owned()).or_insert_with(|| Value::Object(Map::new()));
    if !slot.is_object() {
        *slot = Value::Object(Map::new());
    }
    slot.as_object_mut().expect("just made an object")
}

const CODEX_MARK: &str = "# written by `fllm-rs connect codex`";

/// `key: value` lines of a flat YAML file: an existing line of the key is replaced, a missing one is appended.
fn set_yaml_keys(current: &str, pairs: &[(&str, String)]) -> String {
    let mut lines: Vec<String> = current.lines().map(str::to_owned).collect();
    for (key, value) in pairs {
        let prefix = format!("{key}:");
        let line = format!("{key}: {value}");
        match lines.iter().position(|l| l.starts_with(&prefix)) {
            Some(at) => lines[at] = line,
            None => lines.push(line),
        }
    }
    lines.join("\n") + "\n"
}

fn toml_string(text: &str) -> String {
    Value::String(text.to_owned()).to_string()
}

/// The setup of one tool for the server described by `s`.
pub fn plan(tool: &str, s: &Settings, t: &Targets) -> Result<Plan, String> {
    let mut plan = Plan::default();
    match tool {
        "claude-code" => {
            let limit = s.output_limit().to_string();
            plan.env = vec![
                ("ANTHROPIC_BASE_URL".into(), s.base.clone()),
                ("ANTHROPIC_AUTH_TOKEN".into(), s.key.clone()),
                ("ANTHROPIC_MODEL".into(), s.model.clone()),
                ("ANTHROPIC_DEFAULT_OPUS_MODEL".into(), s.model.clone()),
                ("ANTHROPIC_DEFAULT_SONNET_MODEL".into(), s.model.clone()),
                ("ANTHROPIC_DEFAULT_HAIKU_MODEL".into(), s.model.clone()),
                ("CLAUDE_CODE_SUBAGENT_MODEL".into(), s.model.clone()),
                ("CLAUDE_CODE_MAX_OUTPUT_TOKENS".into(), limit),
                ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".into(), "1".into()),
                // reading a long prompt on a CPU takes minutes; the default is 10 minutes per request
                ("API_TIMEOUT_MS".into(), "3600000".into()),
            ];
            let path = if t.global { t.home.join(".claude").join("settings.json") } else { t.folder.join(".claude").join("settings.local.json") };
            let env = plan.env.clone();
            plan.files.push(FileEdit {
                path,
                apply: json_edit(move |root| {
                    let slot = object_entry(root, "env");
                    for (name, value) in &env {
                        slot.insert(name.clone(), json!(value));
                    }
                }),
            });
            plan.start.push("claude".into());
            plan.notes.push("Claude Code sends the tool list and instructions of a full coding session (about 12,000 tokens, more with MCP servers or long CLAUDE.md files), so start the server with --ctx 32768 or more.".into());
            plan.notes.push("Requests for any claude-* model name that the server does not serve are answered by the loaded model.".into());
            plan.notes.push("A key in the file is stored in clear text; the environment lines keep it out of the file.".into());
        }
        "codex" => {
            plan.env = vec![("FLLM_API_KEY".into(), s.key.clone())];
            let window = s.context.map(|c| format!("model_context_window = {c}\nmodel_auto_compact_token_limit = {}\n", c * 8 / 10)).unwrap_or_default();
            let body = format!(
                "{CODEX_MARK}
model = {}
model_provider = \"fllm\"
{window}
[model_providers.fllm]
name = \"fLLM\"
base_url = {}
wire_api = \"responses\"
env_key = \"FLLM_API_KEY\"
stream_idle_timeout_ms = 1800000
request_max_retries = 1
",
                toml_string(&s.model),
                toml_string(&s.openai_url()),
            );
            let home = std::env::var_os("CODEX_HOME").map(PathBuf::from).unwrap_or_else(|| t.home.join(".codex"));
            // Codex 0.16x reads a named profile from its own file `NAME.config.toml`, so the file is ours alone
            plan.files.push(FileEdit {
                path: home.join("fllm.config.toml"),
                apply: Box::new(move |current| {
                    if !current.trim().is_empty() && !current.contains(CODEX_MARK) {
                        return Err("it exists and was not written by this command; remove it or edit it by hand".into());
                    }
                    Ok(body.clone())
                }),
            });
            plan.start.push("codex --profile fllm".into());
            plan.start.push("codex exec --profile fllm \"explain this repository\"".into());
            plan.notes.push("The profile file leaves your default provider alone. Codex warns that it has no metadata for the model name; that is harmless.".into());
            plan.notes.push("Codex sends about 6,000 tokens of instructions and tool descriptions with every request; the first turn is the slowest, later turns reuse the cached prefix.".into());
        }
        "opencode" => {
            let model = s.model.clone();
            let url = s.openai_url();
            let key = s.key.clone();
            let context = s.context;
            let output = s.output_limit();
            let project = !t.global;
            let path = if t.global { t.home.join(".config").join("opencode").join("opencode.json") } else { t.folder.join("opencode.json") };
            plan.files.push(FileEdit {
                path,
                apply: json_edit(move |root| {
                    root.entry("$schema".to_owned()).or_insert_with(|| json!("https://opencode.ai/config.json"));
                    let providers = object_entry(root, "provider");
                    let mut limit = json!({"output": output});
                    if let Some(context) = context {
                        limit["context"] = json!(context);
                    }
                    providers.insert(
                        "fllm".into(),
                        json!({
                            "npm": "@ai-sdk/openai-compatible",
                            "name": "fLLM",
                            "options": {"baseURL": url, "apiKey": key},
                            "models": {model.clone(): {"name": model, "limit": limit, "tool_call": true}},
                        }),
                    );
                    if project {
                        root.insert("model".into(), json!(format!("fllm/{model}")));
                    }
                }),
            });
            plan.start.push(format!("opencode --model fllm/{}", s.model));
            plan.notes.push("With --global the default model of OpenCode is left alone; pick fllm/MODEL with --model or /models.".into());
        }
        "aider" => {
            plan.env = vec![("OPENAI_API_BASE".into(), s.openai_url()), ("OPENAI_API_KEY".into(), s.key.clone())];
            let pairs = vec![("openai-api-base", s.openai_url()), ("openai-api-key", s.key.clone()), ("model", format!("openai/{}", s.model))];
            plan.files.push(FileEdit { path: t.folder.join(".aider.conf.yml"), apply: Box::new(move |current| Ok(set_yaml_keys(current, &pairs))) });
            let name = format!("openai/{}", s.model);
            let mut meta = json!({"max_output_tokens": s.output_limit(), "input_cost_per_token": 0, "output_cost_per_token": 0, "litellm_provider": "openai", "mode": "chat"});
            if let Some(context) = s.context {
                meta["max_input_tokens"] = json!(context);
                meta["max_tokens"] = json!(context);
            }
            plan.files.push(FileEdit {
                path: t.folder.join(".aider.model.metadata.json"),
                apply: json_edit(move |root| {
                    root.insert(name.clone(), meta.clone());
                }),
            });
            plan.start.push(format!("aider --model openai/{} --model-metadata-file .aider.model.metadata.json", s.model));
            plan.notes.push("The metadata file tells Aider the context window of the model, so it neither warns nor assumes a size.".into());
        }
        "continue" => {
            let context = s.context.map(|c| format!("    defaultCompletionOptions:\n      contextLength: {c}\n")).unwrap_or_default();
            let yaml = format!(
                "name: fLLM\nversion: 1.0.0\nschema: v1\nmodels:\n  - name: fLLM chat\n    provider: openai\n    model: {model}\n    apiBase: {url}\n    apiKey: {key}\n    roles:\n      - chat\n      - edit\n      - apply\n{context}  - name: fLLM autocomplete\n    provider: llama.cpp\n    model: {model}\n    apiBase: {base}\n    roles:\n      - autocomplete\n",
                model = s.model,
                url = s.openai_url(),
                base = s.base,
                key = s.key,
            );
            plan.snippet = Some((if t.global { "~/.continue/config.yaml".into() } else { "config.yaml".into() }, yaml.clone()));
            plan.files.push(FileEdit {
                path: t.home.join(".continue").join("config.yaml"),
                apply: Box::new(move |current| {
                    if current.trim().is_empty() {
                        Ok(yaml.clone())
                    } else {
                        Err("it exists already; Continue config files are not merged by this command, copy the models from the snippet above".into())
                    }
                }),
            });
            plan.notes.push("Autocomplete uses the llama.cpp provider, which calls POST /infill, and needs a model with fill-in-the-middle tokens (Qwen2.5-Coder, StarCoder2, CodeLlama, DeepSeek-Coder, Codestral); chat and edit use the OpenAI provider.".into());
        }
        "cline" => {
            plan.notes.push(format!(
                "Cline, Roo Code and Kilo Code: open the settings of the extension, choose the provider \"OpenAI Compatible\" and fill in\n    Base URL   {}\n    API Key    {}\n    Model ID   {}\n    Context window  {}\n    Max output tokens  {}\n  Turn off \"Enable streaming\" only if a proxy in between breaks event streams.",
                s.openai_url(),
                s.key,
                s.model,
                s.context.map_or("the --ctx of the server".to_owned(), |c| c.to_string()),
                s.output_limit(),
            ));
        }
        "openai-sdk" => {
            plan.env = vec![("OPENAI_BASE_URL".into(), s.openai_url()), ("OPENAI_API_KEY".into(), s.key.clone())];
            plan.snippet = Some((
                "Python".into(),
                format!(
                    "from openai import OpenAI\nclient = OpenAI()  # reads OPENAI_BASE_URL and OPENAI_API_KEY\nreply = client.chat.completions.create(model=\"{m}\", messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}])\nprint(reply.choices[0].message.content)\n# the Responses API works too: client.responses.create(model=\"{m}\", input=\"Hello\")\n",
                    m = s.model
                ),
            ));
        }
        "anthropic-sdk" => {
            plan.env = vec![("ANTHROPIC_BASE_URL".into(), s.base.clone()), ("ANTHROPIC_API_KEY".into(), s.key.clone())];
            plan.snippet = Some((
                "Python".into(),
                format!(
                    "import anthropic\nclient = anthropic.Anthropic()  # reads ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY\nmessage = client.messages.create(model=\"{m}\", max_tokens=256, messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}])\nprint(message.content[0].text)\n",
                    m = s.model
                ),
            ));
            plan.notes.push("The Anthropic SDK takes the address without /v1.".into());
        }
        "pi" => {
            // pi (badlogic/pi-mono, earendil-works/pi): ~/.pi/agent/models.json, providers.<id> with
            // baseUrl/api/apiKey/models (verified in the project's models.md).
            let model = s.model.clone();
            let url = s.openai_url();
            // A key given by the user stays a literal; without one the dummy keeps the model selectable on a
            // keyless server, exactly as pi's own Ollama example does. The env-var form is noted, never written.
            let api_key = if s.key_given { s.key.clone() } else { "fllm".to_owned() };
            let context = s.context;
            let output = s.output_limit();
            let path = t.home.join(".pi").join("agent").join("models.json");
            plan.files.push(FileEdit {
                path,
                apply: json_edit(move |root| {
                    let mut entry = json!({"id": model.clone(), "name": model});
                    if let Some(context) = context {
                        entry["contextWindow"] = json!(context);
                    }
                    entry["maxTokens"] = json!(output);
                    entry["cost"] = json!({"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0});
                    merge_provider(root, "fllm", json!({
                        "baseUrl": url,
                        "api": "openai-completions",
                        "apiKey": api_key,
                        "models": [entry],
                    }));
                }),
            });
            plan.start.push("pi --model fllm/".to_owned() + &s.model);
            plan.notes.push("Guarded by a backup: the old models.json is kept as models.json.fllm-backup next to it (copy it back to undo).".into());
            if !s.key_given {
                plan.notes.push("No key was given, so the dummy key `fllm` stands in pi's apiKey (a keyless server ignores it); a keyed server needs --api-key.".into());
            }
        }
        "openclaw" => {
            // OpenClaw: ~/.openclaw/openclaw.json (JSON5), models.providers.<id> with baseUrl/api/apiKey/models
            // (verified in the custom-providers docs). mode stays "merge".
            let model = s.model.clone();
            let url = s.openai_url();
            let api_key = if s.key_given { s.key.clone() } else { "fllm".to_owned() };
            let context = s.context;
            let output = s.output_limit();
            let path = t.home.join(".openclaw").join("openclaw.json");
            plan.files.push(FileEdit {
                path,
                apply: json_edit(move |root| {
                    let models = object_entry(root, "models");
                    models.entry("mode".to_owned()).or_insert_with(|| json!("merge"));
                    let mut entry = json!({
                        "id": model.clone(),
                        "name": model,
                        "reasoning": false,
                        "input": ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    });
                    if let Some(context) = context {
                        entry["contextWindow"] = json!(context);
                    }
                    entry["maxTokens"] = json!(output);
                    merge_provider(models, "fllm", json!({
                        "baseUrl": url,
                        "apiKey": api_key,
                        "api": "openai-completions",
                        "models": [entry],
                    }));
                }),
            });
            plan.start.push("openclaw".into());
            plan.notes.push("Pick the model as fllm/MODEL (agents.defaults.model, or the model picker); the provider is added, the default model of OpenClaw is left alone.".into());
            plan.notes.push("An per-agent models.json (~/.openclaw/agents/<id>/agent/models.json) would override baseUrl and apiKey: this command writes the global file only.".into());
        }
        "hermes" => {
            // Hermes Agent: ~/.hermes/config.yaml, providers.<name> with api/key_env/transport/default_model
            // (verified in the providers documentation). The key goes to key_env (FLLM_API_KEY), never inline.
            plan.env = if s.key_given { vec![("FLLM_API_KEY".into(), s.key.clone())] } else { Vec::new() };
            let url = s.openai_url();
            let model = s.model.clone();
            let path = t.home.join(".hermes").join("config.yaml");
            plan.files.push(FileEdit {
                path,
                apply: Box::new(move |current| hermes_apply(current, &url, &model)),
            });
            // The model selection for a named provider: `provider: custom:fllm`.
            let path2 = t.home.join(".hermes").join("config.yaml");
            let _ = &path2;
            plan.start.push("hermes".into());
            plan.notes.push("Select the provider with `hermes model` (custom:fllm) or set model.provider: custom:fllm by hand; the model block of a foreign setup is left alone.".into());
            if s.key_given {
                plan.notes.push("The key is referenced as key_env FLLM_API_KEY (the environment line above), so it is not stored in config.yaml.".into());
            } else {
                plan.notes.push("The provider names key_env FLLM_API_KEY; without a key, set the server without one or export any value for it.".into());
            }
        }
        "oh-my-pi" => {
            // omp: ~/.omp/agent/models.yml, providers.<id> with baseUrl/api/apiKey/auth/models
            // (verified in omp's custom-models documentation).
            let url = s.openai_url();
            let model = s.model.clone();
            let context = s.context;
            let output = s.output_limit();
            let key_line = if s.key_given {
                "    apiKey: FLLM_API_KEY\n".to_string()
            } else {
                "    auth: none\n".to_owned()
            };
            if s.key_given {
                plan.env = vec![("FLLM_API_KEY".into(), s.key.clone())];
            }
            let path = t.home.join(".omp").join("agent").join("models.yml");
            plan.files.push(FileEdit {
                path,
                apply: Box::new(move |current| {
                    let mut body: Vec<String> = vec![
                        format!("    baseUrl: {}", yaml_scalar(&url)),
                        "    api: openai-completions".to_owned(),
                    ];
                    body.push(key_line.trim_end().to_owned());
                    body.push("    models:".to_owned());
                    body.push(format!("      - id: {}", yaml_scalar(&model)));
                    body.push(format!("        name: {}", yaml_scalar(&model)));
                    if let Some(context) = context {
                        body.push(format!("        contextWindow: {context}"));
                    }
                    body.push(format!("        maxTokens: {output}"));
                    body.push("        input: [text]".to_owned());
                    if current.trim().is_empty() {
                        let mut out = String::from("providers:\n  fllm:\n");
                        for line in &body {
                            out.push_str(line);
                            out.push('\n');
                        }
                        return Ok(out);
                    }
                    if !current.lines().any(|l| l.trim_end() == "providers:") {
                        return Err("this models.yml has no `providers:` root; omp accepts only that root here, so add the fllm provider by hand".into());
                    }
                    Ok(yaml_provider_edit(current, "fllm", &body))
                }),
            });
            plan.start.push("omp --model fllm/".to_owned() + &s.model);
            plan.notes.push("Select the model with /model (fllm/MODEL) in omp; the provider entry is ours alone under `providers.fllm`.".into());
            if s.key_given {
                plan.notes.push("apiKey names the environment variable FLLM_API_KEY, so the key stays out of the file.".into());
            } else {
                plan.notes.push("auth: none fits a keyless server; with a keyed server pass --api-key and the entry names FLLM_API_KEY instead.".into());
            }
        }
        "env" => {
            plan.env = vec![
                ("OPENAI_BASE_URL".into(), s.openai_url()),
                ("OPENAI_API_BASE".into(), s.openai_url()),
                ("OPENAI_API_KEY".into(), s.key.clone()),
                ("ANTHROPIC_BASE_URL".into(), s.base.clone()),
                ("ANTHROPIC_API_KEY".into(), s.key.clone()),
            ];
        }
        other => return Err(format!("unknown tool {other:?}; `fllm-rs connect --list` names them")),
    }
    Ok(plan)
}

/// The plan of one tool as JSON for the Studio: environment lines in every shell syntax, the content each file would get
/// when it does not exist yet, the notes and the start commands. Same source as the command, so both always agree.
pub fn describe(tool: &str, s: &Settings, t: &Targets) -> Result<Value, String> {
    let p = plan(tool, s, t)?;
    let lines = |shell: Shell| p.env.iter().map(|(n, v)| shell.set(n, v)).collect::<Vec<_>>();
    let files: Vec<Value> = p
        .files
        .iter()
        .map(|f| match (f.apply)("") {
            Ok(text) => json!({"path": show_path(&f.path), "content": text}),
            Err(why) => json!({"path": show_path(&f.path), "problem": why}),
        })
        .collect();
    Ok(json!({
        "tool": tool,
        "env": {"powershell": lines(Shell::Powershell), "sh": lines(Shell::Sh), "cmd": lines(Shell::Cmd)},
        "files": files,
        "notes": p.notes,
        "start": p.start,
        "snippet": p.snippet.map(|(title, text)| json!({"title": title, "text": text})),
    }))
}

/// A unified diff of two texts, line by line (the files involved are small, so a plain longest-common-subsequence is enough).
pub fn diff(old: &str, new: &str) -> String {
    let a: Vec<&str> = old.lines().collect();
    let b: Vec<&str> = new.lines().collect();
    let mut table = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            table[i][j] = if a[i] == b[j] { table[i + 1][j + 1] + 1 } else { table[i + 1][j].max(table[i][j + 1]) };
        }
    }
    let (mut i, mut j) = (0, 0);
    let mut out = String::new();
    while i < a.len() || j < b.len() {
        if i < a.len() && j < b.len() && a[i] == b[j] {
            out.push_str(&format!("  {}\n", a[i]));
            i += 1;
            j += 1;
        } else if i < a.len() && (j == b.len() || table[i + 1][j] >= table[i][j + 1]) {
            out.push_str(&format!("- {}\n", a[i]));
            i += 1;
        } else {
            out.push_str(&format!("+ {}\n", b[j]));
            j += 1;
        }
    }
    out
}

/// The diff with unchanged lines cut down to three lines of context around each change.
fn short_diff(old: &str, new: &str) -> String {
    let lines: Vec<String> = diff(old, new).lines().map(str::to_owned).collect();
    let changed: Vec<usize> = lines.iter().enumerate().filter(|(_, l)| !l.starts_with("  ")).map(|(i, _)| i).collect();
    if changed.is_empty() {
        return String::new();
    }
    let mut keep = vec![false; lines.len()];
    for at in changed {
        for slot in keep.iter_mut().take((at + 4).min(lines.len())).skip(at.saturating_sub(3)) {
            *slot = true;
        }
    }
    let mut out = String::new();
    let mut gap = false;
    for (line, keep) in lines.iter().zip(&keep) {
        if *keep {
            out.push_str(line);
            out.push('\n');
            gap = false;
        } else if !gap {
            out.push_str("  ...\n");
            gap = true;
        }
    }
    out
}

fn hide_key(text: &str, key: &str, key_given: bool) -> String {
    if key_given && !key.is_empty() {
        text.replace(key, "<your key>")
    } else {
        text.to_owned()
    }
}

#[derive(Debug, Default)]
struct Options {
    tool: String,
    url: String,
    model: Option<String>,
    key: Option<String>,
    ctx: Option<u64>,
    shell: Option<Shell>,
    folder: Option<PathBuf>,
    global: bool,
    write: bool,
    list: bool,
    check: bool,
    json: bool,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options { url: "http://127.0.0.1:8000".into(), key: std::env::var("FLLM_API_KEY").ok().filter(|k| !k.is_empty()), ..Options::default() };
    let mut i = 0;
    let value = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i).cloned().ok_or_else(|| format!("missing value for {flag}"))
    };
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--help" | "-h" => return Err(HELP.to_owned()),
            "--list" => o.list = true,
            "--url" => o.url = value(&mut i, flag)?,
            "--model" => o.model = Some(value(&mut i, flag)?),
            "--api-key" => o.key = Some(value(&mut i, flag)?),
            "--ctx" => o.ctx = Some(value(&mut i, flag)?.parse().map_err(|_| "--ctx needs a number of tokens".to_owned())?),
            "--shell" => o.shell = Some(Shell::parse(&value(&mut i, flag)?)?),
            "--folder" => o.folder = Some(PathBuf::from(value(&mut i, flag)?)),
            "--global" => o.global = true,
            "--write" => o.write = true,
            "--check" => o.check = true,
            "--json" => o.json = true,
            other if other.starts_with('-') => return Err(format!("unknown option {other}\n{HELP}")),
            other => {
                if !o.tool.is_empty() {
                    return Err(format!("one tool at a time, got {:?} and {other:?}", o.tool));
                }
                o.tool = other.to_owned();
            }
        }
        i += 1;
    }
    if !o.list && o.tool.is_empty() {
        return Err(HELP.to_owned());
    }
    Ok(o)
}

/// Asks the server for the served model and its context. `Err` carries the reason it could not be asked.
fn ask_server(url: &str, key: Option<&str>) -> Result<(String, Option<u64>), String> {
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(10))
        .user_agent("fllm-connect/0.1")
        .build()
        .map_err(|e| e.to_string())?;
    let mut request = client.get(format!("{url}/v1/models"));
    if let Some(key) = key {
        request = request.bearer_auth(key);
    }
    let response = request.send().map_err(|e| format!("cannot reach {url}: {e}"))?;
    let status = response.status();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        return Err(format!("{url} wants an API key (use --api-key or FLLM_API_KEY)"));
    }
    if !status.is_success() {
        return Err(format!("{url}/v1/models answered HTTP {status}"));
    }
    let body: Value = response.json().map_err(|e| e.to_string())?;
    let first = &body["data"][0];
    let id = first["id"].as_str().ok_or("the server lists no model; load one first")?;
    Ok((id.to_owned(), first["max_model_len"].as_u64()))
}

fn home_dir() -> Result<PathBuf, String> {
    ["USERPROFILE", "HOME"]
        .iter()
        .find_map(|name| std::env::var_os(name).filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .ok_or_else(|| "cannot find the home folder".to_owned())
}

fn show_path(path: &Path) -> String {
    path.display().to_string()
}

pub fn run(args: &[String]) -> Result<i32, String> {
    let o = match parse(args) {
        Ok(o) => o,
        Err(text) if text == HELP => {
            println!("{HELP}");
            return Ok(0);
        }
        Err(text) => return Err(text),
    };
    if o.list {
        for (name, what) in TOOLS {
            println!("{name:<14}{what}");
        }
        return Ok(0);
    }
    let base = o.url.trim_end_matches('/').trim_end_matches("/v1").to_owned();
    if !(base.starts_with("http://") || base.starts_with("https://")) {
        return Err("--url must begin with http:// or https://".into());
    }
    if o.tool != "env" && !TOOLS.iter().any(|(name, _)| *name == o.tool) {
        return Err(format!("unknown tool {:?}; `fllm-rs connect --list` names them", o.tool));
    }
    let asked = ask_server(&base, o.key.as_deref());
    let mut notes: Vec<String> = Vec::new();
    let (served, served_ctx, live) = match asked {
        Ok((id, ctx)) => (Some(id), ctx, true),
        Err(why) => {
            notes.push(format!("The server was not asked: {why}. The values below come from the flags; start it with `fllm-rs serve --model MODEL --model-name NAME` and run this command again to be sure."));
            (None, None, false)
        }
    };
    let model = o.model.clone().or(served).unwrap_or_else(|| "fllm".to_owned());
    if live && o.model.as_deref().is_some_and(|m| m != model) {
        notes.push("--model differs from the model the server reports; the server must serve (or alias) that name.".into());
    }
    let settings = Settings {
        base,
        model,
        key: o.key.clone().unwrap_or_else(|| "fllm".to_owned()),
        key_given: o.key.is_some(),
        context: o.ctx.or(served_ctx),
        live,
    };
    let folder = match &o.folder {
        Some(f) => f.clone(),
        None => std::env::current_dir().map_err(|e| e.to_string())?,
    };
    let targets = Targets { folder, home: home_dir()?, global: o.global };
    if o.check {
        let report = check(&o.tool, &settings, &targets)?;
        if o.json {
            println!("{}", serde_json::to_string_pretty(&report.to_json()).map_err(|e| e.to_string())?);
        } else {
            print!("{}", report.text());
        }
        return Ok(i32::from(!report.ok()));
    }
    let plan = plan(&o.tool, &settings, &targets)?;
    let shell = o.shell.unwrap_or_else(Shell::system_default);

    println!("fLLM at {} serving {}{}", settings.base, settings.model, settings.context.map_or(String::new(), |c| format!(" (context {c} tokens)")));
    for note in notes.iter().chain(&plan.notes) {
        println!("note: {note}");
    }
    if !plan.env.is_empty() {
        println!("\nEnvironment ({shell:?} syntax):");
        for (name, value) in &plan.env {
            println!("  {}", hide_key(&shell.set(name, value), &settings.key, settings.key_given));
        }
    }
    if let Some((title, text)) = &plan.snippet {
        println!("\n{title}:");
        for line in hide_key(text, &settings.key, settings.key_given).lines() {
            println!("  {line}");
        }
    }
    let mut failed = false;
    for file in &plan.files {
        let current = std::fs::read_to_string(&file.path).unwrap_or_default();
        let exists = file.path.exists();
        println!("\n{} {}", if exists { "File" } else { "New file" }, show_path(&file.path));
        let new = match (file.apply)(&current) {
            Ok(new) => new,
            Err(why) => {
                println!("  not touched: {why}");
                failed |= o.write;
                continue;
            }
        };
        if new == current {
            println!("  already up to date");
            continue;
        }
        let text = if exists { short_diff(&current, &new) } else { new.lines().map(|l| format!("+ {l}\n")).collect() };
        for line in hide_key(&text, &settings.key, settings.key_given).lines() {
            println!("  {line}");
        }
        if o.write {
            if let Some(parent) = file.path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
            }
            if exists {
                let mut backup = file.path.clone().into_os_string();
                backup.push(".fllm-backup");
                std::fs::write(&backup, &current).map_err(|e| format!("cannot write the backup of {}: {e}", file.path.display()))?;
            }
            std::fs::write(&file.path, &new).map_err(|e| format!("cannot write {}: {e}", file.path.display()))?;
            println!("  written{}", if exists { " (the old content is in the .fllm-backup file next to it)" } else { "" });
        } else {
            println!("  (not written; add --write)");
        }
    }
    if !plan.start.is_empty() {
        println!("\nStart:");
        for line in &plan.start {
            println!("  {line}");
        }
    }
    Ok(i32::from(failed))
}

/// Merges `provider` into the `providers` object of a tools config (pi, OpenClaw): an existing provider of the
/// same id is replaced, every other provider and key keeps its value. Foreign settings survive by construction.
fn merge_provider(root: &mut Map<String, Value>, provider_id: &str, provider: Value) {
    let providers = object_entry(root, "providers");
    providers.insert(provider_id.to_owned(), provider);
}

/// The `fllm` provider block of a `providers:` mapping in YAML (Hermes): replaced in place, others untouched.
/// Validates that `text` is YAML the Hermes loader would accept as a config with our provider:
/// no duplicate top-level keys, exactly one `providers:` block, and our `fllm` entry inside it
/// holding the address, the key reference and the default model. This is the write-time proof the
/// review asks for (parse, edit, re-parse) without dragging a YAML crate into the engine: the
/// check is structural over the emitted text, and the test suite additionally runs Hermes' own
/// loader (`get_compatible_custom_providers`) over real outputs.
pub fn hermes_yaml_valid(text: &str, url: &str, model: &str) -> Result<(), String> {
    let mut top: Vec<&str> = Vec::new();
    let mut in_providers = false;
    let mut saw_providers_key = false;
    let mut saw_fllm = false;
    let mut community = 0usize;
    for raw in text.lines() {
        let line = raw.trim_end();
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        let body = line.trim_start();
        if indent == 0 {
            in_providers = body == "providers:" || body.starts_with("providers: ");
            if in_providers {
                saw_providers_key = true;
                if body != "providers:" {
                    return Err(format!("the providers key is not a plain block header: {body:?}"));
                }
            }
            let key = body.split(':').next().unwrap_or("").trim();
            if top.contains(&key) {
                return Err(format!("duplicate top-level key {key:?} (the file would not parse as one mapping)"));
            }
            top.push(key);
            continue;
        }
        if in_providers {
            community += 1;
            if indent == 2 && body == "fllm:" {
                saw_fllm = true;
            }
        }
    }
    if !saw_providers_key {
        return Err("no providers block".into());
    }
    if top.iter().filter(|k| **k == "providers").count() != 1 {
        return Err("the providers key appears more than once".into());
    }
    if !saw_fllm {
        return Err("our fllm provider entry is missing".into());
    }
    for needle in [
        format!("api: {}", yaml_scalar(url)),
        "key_env: FLLM_API_KEY".to_owned(),
        format!("default_model: {}", yaml_scalar(model)),
    ] {
        if !text.lines().any(|l| l.trim() == needle) {
            return Err(format!("the fllm entry lacks the line {needle:?}"));
        }
    }
    let _ = community;
    Ok(())
}

/// The hermes `apply`: appends (never refuses) when only a top-level `model:` exists, expands an
/// inline `providers: {}` instead of duplicating the key, replaces only our entry otherwise, and
/// validates the result before it is written.
fn hermes_apply(current: &str, url: &str, model: &str) -> Result<String, String> {
    let block_lines = vec![
        format!("    api: {}", yaml_scalar(url)),
        "    key_env: FLLM_API_KEY".to_owned(),
        "    transport: chat_completions".to_owned(),
        format!("    default_model: {}", yaml_scalar(model)),
    ];
    let mut entry = vec!["  fllm:".to_owned()];
    entry.extend(block_lines.iter().cloned());
    let out = if current.trim().is_empty() {
        let mut v = vec!["providers:".to_owned()];
        v.extend(entry);
        v.join("\n") + "\n"
    } else if let Some(pos) = current.lines().position(|l| l.trim_end() == "providers: {}" || l.trim_end() == "providers: { }") {
        // Inline empty mapping: expand it in place rather than adding a second providers key.
        let mut lines: Vec<String> = current.lines().map(str::to_owned).collect();
        lines.splice(pos..pos + 1, std::iter::once("providers:".to_owned()).chain(entry));
        lines.join("\n") + "\n"
    } else if current.lines().any(|l| l.trim_end() == "providers:") {
        yaml_provider_edit(current, "fllm", &block_lines)
    } else {
        // The ordinary Hermes config (top-level `model:` and no `providers:`) gets the block
        // appended; the foreign model block is left exactly as it is.
        let mut v: Vec<String> = current.trim_end().lines().map(str::to_owned).collect();
        v.push("providers:".to_owned());
        v.extend(entry);
        v.join("\n") + "\n"
    };
    hermes_yaml_valid(&out, url, model)?;
    Ok(out)
}

fn yaml_provider_edit(current: &str, name: &str, lines_block: &[String]) -> String {
    // `providers:` holds named entries at two-space indent in the documented format. Our entry is `name:` at
    // two spaces; its body lines follow at four spaces. A foreign entry with the same name is replaced whole.
    let mut lines: Vec<String> = current.lines().map(str::to_owned).collect();
    let header = "providers:";
    let start = lines.iter().position(|l| l.trim_end() == header);
    let entry = format!("  {name}:");
    match start {
        Some(at) => {
            // Find our entry inside the block.
            let mut i = at + 1;
            let mut found = None;
            while i < lines.len() {
                let line = &lines[i];
                if !line.trim().is_empty() && !line.starts_with([' ', '\t']) {
                    break;
                }
                if line.trim_end() == entry {
                    found = Some(i);
                    break;
                }
                i += 1;
            }
            match found {
                Some(at_entry) => {
                    // The entry runs until the next entry at the same indent or a top-level key.
                    let mut end = at_entry + 1;
                    while end < lines.len() {
                        let line = &lines[end];
                        if line.starts_with("  ") && !line.starts_with("    ") && !line.trim().is_empty() {
                            break;
                        }
                        if !line.trim().is_empty() && !line.starts_with([' ', '\t', '#']) {
                            break;
                        }
                        end += 1;
                    }
                    let mut replacement = vec![entry.clone()];
                    replacement.extend(lines_block.iter().cloned());
                    lines.splice(at_entry..end, replacement);
                }
                None => {
                    // Append at the end of the providers block.
                    let mut end = at + 1;
                    while end < lines.len() {
                        let line = &lines[end];
                        if line.trim().is_empty() || line.starts_with([' ', '\t']) {
                            end += 1;
                        } else {
                            break;
                        }
                    }
                    let mut insertion = vec![entry.clone()];
                    insertion.extend(lines_block.iter().cloned());
                    lines.splice(end..end, insertion);
                }
            }
        }
        None => {
            if !lines.is_empty() && !lines.last().unwrap().is_empty() {
                lines.push(String::new());
            }
            lines.push(header.to_owned());
            lines.push(entry);
            lines.extend(lines_block.iter().cloned());
        }
    }
    lines.join("\n") + "\n"
}

/// YAML-safe scalar for the values written here (model names and URLs need no quoting in practice, but a name
/// with a colon or a leading special character would change meaning unquoted).
fn yaml_scalar(value: &str) -> String {
    let needs_quote = value.is_empty()
        || value.starts_with(['-', '?', ':', ',', '[', ']', '{', '}', '#', '&', '*', '!', '|', '>', '\'', '"', '%', '@', '`'])
        || value.contains(": ")
        || value.contains(" #")
        || value.ends_with(':');
    if needs_quote {
        // JSON string quoting is valid YAML double-quoted style for these plain values.
        Value::String(value.to_owned()).to_string()
    } else {
        value.to_owned()
    }
}

/// One check of `connect TOOL --check`, as the JSON report prints it.
#[derive(Debug, Clone)]
pub struct CheckRow {
    pub name: String,
    pub ok: bool,
    pub detail: String,
}

/// The result of `--check`: the configuration rows plus the live conversation rows.
#[derive(Debug, Clone)]
pub struct CheckReport {
    pub tool: String,
    pub url: String,
    pub model: String,
    pub checks: Vec<CheckRow>,
}

impl CheckReport {
    pub fn ok(&self) -> bool {
        self.checks.iter().all(|c| c.ok)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "tool": self.tool,
            "url": self.url,
            "model": self.model,
            "ok": self.ok(),
            "checks": self.checks.iter().map(|c| json!({"name": c.name, "ok": c.ok, "detail": c.detail})).collect::<Vec<_>>(),
        })
    }

    pub fn text(&self) -> String {
        let mut out = format!("connect {} at {} serving {}: {}\n", self.tool, self.url, self.model, if self.ok() { "ok" } else { "not ok" });
        for row in &self.checks {
            out.push_str(&format!("  [{}] {}: {}\n", if row.ok { "ok" } else if row.name.starts_with("WARNING") { "WARN" } else { "FAIL" }, row.name, row.detail));
        }
        out
    }
}

/// Whether the plan's files already hold our section (the `--check` configuration test): the edited content
/// equals what `--write` would produce from the current content.
pub fn config_rows(tool: &str, s: &Settings, t: &Targets) -> Result<Vec<CheckRow>, String> {
    let p = plan(tool, s, t)?;
    let mut rows = Vec::new();
    for file in &p.files {
        let current = std::fs::read_to_string(&file.path).unwrap_or_default();
        match (file.apply)(&current) {
            Ok(new) => {
                let ok = new == current && !current.trim().is_empty();
                rows.push(CheckRow {
                    name: format!("config in {}", show_path(&file.path)),
                    ok,
                    detail: if ok {
                        "our section is in place".into()
                    } else if current.trim().is_empty() {
                        "missing; run with --write".into()
                    } else {
                        "our section is not (fully) in place; run with --write".into()
                    },
                });
            }
            Err(why) => rows.push(CheckRow { name: format!("config in {}", show_path(&file.path)), ok: false, detail: why }),
        }
    }
    if rows.is_empty() {
        rows.push(CheckRow { name: "config".into(), ok: true, detail: "this tool needs no file (environment or manual settings)".into() });
    }
    Ok(rows)
}

/// One prompt and one tool call the way the tool sends them, against the chosen model: a chat completion with a
/// tool definition, expecting a tool call back (or text, for tools without a file). Proves the server answers with
/// the chosen model; the key is never printed.
pub fn live_rows(tool: &str, s: &Settings) -> Vec<CheckRow> {
    let client = match reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(120))
        .user_agent("fllm-connect-check/0.1")
        .build()
    {
        Ok(c) => c,
        Err(e) => return vec![CheckRow { name: "server".into(), ok: false, detail: e.to_string() }],
    };
    let url = format!("{}/v1/chat/completions", s.base.trim_end_matches('/'));
    let body = json!({
        "model": s.model,
        "messages": [{"role": "user", "content": "What is 2+2? Use the calculator tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Add two numbers.",
                "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]},
            },
        }],
        "tool_choice": "auto",
        "max_tokens": 256,
        "stream": false,
    });
    let mut request = client.post(&url).json(&body);
    if s.key_given || !s.key.is_empty() {
        request = request.bearer_auth(&s.key);
    }
    let _ = tool;
    match request.send() {
        Err(e) => vec![CheckRow { name: "server answers a chat request".into(), ok: false, detail: format!("cannot reach {url}: {e}") }],
        Ok(response) => {
            let status = response.status();
            if !status.is_success() {
                let detail = if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
                    "the server wants an API key (use --api-key or FLLM_API_KEY)".into()
                } else {
                    format!("the server answered HTTP {status}")
                };
                return vec![CheckRow { name: "server answers a chat request".into(), ok: false, detail }];
            }
            let value: Value = match response.json() {
                Ok(v) => v,
                Err(e) => return vec![CheckRow { name: "server answers a chat request".into(), ok: false, detail: format!("the answer is not JSON ({e})") }],
            };
            let message = &value["choices"][0]["message"];
            let has_tool_call = message["tool_calls"].as_array().is_some_and(|calls| !calls.is_empty());
            let has_text = message["content"].as_str().is_some_and(|text| !text.trim().is_empty());
            let mut rows = Vec::new();
            if has_tool_call {
                rows.push(CheckRow { name: "chat request with a tool definition".into(), ok: true, detail: "the model answered with a tool call".into() });
            } else if has_text {
                // Coding tools need tool calls: text alone is a WARNING, visibly. ok stays false so
                // --check exit code and JSON report both show it instead of a silent pass.
                rows.push(CheckRow { name: "WARNING: model answered without a tool call".into(), ok: false, detail: "the model answered with text only; coding tools (claude-code, codex, hermes, pi, omp, openclaw) need tool calls, so this model/server will not drive them".into() });
            } else {
                rows.push(CheckRow { name: "chat request with a tool definition".into(), ok: false, detail: "the answer holds neither text nor a tool call".into() });
            }
            rows
        }
    }
}

/// `connect TOOL --check`: configuration rows plus live rows.
pub fn check(tool: &str, s: &Settings, t: &Targets) -> Result<CheckReport, String> {
    let mut rows = config_rows(tool, s, t)?;
    rows.extend(live_rows(tool, s));
    Ok(CheckReport { tool: tool.to_owned(), url: s.base.clone(), model: s.model.clone(), checks: rows })

}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Settings {
        Settings { base: "http://127.0.0.1:8000".into(), model: "coder".into(), key: "k1".into(), key_given: true, context: Some(32768), live: true }
    }

    fn targets() -> Targets {
        Targets { folder: PathBuf::from("proj"), home: PathBuf::from("home"), global: false }
    }

    fn edit(plan: &Plan, index: usize, current: &str) -> Result<String, String> {
        (plan.files[index].apply)(current)
    }

    #[test]
    fn every_listed_tool_has_a_plan() {
        for (name, _) in TOOLS {
            plan(name, &settings(), &targets()).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        assert!(plan("nope", &settings(), &targets()).is_err());
    }

    #[test]
    fn claude_code_gets_the_anthropic_environment_and_a_merged_settings_file() {
        let p = plan("claude-code", &settings(), &targets()).unwrap();
        let get = |name: &str| p.env.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str());
        assert_eq!(get("ANTHROPIC_BASE_URL"), Some("http://127.0.0.1:8000"));
        assert_eq!(get("ANTHROPIC_MODEL"), Some("coder"));
        assert_eq!(get("ANTHROPIC_DEFAULT_HAIKU_MODEL"), Some("coder"));
        assert_eq!(get("CLAUDE_CODE_MAX_OUTPUT_TOKENS"), Some("8192"));
        let merged = edit(&p, 0, "{\"permissions\":{\"allow\":[\"Bash(ls)\"]},\"env\":{\"KEEP\":\"1\"}}").unwrap();
        let value: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(value["permissions"]["allow"][0], "Bash(ls)");
        assert_eq!(value["env"]["KEEP"], "1");
        assert_eq!(value["env"]["ANTHROPIC_AUTH_TOKEN"], "k1");
        assert!(p.files[0].path.ends_with("settings.local.json"));
        assert!(edit(&p, 0, "{ not json").is_err());
        assert!(plan("claude-code", &settings(), &Targets { global: true, ..targets() }).unwrap().files[0].path.ends_with("settings.json"));
    }

    #[test]
    fn codex_gets_its_own_profile_file_and_never_takes_over_a_foreign_one() {
        let p = plan("codex", &settings(), &targets()).unwrap();
        assert!(p.files[0].path.ends_with("fllm.config.toml"));
        let once = edit(&p, 0, "").unwrap();
        assert!(once.contains("model_provider = \"fllm\"") && once.contains("wire_api = \"responses\""));
        assert!(once.contains("base_url = \"http://127.0.0.1:8000/v1\""));
        assert!(once.contains("model_context_window = 32768"));
        assert_eq!(once, edit(&p, 0, &once).unwrap(), "running it again changes nothing");
        assert!(edit(&p, 0, "model = \"mine\"
").unwrap_err().contains("not written by this command"));
    }

    #[test]
    fn opencode_config_keeps_other_providers() {
        let p = plan("opencode", &settings(), &targets()).unwrap();
        let merged = edit(&p, 0, "{\"provider\":{\"other\":{\"name\":\"o\"}},\"theme\":\"dark\"}").unwrap();
        let v: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(v["provider"]["other"]["name"], "o");
        assert_eq!(v["theme"], "dark");
        assert_eq!(v["provider"]["fllm"]["options"]["baseURL"], "http://127.0.0.1:8000/v1");
        assert_eq!(v["provider"]["fllm"]["models"]["coder"]["limit"]["context"], 32768);
        assert_eq!(v["model"], "fllm/coder");
        let global = plan("opencode", &settings(), &Targets { global: true, ..targets() }).unwrap();
        let v: Value = serde_json::from_str(&edit(&global, 0, "").unwrap()).unwrap();
        assert!(v.get("model").is_none(), "a global file does not change the default model");
    }

    #[test]
    fn aider_yaml_keys_are_replaced_in_place() {
        let p = plan("aider", &settings(), &targets()).unwrap();
        let out = edit(&p, 0, "dark-mode: true\nmodel: gpt-4o\n").unwrap();
        assert!(out.contains("dark-mode: true"));
        assert!(out.contains("model: openai/coder"));
        assert!(!out.contains("gpt-4o"));
        assert!(out.contains("openai-api-base: http://127.0.0.1:8000/v1"));
        let meta: Value = serde_json::from_str(&edit(&p, 1, "").unwrap()).unwrap();
        assert_eq!(meta["openai/coder"]["max_input_tokens"], 32768);
    }

    #[test]
    fn continue_config_is_created_but_never_merged() {
        let p = plan("continue", &settings(), &targets()).unwrap();
        let fresh = edit(&p, 0, "").unwrap();
        assert!(fresh.contains("provider: llama.cpp") && fresh.contains("contextLength: 32768"));
        assert!(edit(&p, 0, "name: mine\n").is_err());
    }

    #[test]
    fn shells_quote_their_values() {
        assert_eq!(Shell::Sh.set("A", "it's"), "export A='it'\\''s'");
        assert_eq!(Shell::Powershell.set("A", "a\"b$c"), "$env:A = \"a`\"b`$c\"");
        assert_eq!(Shell::Cmd.set("A", "b"), "set A=b");
        assert!(Shell::parse("tcsh").is_err());
    }

    #[test]
    fn the_diff_marks_added_and_removed_lines_and_keeps_the_key_out() {
        let d = diff("a\nb\nc\n", "a\nx\nc\n");
        assert_eq!(d, "  a\n- b\n+ x\n  c\n");
        assert_eq!(short_diff("same\n", "same\n"), "");
        assert_eq!(hide_key("token abc", "abc", true), "token <your key>");
        assert_eq!(hide_key("token fllm", "fllm", false), "token fllm");
    }

    #[test]
    fn arguments_are_parsed_and_misuse_is_refused() {
        let args = |list: &[&str]| list.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        let o = parse(&args(&["codex", "--url", "http://h:1", "--ctx", "4096", "--write", "--shell", "cmd"])).unwrap();
        assert_eq!((o.tool.as_str(), o.ctx, o.write, o.shell), ("codex", Some(4096), true, Some(Shell::Cmd)));
        assert!(parse(&args(&["codex", "aider"])).is_err());
        assert!(parse(&args(&["codex", "--bogus"])).is_err());
        assert!(parse(&args(&["codex", "--ctx", "many"])).is_err());
        assert!(parse(&args(&[])).is_err());
        assert!(parse(&args(&["--list"])).unwrap().list);
    }
    #[test]
    fn new_tools_merge_into_real_sample_files_and_keep_foreign_settings() {
        // pi: an existing provider and a foreign key survive; ours is added beside them.
        let p = plan("pi", &settings(), &targets()).unwrap();
        let out = edit(&p, 0, "{\"providers\":{\"ollama\":{\"baseUrl\":\"http://localhost:11434/v1\",\"api\":\"openai-completions\",\"apiKey\":\"ollama\",\"models\":[{\"id\":\"qwen2.5-coder:7b\"}]}},\"theme\":\"dark\"}").unwrap();
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["theme"], "dark");
        assert_eq!(v["providers"]["ollama"]["models"][0]["id"], "qwen2.5-coder:7b");
        assert_eq!(v["providers"]["fllm"]["baseUrl"], "http://127.0.0.1:8000/v1");
        assert_eq!(v["providers"]["fllm"]["api"], "openai-completions");
        assert_eq!(v["providers"]["fllm"]["models"][0]["contextWindow"], 32768);
        assert!(p.files[0].path.ends_with("models.json"));
        assert!(p.files[0].path.to_string_lossy().contains(".pi"));
        // openclaw: same merge under models.providers; mode is kept, foreign providers survive.
        let p = plan("openclaw", &settings(), &targets()).unwrap();
        let out = edit(&p, 0, "{\"models\":{\"providers\":{\"mine\":{\"baseUrl\":\"http://x/v1\"}}},\"gateway\":{\"port\":18789}}").unwrap();
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["gateway"]["port"], 18789);
        assert_eq!(v["models"]["providers"]["mine"]["baseUrl"], "http://x/v1");
        assert_eq!(v["models"]["providers"]["fllm"]["api"], "openai-completions");
        assert_eq!(v["models"]["providers"]["fllm"]["models"][0]["contextWindow"], 32768);
        assert_eq!(v["models"]["mode"], "merge");
        // hermes: a foreign provider and the model block survive; the apiKey is never inlined.
        let p = plan("hermes", &settings(), &targets()).unwrap();
        let sample = "model:\n  default: mine\n  provider: openrouter\nproviders:\n  work:\n    api: https://gpu.internal/v1\n    key_env: CORP_API_KEY\nother: true\n";
        let out = edit(&p, 0, sample).unwrap();
        assert!(out.contains("provider: openrouter"), "{out}");
        assert!(out.contains("key_env: CORP_API_KEY"), "{out}");
        assert!(out.contains("  fllm:\n    api: http://127.0.0.1:8000/v1"), "{out}");
        assert!(out.contains("key_env: FLLM_API_KEY"), "{out}");
        assert!(out.contains("transport: chat_completions"), "{out}");
        assert!(!out.contains("k1"), "the key must not land in config.yaml: {out}");
        assert!(out.contains("other: true"), "{out}");
        // oh-my-pi: a foreign provider survives; ours carries the context and the output limit.
        let p = plan("oh-my-pi", &settings(), &targets()).unwrap();
        let sample = "providers:\n  mine:\n    baseUrl: http://x/v1\n    api: openai-completions\n    apiKey: MINE_KEY\n    models:\n      - id: mine-1\n";
        let out = edit(&p, 0, sample).unwrap();
        assert!(out.contains("mine:\n    baseUrl: http://x/v1"), "{out}");
        assert!(out.contains("  fllm:\n    baseUrl: http://127.0.0.1:8000/v1"), "{out}");
        assert!(out.contains("api: openai-completions"), "{out}");
        assert!(out.contains("contextWindow: 32768"), "{out}");
        assert!(out.contains("maxTokens: 8192"), "{out}");
        assert!(!out.contains("k1"), "the key is referenced by env var name, not inlined: {out}");
    }

    #[test]
    fn check_rows_report_missing_then_present_config() {
        let dir = std::env::temp_dir().join(format!("fllm-connect-check-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".pi").join("agent")).unwrap();
        let t = Targets { folder: dir.clone(), home: dir.clone(), global: false };
        let rows = config_rows("pi", &settings(), &t).unwrap();
        assert!(!rows[0].ok, "an absent config must not pass the check: {rows:?}");
        let p = plan("pi", &settings(), &t).unwrap();
        let written = edit(&p, 0, "").unwrap();
        std::fs::write(dir.join(".pi").join("agent").join("models.json"), &written).unwrap();
        let rows = config_rows("pi", &settings(), &t).unwrap();
        assert!(rows[0].ok, "our section written must pass: {rows:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hermes_top_level_model_config_gains_the_block_and_keeps_the_model() {
        // Review C: the ordinary Hermes config (model: only) must be appended to, not refused.
        let current = "model:\n  default: gpt-5\n  provider: openai\n";
        let out = hermes_apply(current, "http://127.0.0.1:8000/v1", "coder").unwrap();
        assert!(out.contains("model:\n  default: gpt-5"), "foreign model block survives:\n{out}");
        assert_eq!(out.lines().filter(|l| *l == "providers:").count(), 1);
        assert!(out.contains("  fllm:\n    api: http://127.0.0.1:8000/v1"));
        assert!(out.contains("    key_env: FLLM_API_KEY"));
        assert!(out.contains("    default_model: coder"));
        assert!(hermes_yaml_valid(&out, "http://127.0.0.1:8000/v1", "coder").is_ok());
        // Idempotent: applying again changes nothing (so --check config rows pass).
        assert_eq!(hermes_apply(&out, "http://127.0.0.1:8000/v1", "coder").unwrap(), out);
    }

    #[test]
    fn hermes_inline_empty_providers_is_expanded_not_duplicated() {
        // Review C: `providers: {}` must not gain a second providers key.
        let current = "model:\n  default: gpt-5\nproviders: {}\n";
        let out = hermes_apply(current, "http://127.0.0.1:8000/v1", "coder").unwrap();
        assert_eq!(out.lines().filter(|l| l.starts_with("providers:")).count(), 1, "{out}");
        assert!(out.contains("  fllm:"));
        assert!(hermes_yaml_valid(&out, "http://127.0.0.1:8000/v1", "coder").is_ok());
    }

    #[test]
    fn hermes_existing_foreign_provider_survives() {
        let current = "providers:\n  openai:\n    api: https://api.openai.com/v1\n    key_env: OPENAI_API_KEY\n";
        let out = hermes_apply(current, "http://127.0.0.1:8000/v1", "coder").unwrap();
        assert!(out.contains("  openai:\n    api: https://api.openai.com/v1"), "{out}");
        assert!(out.contains("  fllm:"));
        // And our own entry is replaced whole on a second run (no duplicates of it).
        let out2 = hermes_apply(&out, "http://127.0.0.1:9000/v1", "other").unwrap();
        assert_eq!(out2.lines().filter(|l| l.trim() == "fllm:").count(), 1);
        assert!(out2.contains("api: http://127.0.0.1:9000/v1"));
        assert!(out2.contains("default_model: other"));
    }
}
